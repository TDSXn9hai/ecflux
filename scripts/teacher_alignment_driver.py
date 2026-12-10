"""Single-instance stage-1 teacher comparison with immutable inputs and deadlines."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.task1_driver import run_command, atomic, read, fits_deadline
from scripts.prepare_teacher_alignment import sha

CODE = Path(__file__).resolve().parents[1]
STOP = datetime.fromisoformat("2026-12-12T19:15:34+00:00").timestamp()
DEADLINE = datetime.fromisoformat("2026-12-14T07:15:34+00:00").timestamp()
GROUPS = ("V4", "V4H4", "V9", "V9H9")


def validate_calibration_identity(summary, progress, manifest, records, repo, size):
    identity = manifest["identity"]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if any(value.get("config_hash") != digest for value in [summary, progress, manifest] + records):
        raise ValueError("calibration config identity mismatch")
    if Path(identity["student"]).resolve() != (repo / "weights/hf_models/ecflux/stage5_main_pruned").resolve():
        raise ValueError("calibration student initialization mismatch")
    if Path(identity["teacher"]).resolve() != (repo / f"weights/FLUX.2-klein-base-{size}B").resolve():
        raise ValueError("calibration teacher path mismatch")


def build_config(name, seed, repo, root, weights, steps=800):
    if name not in GROUPS or seed not in (173, 174, 273, 274, 275) or steps not in (20, 800, 2000):
        raise ValueError("unsupported group/seed/budget")
    teacher = 4 if name in ("V4", "V4H4") else 9
    hid = weights[teacher] if "H" in name else 0.
    if "H" in name and (not math.isfinite(hid) or not 0 < hid <= 100):
        raise ValueError("positive validated calibrated hidden weight required")
    return {"_base_": str(CODE / "configs/distill.yaml"), "seed": seed, "dtype": "bf16",
            "student": str(repo / "weights/hf_models/ecflux/stage5_main_pruned"),
            "paths": {"student_pipeline": str(repo / "weights/FLUX.2-klein-base-4B"),
                      "teacher_pipeline": str(repo / f"weights/FLUX.2-klein-base-{teacher}B")},
            "teacher": {"embeds_key": "prompt_embeds" if teacher == 4 else "teacher_prompt_embeds",
                        "strict_embeds": True},
            "data": {"mode": "online", "sources": [str(root / "data/train.jsonl")],
                     "resolution": 512, "max_sequence_length": 512},
            "distill": {"use_vel": True, "use_hid": hid > 0, "use_attn": False, "lambda_vel": 1.,
                        "lambda_hid": hid, "lambda_attn": 0., "lambda_gt": 0.,
                        "student_hidden_layers": ["double:3", "double:4", "single:11"],
                        "teacher_hidden_layers": ["double:3", "double:4", "single:11"] if teacher == 4 else
                                                 ["double:5", "double:7", "single:13"],
                        "ramp_start": 100, "ramp_end": 500, "progressive": steps != 20},
            "train": {"max_steps": steps, "global_batch_size": 64, "micro_batch_size": 1,
                      "deterministic_plan": True, "mixed_precision": "bf16", "use_8bit_adam": True,
                      "warmup_steps": 100, "save_every": 200, "log_every": 10, "num_workers": 0,
                      "deadline_utc": datetime.fromtimestamp(STOP - 600, timezone.utc).isoformat()},
            "wandb": {"enabled": False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--repo-root", required=True, type=Path)
    args = parser.parse_args()
    root, repo = args.root, args.repo_root
    if root.resolve() != repo.resolve() / "outputs/teacher_align_20261207":
        raise ValueError("approved experiment root required")
    manifest = read(root / "data_manifest.json")
    if any(sha(root / "data" / name) != digest for name, digest in manifest["files"].items()):
        raise ValueError("data fingerprint mismatch")
    weights = {}
    for size in (4, 9):
        calroot = root / f"calibration_{size}"
        summary, progress, calmanifest = (read(calroot / name) for name in ("summary.json", "progress.json", "manifest.json"))
        records = [json.loads(line) for line in (calroot / "records.jsonl").open()]
        validate_calibration_identity(summary, progress, calmanifest, records, repo, size)
        if summary["status"] != "completed" or progress["status"] != "completed" or progress["count"] != 12:
            raise ValueError("teacher calibration incomplete")
        if summary["teacher_size"] != size or calmanifest["identity"]["teacher_size"] != size:
            raise ValueError("teacher calibration identity mismatch")
        if {r["record_id"] for r in records} != {f"{s}:{i}" for s in (173, 174) for i in (0, 1, 16, 17, 32, 33)} or len(records) != 12:
            raise ValueError("teacher calibration samples incomplete")
        from scripts.calibrate_teacher_alignment import choose_hidden_weight
        if choose_hidden_weight(records)["weight"] != summary["lambda_hid"]:
            raise ValueError("teacher calibrated weight mismatch")
        for source, digest in calmanifest["identity"]["sources"].items():
            if "/weights/" in source or source.endswith(".pt"):
                if sha(Path(source)) != digest:
                    raise ValueError("calibration model/cache contents changed")
        weights[size] = summary["lambda_hid"]
    files = [root / "data_manifest.json"]
    files += [root / f"calibration_{size}/{name}" for size in (4, 9)
              for name in ("summary.json", "manifest.json", "records.jsonl")]
    files += [CODE / name for name in ("scripts/teacher_alignment_driver.py", "scripts/distill.py",
               "scripts/distill_teacher_alignment.py", "configs/distill.yaml", "configs/base.yaml",
               "ecflux/distill/trainer.py", "ecflux/distill/losses.py", "ecflux/distill/stochastic.py",
               "ecflux/data.py", "ecflux/flux_utils.py", "scripts/task1_quality.py", "scripts/task1_composition.py")]
    protocol = {"source_sha256": {str(p): sha(p) for p in files}, "data": manifest,
                "weights": weights, "groups": list(GROUPS), "seeds": [173, 174],
                "steps": 800, "global_batch": 64, "train_stop": STOP, "deadline": DEADLINE}
    with (root / ".stage1.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = root / "stage1_manifest.json"
        if identity.exists() and read(identity) != json.loads(json.dumps(protocol)):
            raise ValueError("changed driver source/protocol; new output required")
        if not identity.exists():
            if any((root / name).exists() for name in ("stage1", "probe", "stage1_status.json")):
                raise ValueError("unowned existing training/probe outputs")
            atomic(identity, protocol)
        def status(stage, **kwargs):
            atomic(root / "stage1_status.json", {"pid": os.getpid(), "stage": stage, "time": time.time(), **kwargs})
        python = str(CODE / ".venv-task1/bin/python")
        evalpython = str(CODE / ".venv-task1-eval/bin/python")
        def run(name, seed, pair, steps, probe=False):
            base = root / ("probe" if probe else "stage1") / name / f"seed_{seed}"
            base.mkdir(parents=True, exist_ok=True)
            config = build_config(name, seed, repo, root, weights, steps)
            cfgpath = base / "config.yaml"
            content = yaml.safe_dump(config)
            if cfgpath.exists() and cfgpath.read_text() != content:
                raise ValueError("existing training config changed")
            if not cfgpath.exists():
                cfgpath.write_text(content)
            env = os.environ | {"CUDA_VISIBLE_DEVICES": ",".join(map(str, pair)),
                                "OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                "HPSV2_CHECKPOINT": str(repo / "weights/hpsv2/HPS_v2.1_compressed.pt")}
            trained = base / "training/final"
            if not (trained / "model.safetensors").exists():
                if not fits_deadline(time.time(), STOP, steps, 17., 2400 if not probe else 0):
                    raise TimeoutError("insufficient training/evaluation deadline reserve")
                with (base / "training.log").open("a") as log:
                    run_command([python, "-m", "torch.distributed.run", "--nproc_per_node=2",
                                 "--master_port", str(29910 + pair[0]), "scripts/distill_teacher_alignment.py",
                                 "--config", str(cfgpath), "--out", str(base / "training")],
                                cwd=CODE, env=env, stdout=log, stderr=log, timeout=max(1, STOP - time.time()))
            if (base / "training/deadline_stop.json").exists():
                raise TimeoutError("training stopped at deadline; not a complete run")
            metrics = [json.loads(line) for line in (base / "training/train_metrics.jsonl").open()]
            if metrics[-1]["step"] != steps - 1 or any(row["optimizer"] != "AdamW8bit" for row in metrics):
                raise ValueError("training optimizer/step completeness mismatch")
            if probe:
                return {"seconds_per_step": statistics.median(r["step_seconds"] for r in metrics),
                        "peak_mem_gb": max(r["peak_mem_gb"] for r in metrics), "checkpoint": str(trained)}
            qdir = base / "evaluation/seed_2001"
            with (base / "evaluation.log").open("a") as log:
                run_command([python, "scripts/task1_quality.py", "--pipeline", str(repo / "weights/FLUX.2-klein-base-4B"),
                             "--student", str(trained), "--pexels", str(root / "data/selection.jsonl"),
                             "--composition", str(root / "data/composition_selection.jsonl"),
                             "--out", str(qdir), "--repo-root", str(repo), "--eval-python", evalpython,
                             "--seed", "2001", "--counting-policy", "target_only_v2",
                             "--deadline", "2026-12-14T07:15:34Z"], cwd=CODE, env=env, stdout=log, stderr=log,
                            timeout=min(4 * 3600, max(1, DEADLINE - time.time())))
            return read(qdir / "quality.json")
        try:
            status("resource_probe")
            with ThreadPoolExecutor(max_workers=2) as pool:
                probes = list(pool.map(lambda item: run(*item, steps=20, probe=True),
                                       [("V4H4", 173, (1, 3)), ("V9H9", 174, (4, 5))]))
            atomic(root / "resource_probe.json", probes)
            status("stage1_training_and_development_evaluation", total_runs=8)
            def lane(seed, pair):
                results = {}
                for name in GROUPS:
                    results[name] = run(name, seed, pair, 800)
                    atomic(root / f"stage1_seed_{seed}.json", results)
                return results
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(lane, seed, pair) for seed, pair in ((173, (1, 3)), (174, (4, 5)))]
                results = {str(seed): future.result() for seed, future in zip((173, 174), futures)}
            atomic(root / "stage1_summary.json", results)
            status("stage1_complete_pending_mechanism_review")
        except BaseException as error:
            status("stopped", reason=type(error).__name__, detail=str(error))
            raise


if __name__ == "__main__":
    main()
