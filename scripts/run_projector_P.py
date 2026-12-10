"""P-only: fitted old-map projector calibration, resource probe, two controlled runs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.teacher_alignment_driver import CODE, STOP, DEADLINE, build_config, validate_calibration_identity
from scripts.task1_driver import atomic, read, run_command, fits_deadline
from scripts.prepare_teacher_alignment import sha


def mapped_config(seed, repo, root, weight, steps, teacher_layers, freeze):
    cfg = build_config("V9H9", seed, repo, root, {4: 1., 9: weight}, steps)
    cfg["distill"].update(teacher_hidden_layers=list(teacher_layers), freeze_projectors=bool(freeze))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wait-prefit", action="store_true")
    parser.add_argument("--mapped", action="store_true", help="run paired M/F with locked fit-only mapping")
    args = parser.parse_args()
    root = args.root
    repo = root.parent.parent
    base = root / ("stage2_MF" if args.mapped else "stage2_P")
    if root.resolve() != repo.resolve() / "outputs/teacher_align_20261207":
        raise ValueError("approved root required")
    base.mkdir(exist_ok=True)
    with (base / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.name != ".driver.lock" for p in base.iterdir()):
            raise ValueError("P run output already exists; do not duplicate")
        status = lambda stage, **extra: atomic(base / "status.json", {"pid": os.getpid(), "stage": stage, **extra})
        python = str(CODE / ".venv-task1/bin/python")
        evalpython = str(CODE / ".venv-task1-eval/bin/python")
        prefit = root / ("prefit_M" if args.mapped else "prefit_P")
        mapping_path = root / "layer_selection_M_v2/summary.json"
        if args.mapped:
            from scripts.mapping_protocol import validated_mapping
            teacher_layers = validated_mapping(mapping_path, root)
        else:
            teacher_layers = ["double:5", "double:7", "single:13"]
        init = prefit / "projectors.pt"
        if args.wait_prefit:
            status("waiting_prefit")
            wait_stop = min(STOP - 3600, time.time() + 4 * 3600)
            while not (prefit / "summary.json").is_file():
                if time.time() >= wait_stop:
                    status("stopped", reason="prefit did not finish within four hours")
                    raise TimeoutError("prefit wait deadline")
                time.sleep(20)
        if read(prefit / "summary.json")["status"] != "completed" or sha(init) != read(prefit / "summary.json")["projectors_sha256"]:
            raise ValueError("projector prefit not complete/verified")
        data = read(root / "data_manifest.json")
        if any(sha(root / "data" / name) != digest for name, digest in data["files"].items()):
            raise ValueError("P source data changed")
        init_digest = sha(init)
        sources = [Path(__file__), init, prefit / "manifest.json", prefit / "summary.json",
                   root / "data_manifest.json"]
        if args.mapped:
            sources.append(mapping_path)
        sources += [CODE / name for name in ("ecflux/distill/trainer.py", "ecflux/distill/losses.py",
                     "ecflux/distill/stochastic.py", "scripts/calibrate_teacher_alignment.py",
                     "scripts/distill_teacher_alignment.py", "scripts/teacher_alignment_driver.py",
                     "scripts/task1_quality.py", "scripts/task1_composition.py", "configs/distill.yaml", "configs/base.yaml")]
        atomic(base / "manifest.json", {"source_sha256": {str(p): sha(p) for p in sources},
                                       "seeds": [173, 174], "steps": 800, "map": teacher_layers,
                                       "freeze_comparison": args.mapped})
        env = os.environ | {"OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                           "HPSV2_CHECKPOINT": str(repo / "weights/hpsv2/HPS_v2.1_compressed.pt")}
        try:
            status("calibrating_fitted_initialization")
            calibration = root / ("calibration_M" if args.mapped else "calibration_P")
            cal_deadline = min(STOP, time.time() + 3600)
            if cal_deadline - time.time() < 300:
                raise TimeoutError("insufficient post-prefit calibration budget")
            command = [python, "scripts/calibrate_teacher_alignment.py", "--repo-root", str(repo),
                         "--prepared", str(root.parent / "task1_20261204/prepared_verified"),
                         "--out", str(calibration), "--teacher-size", "9", "--projectors-init", str(init),
                         "--deadline-utc", datetime.fromtimestamp(cal_deadline, timezone.utc).isoformat()]
            if args.mapped:
                command += ["--mapping", str(mapping_path)]
            run_command(command, cwd=CODE,
                        env=env | {"CUDA_VISIBLE_DEVICES": "1"}, timeout=min(3600, max(1, STOP - time.time())))
            summary, progress, calmanifest = (read(calibration / name) for name in ("summary.json", "progress.json", "manifest.json"))
            records = [json.loads(line) for line in (calibration / "records.jsonl").open()]
            validate_calibration_identity(summary, progress, calmanifest, records, repo, 9)
            if summary["status"] != "completed" or len(records) != 12:
                raise ValueError("P calibration incomplete")
            weight = summary["lambda_hid"]
            def run(seed, pair, steps, freeze=False):
                directory = ("F" if freeze else "M") if args.mapped else "training_runs"
                runroot = base / ("probe" if steps == 20 else directory) / f"seed_{seed}"
                runroot.mkdir(parents=True)
                cfg = mapped_config(seed, repo, root, weight, steps, teacher_layers, freeze)
                cfg["distill"].update(projectors_init=str(init), projectors_init_sha256=init_digest)
                cfg["train"]["require_fresh"] = True
                cfgpath = runroot / "config.yaml"
                cfgpath.write_text(yaml.safe_dump(cfg))
                pairenv = env | {"CUDA_VISIBLE_DEVICES": ",".join(map(str, pair))}
                if not fits_deadline(time.time(), STOP, steps, 18., 2400 if steps == 800 else 0):
                    raise TimeoutError("P run cannot finish before deadline")
                with (runroot / "training.log").open("x") as log:
                    run_command([python, "-m", "torch.distributed.run", "--nproc_per_node=2",
                                 "--master_port", str(30100 + pair[0]), "scripts/distill_teacher_alignment.py",
                                 "--config", str(cfgpath), "--out", str(runroot / "training")],
                                cwd=CODE, env=pairenv, stdout=log, stderr=log, timeout=max(1, STOP - time.time()))
                metrics = [json.loads(line) for line in (runroot / "training/train_metrics.jsonl").open()]
                if metrics[-1]["step"] != steps - 1 or (runroot / "training/deadline_stop.json").exists():
                    raise ValueError("P training incomplete")
                if steps == 20:
                    return {"steps": 20, "peak_mem_gb": max(r["peak_mem_gb"] for r in metrics)}
                qdir = runroot / "evaluation/seed_2001"
                with (runroot / "evaluation.log").open("x") as log:
                    run_command([python, "scripts/task1_quality.py", "--pipeline", str(repo / "weights/FLUX.2-klein-base-4B"),
                                 "--student", str(runroot / "training/final"), "--pexels", str(root / "data/selection.jsonl"),
                                 "--composition", str(root / "data/composition_selection.jsonl"), "--out", str(qdir),
                                 "--repo-root", str(repo), "--eval-python", evalpython, "--seed", "2001",
                                 "--counting-policy", "target_only_v2", "--deadline", "2026-12-14T07:15:34Z"],
                                cwd=CODE, env=pairenv, stdout=log, stderr=log, timeout=min(14400, max(1, DEADLINE - time.time())))
                return read(qdir / "quality.json")
            status("resource_probe")
            atomic(base / "probe_result.json", run(173, (1, 3), 20))
            status("P_training_and_development_evaluation", lambda_hid=weight)
            def lane(seed, pair):
                m = run(seed, pair, 800)
                atomic(base / f"result_M_{seed}.json", m)
                if not args.mapped:
                    return m
                f = run(seed, pair, 800, True)
                atomic(base / f"result_F_{seed}.json", f)
                return {"M": m, "F": f}
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(lane, seed, pair) for seed, pair in ((173, (1, 3)), (174, (4, 5)))]
                results = {str(seed): future.result() for seed, future in zip((173, 174), futures)}
            atomic(base / "results.json", results)
            status("P_complete_pending_mapping_review")
        except BaseException as error:
            status("stopped", reason=str(error))
            raise


if __name__ == "__main__":
    main()
