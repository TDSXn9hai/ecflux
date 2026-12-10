"""Single-instance, deadline-bounded diagnosis -> screening -> conditional ablations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
import signal
from pathlib import Path
import statistics
import subprocess
import sys
import time

def fits_deadline(now, stop, steps, seconds_per_step, evaluation_seconds):
    return now + steps * seconds_per_step * 1.15 + evaluation_seconds < stop

def worth_formal(baseline, candidate):
    if len(baseline) != len(candidate) or len(candidate) < 2:
        raise ValueError("paired screening seed results required")
    if any("H" not in row or "C" not in row for row in baseline + candidate):
        raise ValueError("both H and C required; HPS-only gate forbidden")
    differences = [(c["C"] - b["C"], c["H"] - b["H"]) for b, c in zip(baseline, candidate)]
    return (all(c >= 0 and h >= -.003 for c, h in differences)
            and statistics.mean(c for c, _ in differences) >= .01)

def atomic(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)

def read(path):
    return json.loads(path.read_text())


def run_command(command, timeout=None, check=True, **kwargs):
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        code = process.wait(timeout=timeout)
        if check and code:
            raise subprocess.CalledProcessError(code, command)
        return code
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass
        # The group may contain orphaned descendants after its leader exits.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deadline", required=True)
    parser.add_argument("--train-stop", required=True)
    parser.add_argument("--seconds-per-step", type=float, default=16.3)
    args = parser.parse_args()
    code = Path(__file__).resolve().parents[1]
    python = str(code / ".venv-task1/bin/python")
    eval_python = str(code / ".venv-task1-eval/bin/python")
    deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00")).timestamp()
    stop = datetime.fromisoformat(args.train_stop.replace("Z", "+00:00")).timestamp()
    if stop > deadline - 36 * 3600:
        raise ValueError("at least 36 hours final reserve required")
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_file = args.root / "driver_status.json"
        def status(stage, **extra):
            atomic(state_file, {"pid": os.getpid(), "stage": stage, "updated": time.time(), **extra})
        status("waiting_diagnostics_and_evaluators")
        wait_until = min(time.time() + 6 * 3600, stop)
        dependencies = [args.repo_root / "weights/hpsv2/HPS_v2.1_compressed.pt",
                        args.repo_root / "weights/benchmark_eval/model_base_vqa_capfilt_large.pth"]
        while True:
            progress = read(args.root / "real_diagnostics/progress.json")
            if progress["status"] not in ("running", "completed"):
                raise ValueError("diagnostic stage did not complete safely")
            if progress["status"] == "completed" and all(p.is_file() for p in dependencies):
                break
            if time.time() > wait_until:
                status("blocked", reason="diagnostics or evaluation resources did not become ready within 6h")
                return
            time.sleep(30)
        # No result or weight choice is allowed until both evaluators pass a real-image probe.
        status("evaluator_probe")
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES="3", OMP_NUM_THREADS="2",
                           HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                           HPSV2_CHECKPOINT=str(dependencies[0]))
        probe_path = args.root / "evaluator_probe/composition_validated_v2.json"
        if probe_path.exists():
            probe = read(probe_path)
            import hashlib
            expected_prompt = hashlib.sha256((args.root / "composition_calibration/selection.jsonl").read_bytes()).hexdigest()
            expected_images = hashlib.sha256((args.root / "evaluator_probe/images.jsonl").read_bytes()).hexdigest()
            if probe["provenance"]["prompt_sha256"] != expected_prompt or probe["provenance"]["image_index_sha256"] != expected_images:
                raise ValueError("existing evaluator probe protocol mismatch")
            from ecflux.distill.diagnostic_records import content_identity
            expected_files = [code / "scripts/task1_composition.py",
                              args.repo_root / "weights/benchmark_eval/Unified_learned_OCIM_R50_6x+2x.pth",
                              args.repo_root / "weights/benchmark_eval/model_base_vqa_capfilt_large.pth"]
            identities = content_identity(expected_files)
            for key, path in (("code_sha256", expected_files[0]), ("detector_sha256", expected_files[1]), ("blip_sha256", expected_files[2])):
                if probe["provenance"].get(key) != identities[str(path.resolve())]:
                    raise ValueError("existing evaluator probe code/model identity mismatch")
        else:
            run_command([eval_python, "scripts/task1_composition.py", "--repo-root", str(args.repo_root),
                            "--prompts", str(args.root / "composition_calibration/selection.jsonl"),
                            "--image-index", str(args.root / "evaluator_probe/images.jsonl"),
                            "--out", str(probe_path), "--allow-subset"], cwd=code, env=environment, check=True,
                           timeout=min(1800, max(1, deadline - time.time())))
        run_command([python, "-c",
                        "import json; from PIL import Image; from ecflux.metrics import HPSv2Scorer; "
                        f"p={str(args.root / 'evaluator_probe/images.jsonl')!r}; "
                        "r=json.loads(open(p).readline()); s=HPSv2Scorer(device='cuda'); "
                        "v=s([Image.open(r['image']).convert('RGB')],[r['prompt']]); "
                        "assert len(v)==1 and 0 < v[0] < 1; print('HPS_probe',v)"],
                       cwd=code, env=environment, check=True, timeout=min(1800, max(1, deadline - time.time())))
        atomic(args.root / "evaluator_ready.json", {"validated": True, "time": time.time(),
               "composition_metric": "operational detector/VQA proxy, not official GenEval"})
        rows = [json.loads(line) for line in (args.root / "real_diagnostics/records.jsonl").open()]
        full = [row["full_gradient_norm"] for row in rows if "full_gradient_norm" in row]
        if len(full) < 6:
            raise ValueError("six full-norm representative samples required")
        ratios = {key: statistics.median(row["vel"] / max(row[key], 1e-12) for row in full)
                  for key in ("hid", "attn")}
        # Targets of .1/.2 vel-gradient scale are diagnostics, not quality claims.
        weights = {key: [max(.001, min(100., ratios[key] * scale)) for scale in (.1, .2)]
                   for key in ratios}
        atomic(args.root / "candidate_weights.json", {"weights": weights,
               "basis": "six representative full raw norms; candidates need trained quality checks"})
        configs = [("V", 0., 0.), ("Legacy", .5, .1),
                   ("VH_low", weights["hid"][0], 0.), ("VH_high", weights["hid"][1], 0.),
                   ("VA_low", 0., weights["attn"][0]), ("VA_high", 0., weights["attn"][1])]
        student = args.repo_root / "weights/hf_models/ecflux/stage5_main_pruned"
        pipeline = args.repo_root / "weights/FLUX.2-klein-base-4B"
        teacher = args.repo_root / "weights/FLUX.2-klein-base-9B"
        prepared = args.root / "prepared_verified"
        def run_one(name, hid, attn, seed, pair, steps, stage, gt=False):
            run = args.root / stage / name / f"seed_{seed}"
            run.mkdir(parents=True, exist_ok=True)
            quality_path = run / "evaluation/quality.json"
            evaluation_seconds = 1800
            if not quality_path.exists() and not fits_deadline(time.time(), stop, steps, args.seconds_per_step, evaluation_seconds):
                raise TimeoutError("run cannot finish with evaluation and deadline reserve")
            cfg = {"_base_": str(code / "configs/distill.yaml"), "seed": seed, "dtype": "bf16",
                   "student": str(student), "paths": {"student_pipeline": str(pipeline), "teacher_pipeline": str(teacher)},
                   "data": {"mode": "online", "sources": [str(args.repo_root / "data/pexels_aes/index_train.jsonl")],
                            "max_sequence_length": 512, "resolution": 512},
                   "distill": {"lambda_hid": hid, "lambda_attn": attn, "use_hid": hid > 0,
                               "use_attn": attn > 0, "use_vel": not gt, "lambda_gt": 1. if gt else 0.,
                               "ramp_start": 100 if steps == 800 else 500,
                               "ramp_end": 500 if steps == 800 else 2500},
                   "train": {"max_steps": steps, "global_batch_size": 64, "micro_batch_size": 1,
                             "deterministic_plan": True, "mixed_precision": "bf16", "use_8bit_adam": True,
                             "warmup_steps": 100 if steps == 800 else 200, "log_every": 10,
                             "save_every": 200 if steps == 800 else 1000, "num_workers": 0,
                             "deadline_utc": datetime.fromtimestamp(stop - 600, timezone.utc).isoformat()}, "wandb": {"enabled": False}}
            import yaml
            config_path = run / "config.yaml"
            text = yaml.safe_dump(cfg)
            if config_path.exists() and config_path.read_text() != text:
                raise ValueError("refusing modified run config")
            config_path.write_text(text)
            import hashlib
            generation_seeds = [1001] if stage == "screen" else [1001, 1002]
            evaluation_protocol = {"config_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                   "stage": stage, "generation_seeds": generation_seeds, "steps": 20, "resolution": 512}
            protocol_file = run / "evaluation_protocol.json"
            if protocol_file.exists() and read(protocol_file) != evaluation_protocol:
                raise ValueError("evaluation protocol changed")
            if quality_path.exists():
                if not protocol_file.is_file() or (run / "training/deadline_stop.json").exists():
                    raise ValueError("unowned quality or incomplete training state")
                quality = read(quality_path)
                expected_model = str(run / "training/final")
                if quality["student"] != expected_model or not (run / "training/final/model.safetensors").is_file():
                    raise ValueError("quality checkpoint mismatch")
            if not protocol_file.exists():
                atomic(protocol_file, evaluation_protocol)
            env = environment | {"CUDA_VISIBLE_DEVICES": ",".join(map(str, pair))}
            if not (run / "training/final/model.safetensors").exists():
                with (run / "training.log").open("a") as log:
                    run_command([python, "-m", "torch.distributed.run", "--nproc_per_node=2",
                                    "--master_port", str(29800 + pair[0]), "scripts/distill.py",
                                    "--config", str(config_path), "--out", str(run / "training")],
                                   cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                                   timeout=max(1, stop - time.time()))
            if (run / "training/deadline_stop.json").exists():
                raise TimeoutError("training stopped safely at deadline")
            split = "selection" if stage == "screen" else "confirmation"
            seed_results = []
            with (run / "evaluation.log").open("a") as log:
                for generation_seed in generation_seeds:
                    output_dir = run / f"evaluation/seed_{generation_seed}"
                    run_command([python, "scripts/task1_quality.py", "--pipeline", str(pipeline),
                                    "--student", str(run / "training/final"), "--pexels", str(prepared / f"{split}.jsonl"),
                                    "--composition", str(args.root / f"composition_calibration/{split}.jsonl"),
                                    "--out", str(output_dir), "--repo-root", str(args.repo_root),
                                    "--eval-python", eval_python, "--seed", str(generation_seed), "--deadline", args.deadline],
                                   cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
                                   timeout=max(1, min(4 * 3600, deadline - time.time())))
                    seed_results.append(read(output_dir / "quality.json"))
            atomic(quality_path, {"H": statistics.mean(q["H"] for q in seed_results),
                                 "C": statistics.mean(q["C"] for q in seed_results),
                                 "student": str(run / "training/final"), "generation_seeds": generation_seeds,
                                 "protocols": [q["protocol_sha256"] for q in seed_results], "seed_results": seed_results})
            return read(quality_path)
        results = {}
        def screen_lane(seed, pair):
            lane = {}
            for name, hid, attn in configs:
                lane[name] = run_one(name, hid, attn, seed, pair, 800, "screen")
                atomic(args.root / f"screen_results_seed_{seed}.json", lane)
            return lane
        status("screening", planned_runs=12)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(screen_lane, seed, pair) for seed, pair in ((42, (1, 3)), (43, (4, 5)))]
            results = {seed: future.result() for seed, future in zip((42, 43), futures)}
        # Select using screening seeds and selection prompts only.
        choose = lambda names: max(names, key=lambda n: (statistics.mean(results[s][n]["C"] for s in results),
                                                         statistics.mean(results[s][n]["H"] for s in results)))
        vh, va = choose(["VH_low", "VH_high"]), choose(["VA_low", "VA_high"])
        hid = dict((name, h) for name, h, _ in configs)[vh]
        attn = dict((name, a) for name, _, a in configs)[va]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(run_one, "F", hid, attn, seed, pair, 800, "screen")
                       for seed, pair in ((42, (1, 3)), (43, (4, 5)))]
            full_quality = [future.result() for future in futures]
        baseline = [results[seed]["V"] for seed in (42, 43)]
        worthwhile = worth_formal(baseline, full_quality)
        atomic(args.root / "formal_gate.json", {"worthwhile": worthwhile, "baseline": baseline,
               "candidate": full_quality, "hid": hid, "attn": attn})
        if not worthwhile:
            status("screen_complete_no_formal", reason="no paired composition gain without HPS deterioration")
            return
        formal = [("V", 0., 0., False), ("F", hid, attn, False),
                  ("VH", hid, 0., False), ("VA", 0., attn, False)]
        jobs = [(name, h, a, seed, gt) for name, h, a, gt in formal for seed in (142, 143, 144)]
        available = stop - time.time()
        required = len(jobs) / 2 * (4000 * args.seconds_per_step * 1.15 + 1800)
        if available < required:
            status("formal_not_started", reason="core 12-run matrix cannot finish before deadline reserve",
                   required_seconds=required, available_seconds=available)
            return
        # Core groups stay complete; auxiliary groups are included only when entire budget fits.
        extras = [("Legacy", .5, .1, seed, False) for seed in (142, 143, 144)]
        extras += [("RF", 0., 0., seed, True) for seed in (142, 143, 144)]
        if available > 18 / 2 * (4000 * args.seconds_per_step * 1.15 + 1800):
            jobs += extras
        status("formal_running", runs=len(jobs), seeds=[142, 143, 144])
        def formal_lane(lane, pair):
            for index, (name, h, a, seed, gt) in enumerate(jobs):
                if index % 2 == lane:
                    run_one(name, h, a, seed, pair, 4000, "formal", gt)
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda item: formal_lane(*item), [(0, (1, 3)), (1, (4, 5))]))
        status("formal_complete_pending_statistical_review", runs=len(jobs))

if __name__ == "__main__":
    main()
