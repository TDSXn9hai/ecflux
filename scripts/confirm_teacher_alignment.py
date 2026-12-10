"""Locked independent confirmation: V4 baseline, V4H4 same-family hidden, V9 larger teacher.

Three new training seeds at 2000 steps on inputs excluded from every earlier run. The frozen
confirm set (600 Pexels + 128 composition) is evaluated only here, never used for any choice.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import statistics
import sys
import time
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.teacher_alignment_driver import CODE, STOP, DEADLINE, build_config
from scripts.task1_driver import atomic, read, run_command, fits_deadline
from scripts.prepare_teacher_alignment import sha

SEEDS = (273, 274, 275)
STEPS = 2000
GROUPS = ("V4", "V4H4", "V9")
GENERATION_SEEDS = (2001, 2002)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    repo = root.parent.parent
    if root.resolve() != repo.resolve() / "outputs/teacher_align_20261207":
        raise ValueError("approved experiment root required")
    base = root / "confirmation"
    base.mkdir(exist_ok=True)
    with (base / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(p.name != ".driver.lock" for p in base.iterdir()):
            raise ValueError("confirmation output already exists; do not duplicate")
        status = lambda stage, **extra: atomic(base / "status.json", {"pid": os.getpid(), "stage": stage, **extra})
        weights = {4: read(root / "calibration_4/summary.json")["lambda_hid"],
                   9: read(root / "calibration_9/summary.json")["lambda_hid"]}
        data = read(root / "data_manifest.json")
        source_files = [root / f"data/{name}.jsonl" for name in
                        ("train", "confirmation", "composition_confirmation")]
        if any(sha(p) != data["files"][p.name] for p in source_files):
            raise ValueError("frozen source data changed")
        sources = source_files + [root / "data_manifest.json", Path(__file__), root / "stage1_audit.json",
                                  root / "development_summary.json"]
        sources += [CODE / name for name in ("scripts/teacher_alignment_driver.py", "scripts/distill_teacher_alignment.py",
                     "ecflux/distill/trainer.py", "ecflux/distill/losses.py", "ecflux/distill/stochastic.py",
                     "scripts/task1_quality.py", "scripts/task1_composition.py", "configs/distill.yaml", "configs/base.yaml")]
        development = read(root / "development_summary.json")
        approved = development["gate"]
        if not approved["V4H4_vs_V4"] or not approved["V9_vs_V4"]:
            raise ValueError("confirmation requires both screened candidates to pass the development gate")
        identity = {"sources": {str(p): sha(p) for p in sources}, "seeds": list(SEEDS), "steps": STEPS,
                    "groups": list(GROUPS), "generation_seeds": list(GENERATION_SEEDS),
                    "lambda_hid": weights, "development_gate": approved,
                    "confirmation_inputs": {p.name: sha(p) for p in source_files}}
        atomic(base / "manifest.json", identity)
        python = str(CODE / ".venv-task1/bin/python")
        evalpython = str(CODE / ".venv-task1-eval/bin/python")
        env = os.environ | {"OMP_NUM_THREADS": "2", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                            "HPSV2_CHECKPOINT": str(repo / "weights/hpsv2/HPS_v2.1_compressed.pt")}

        def run(name, seed, pair):
            runroot = base / name / f"seed_{seed}"
            runroot.mkdir(parents=True, exist_ok=True)
            cfg = build_config(name, seed, repo, root, weights, STEPS)
            cfg["train"]["require_fresh"] = True
            cfgpath = runroot / "config.yaml"
            content = yaml.safe_dump(cfg)
            if cfgpath.exists() and cfgpath.read_text() != content:
                raise ValueError("existing confirmation config changed")
            cfgpath.write_text(content)
            pairenv = env | {"CUDA_VISIBLE_DEVICES": ",".join(map(str, pair))}
            if not fits_deadline(time.time(), STOP, STEPS, 13.5, 5400):
                raise TimeoutError("confirmation run cannot finish before training stop")
            with (runroot / "training.log").open("a") as log:
                run_command([python, "-m", "torch.distributed.run", "--nproc_per_node=2",
                             "--master_port", str(30200 + pair[0] + seed % 100), "scripts/distill_teacher_alignment.py",
                             "--config", str(cfgpath), "--out", str(runroot / "training")],
                            cwd=CODE, env=pairenv, stdout=log, stderr=log, timeout=max(1, STOP - time.time()))
            metrics = [json.loads(line) for line in (runroot / "training/train_metrics.jsonl").open()]
            if metrics[-1]["step"] != STEPS - 1 or (runroot / "training/deadline_stop.json").exists():
                raise ValueError("confirmation training incomplete")
            if any(row["optimizer"] != "AdamW8bit" for row in metrics):
                raise ValueError("unexpected optimizer")
            results = []
            for gen in GENERATION_SEEDS:
                qdir = runroot / f"evaluation/seed_{gen}"
                with (runroot / "evaluation.log").open("a") as log:
                    run_command([python, "scripts/task1_quality.py",
                                 "--pipeline", str(repo / "weights/FLUX.2-klein-base-4B"),
                                 "--student", str(runroot / "training/final"),
                                 "--pexels", str(root / "data/confirmation.jsonl"),
                                 "--composition", str(root / "data/composition_confirmation.jsonl"),
                                 "--out", str(qdir), "--repo-root", str(repo), "--eval-python", evalpython,
                                 "--seed", str(gen), "--counting-policy", "target_only_v2",
                                 "--deadline", "2026-12-14T07:15:34Z"],
                                cwd=CODE, env=pairenv, stdout=log, stderr=log,
                                timeout=min(4 * 3600, max(1, DEADLINE - time.time())))
                results.append(read(qdir / "quality.json"))
            return {"H": statistics.mean(r["H"] for r in results),
                    "C": statistics.mean(r["C"] for r in results),
                    "generation_results": results, "student": str(runroot / "training/final")}

        try:
            status("confirmation_training_and_evaluation", total_runs=len(GROUPS) * len(SEEDS))
            jobs = [(name, seed) for seed in SEEDS for name in GROUPS]
            # Fail fast: build every configuration before any GPU work starts, so a lane cannot
            # die inside a worker thread while its sibling silently continues alone.
            for name, seed in jobs:
                build_config(name, seed, repo, root, weights, STEPS)
                target = base / name / f"seed_{seed}" / "training"
                if target.exists() and any(p.name != "run_config.json" for p in target.iterdir()):
                    raise ValueError(f"confirmation training output already exists: {target}")

            def lane(index, pair):
                local = {}
                for name, seed in jobs[index::2]:
                    local[f"{name}/{seed}"] = run(name, seed, pair)
                    atomic(base / f"results_lane_{index}.json", local)
                return local

            from concurrent.futures import as_completed
            merged = {}
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(lane, i, pair) for i, pair in enumerate(((1, 3), (4, 5)))]
                for future in as_completed(futures):
                    merged.update(future.result())
            summary = {"note": "Independent confirmation on frozen 600 Pexels + 128 composition inputs; "
                               "C is an operational detector/VQA proxy, not official GenEval or human truth.",
                       "per_run": merged, "groups": {}}
            for name in GROUPS:
                rows = [merged[f"{name}/{seed}"] for seed in SEEDS]
                summary["groups"][name] = {"H": statistics.mean(r["H"] for r in rows),
                                           "C": statistics.mean(r["C"] for r in rows),
                                           "per_seed": [{"seed": seed, "H": r["H"], "C": r["C"]}
                                                        for seed, r in zip(SEEDS, rows)]}
            baseline = [merged[f"V4/{seed}"] for seed in SEEDS]
            summary["paired_vs_V4"] = {}
            for name in ("V4H4", "V9"):
                candidate = [merged[f"{name}/{seed}"] for seed in SEEDS]
                deltas = [{"seed": seed, "dH": c["H"] - b["H"], "dC": c["C"] - b["C"]}
                          for seed, c, b in zip(SEEDS, candidate, baseline)]
                summary["paired_vs_V4"][name] = {"per_seed": deltas,
                                                 "dH": statistics.mean(d["dH"] for d in deltas),
                                                 "dC": statistics.mean(d["dC"] for d in deltas),
                                                 "all_seed_C_nonnegative": all(d["dC"] >= 0 for d in deltas),
                                                 "all_seed_H_within_tolerance": all(d["dH"] >= -.003 for d in deltas)}
            atomic(base / "results.json", summary)
            status("confirmation_complete_pending_review")
        except BaseException as error:
            status("stopped", reason=str(error))
            raise


if __name__ == "__main__":
    main()
