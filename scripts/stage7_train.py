"""Run the paired single-GPU experiments with time and provenance checks."""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time

if __package__:
    from . import stage7_disk as disk
else:
    import stage7_disk as disk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage7_20261228"
PY = ROOT / ".venv/bin/python"
TZ = dt.timezone(dt.timedelta(hours=8))
STOP = dt.datetime(2026, 12, 31, 9, 20, tzinfo=TZ).timestamp()
NO_AUX = ["distill.use_hid=false", "distill.use_attn=false"]
ARMS = {
    "rf": NO_AUX + ["distill.use_vel=false", "distill.lambda_gt=1.0"],
    "vel": NO_AUX,
    "legacy": ["distill.hidden_kind=cos", "distill.attn_kind=fro", "distill.lambda_hid=0.5",
               "distill.lambda_attn=0.1"],
    "vh": ["distill.use_attn=false"],
    "va": ["distill.use_hid=false"],
    "new": [],
    "v4": NO_AUX + ["paths.teacher_pipeline=weights/FLUX.2-klein-base-4B", "teacher.embeds_key=prompt_embeds"],
    "n4": ["paths.teacher_pipeline=weights/FLUX.2-klein-base-4B", "teacher.embeds_key=prompt_embeds"],
}
ARMS.update({
    "h4": ARMS["n4"] + ["distill.use_attn=false"],
    "a4": ARMS["n4"] + ["distill.use_hid=false"],
    "rv4": ARMS["v4"] + ["distill.lambda_vel=0.5", "distill.lambda_gt=0.5"],
    "rn4": ARMS["n4"] + ["distill.lambda_vel=0.5", "distill.lambda_gt=0.5"],
})
PRUNED_STUDENTS = {
    "cap" + key.lower(): OUT / "pruning/full/s681_m4" / key / "final"
    for key in ("P", "F", "D", "P31")
}
for key, student in PRUNED_STUDENTS.items():
    ARMS[key] = ARMS["n4"] + [f"student={student}"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_data(mix):
    for suffix, n, meta in [("A", 51200, Path("data/composition_followup/train_A.jsonl")),
                            ("B", 1024, OUT / "synthetic/train.jsonl")][:2 if mix else 1]:
        root = Path("data/cache/stage7_" + suffix)
        receipts = [json.loads(x.read_text()) for x in root.glob("shard-*-of-*.json")]
        sha = digest(meta)
        if not receipts or sum(r["n"] for r in receipts) != n or any(r["source_sha256"] != sha for r in receipts):
            raise ValueError(f"incomplete or inconsistent {root} receipts")
        paths = sorted(root.glob("**/*.pt"))
        if len(paths) != n or any(p.stem != f"{i:08}" for i, p in enumerate(paths)):
            raise ValueError(f"incomplete index for {root}")


def command(arm, seed, steps, mix, dest, micro=4):
    if steps < 100 or micro not in (1, 2, 4, 8):
        raise ValueError("invalid training budget")
    settings = [f"seed={seed}", f"train.max_steps={steps}", f"train.micro_batch_size={micro}",
                f"train.save_every={min(steps//2, 1000)}", f"train.warmup_steps={min(200, steps//20)}",
                f"distill.ramp_start={steps//8}", f"distill.ramp_end={steps*5//8}",
                "distill.grad_diagnostics.steps=" + json.dumps([0, 3*steps//16, 3*steps//8, 5*steps//8,
                                                               13*steps//16, steps-1])]
    if mix:
        settings.extend(["data.fixed_mix_seed=20261228", "data.cache_dirs=[data/cache/stage7_A,data/cache/stage7_B]"])
    return [str(PY), "-u", "scripts/distill.py", "--config", "configs/stage7.yaml",
            "--out", str(dest), "--set", *settings, *ARMS[arm]]


def run(arm, seed, steps, mix, micro):
    name = f"{arm}{'_mix' if mix else ''}_s{seed}_{steps}"
    dest = OUT / "train" / name
    if (dest / "complete.json").is_file():
        return run_checked(arm, seed, steps, mix, micro, name, dest)
    with disk.reserve(OUT, name, steps):
        run_checked(arm, seed, steps, mix, micro, name, dest)
        saved = disk.deduplicate(dest, apply=True)
        print("shared identical resume files", name, round(saved / disk.GIB, 2), "GiB", flush=True)


def run_checked(arm, seed, steps, mix, micro, name, dest):
    dest.mkdir(parents=True, exist_ok=True)
    cmd = command(arm, seed, steps, mix, dest, micro)
    files = ["configs/stage7.yaml", "configs/distill.yaml", "configs/base.yaml", "scripts/distill.py",
             "ecflux/distill/trainer.py", "ecflux/distill/losses.py", "ecflux/distill/relations.py",
             "ecflux/distill/diagnostics.py", "ecflux/data.py", "ecflux/hooks.py", "ecflux/flux_utils.py"]
    protocol = {"cmd": cmd, "digests": {s: digest(s) for s in files}}
    if arm in PRUNED_STUDENTS:
        source = PRUNED_STUDENTS[arm]
        receipt = json.loads((source.parent / "complete.json").read_text())
        if receipt["smoke"] or receipt["arm"] != source.parent.name or receipt["attempted_steps"] != 12000:
            raise ValueError(f"invalid pruning receipt for {source}")
        protocol["source_sha256"] = subprocess.check_output(
            ["sha256sum", str(source / "model.safetensors")], text=True).split()[0]
        protocol["spec_sha256"] = digest(source / "prune_spec.json")
    lock = dest / "protocol.json"
    if lock.exists() and json.loads(lock.read_text()) != protocol:
        raise ValueError(f"changed protocol for {name}")
    if (dest / "complete.json").exists():
        return
    if STOP - time.time() < 1800:
        raise RuntimeError("insufficient time for a new training job")
    verify_data(mix)
    lock.write_text(json.dumps(protocol, indent=2))
    logfile = OUT / "logs" / f"{name}.log"
    start = dt.datetime.now(TZ)
    print(start.isoformat(), "start", name, flush=True)
    with logfile.open("a", buffering=1) as log:
        print(json.dumps({"start": start.isoformat(), "gpu": os.getenv("CUDA_VISIBLE_DEVICES"), "argv": cmd}), file=log)
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                try:
                    code = child.wait(timeout=min(3, max(0.1, STOP-time.time())))
                    break
                except subprocess.TimeoutExpired:
                    if time.time() >= STOP:
                        raise
                    disk.check_write(OUT)
        except (KeyboardInterrupt, subprocess.TimeoutExpired, OSError, RuntimeError):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
            child.wait()
            raise
        if code:
            raise RuntimeError(f"training {name} failed ({code}), see {logfile}")
    lines = logfile.read_text().splitlines()
    last = [line for line in lines if f"step={steps - 1} " in line and "loss_" in line]
    if not last or re.search(r"=(?:nan|[+-]?inf)\b", last[-1], re.I):
        raise RuntimeError(f"invalid last step for {name}")
    final = dest / "final/model.safetensors"
    assert final.stat().st_size > 5_000_000_000 and (dest / "final/prune_spec.json").exists()
    sha = hashlib.file_digest(final.open("rb"), "sha256").hexdigest() if hasattr(hashlib, "file_digest") else \
        subprocess.check_output(["sha256sum", str(final)], text=True).split()[0]
    (dest / "complete.json").write_text(json.dumps({"start": start.isoformat(), "end": dt.datetime.now(TZ).isoformat(),
                                                    "sha256": sha, "last_step": last[-1]}, indent=2))
    print("verified", name, sha, flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arms", nargs="+", choices=ARMS.keys())
    parser.add_argument("--seeds", nargs="+", type=int, default=[681, 682])
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--mix", action="store_true")
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="3", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        parser.error("set CUDA_VISIBLE_DEVICES to a single GPU")
    for seed in args.seeds:
        for arm in args.arms:
            run(arm, seed, args.steps, args.mix, args.micro)
