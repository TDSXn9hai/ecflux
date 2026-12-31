"""Local single-card queue for verified stage 7 training and evaluation jobs."""

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from stage7_train import OUT, ROOT, PY, STOP, TZ


def wait_for(paths):
    while not all(p.is_file() for p in paths):
        if time.time() >= STOP:
            raise TimeoutError("queue cutoff reached")
        time.sleep(10)


def execute(name, argv):
    remaining = STOP - time.time()
    if remaining < 60:
        raise TimeoutError("queue cutoff reached")
    print(dt.datetime.now(TZ).isoformat(), name, flush=True)
    with (OUT / "logs" / f"{name}.log").open("a", buffering=1) as log:
        print(json.dumps({"argv": list(map(str, argv)), "gpu": os.getenv("CUDA_VISIBLE_DEVICES")}), file=log)
        child = subprocess.Popen(argv, start_new_session=True, stdout=log, stderr=subprocess.STDOUT)
        try:
            code = child.wait(timeout=remaining)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            os.killpg(child.pid, signal.SIGTERM)
            child.wait()
            raise
        if code:
            raise RuntimeError(f"{name} failed with {code}")


def run(job):
    if job == "CACHE":
        wait_for([ROOT / f"data/cache/stage7_A/shard-{i}-of-4.json" for i in range(4)])
    elif job == "MIX":
        wait_for([ROOT / "data/cache/stage7_B/shard-0-of-1.json"])
    elif job.startswith("after_eval:"):
        _, name, n = job.split(":")
        wait_for([OUT / f"geneval_{int(n)}" / name / "scores.json"])
    elif job == "POOL":
        while len(list((OUT / "synthetic").glob("teacher_*.json"))) < 1024:
            if time.time() >= STOP:
                raise TimeoutError("pool cutoff reached")
            time.sleep(15)
        execute("merge_pool", [PY, "scripts/stage7_teacher_images.py", "--merge"])
        execute("cache_B", [PY, "-u", "scripts/stage7_cache.py", "--shard", "0", "--shards", "1",
                            "--source", OUT / "synthetic/train.jsonl", "--out", "data/cache/stage7_B"])
    elif job.startswith("train:"):
        _, arm, seed, steps, *mix = job.split(":")
        argv = [PY, "-u", "scripts/stage7_train.py", arm, "--seeds", seed, "--steps", steps]
        if mix:
            assert mix == ["mix"]
            argv.append("--mix")
        execute(job.replace(":", "_"), argv)
    elif job.startswith("images:"):
        name = job.split(":")[1]
        execute("images_" + name, [PY, "-u", "scripts/stage7_images.py", "--model", name,
                                   "--checkpoint", OUT / "train" / name / "final"])
    else:
        mode, name, *samples = job.split(":")
        argv = [PY, "-u", "scripts/stage7_eval.py", name, "--mode", mode]
        if samples:
            argv.extend(["--samples", samples[0]])
        execute(job.replace(":", "_"), argv)


if __name__ == "__main__":
    os.chdir(ROOT)
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("jobs", nargs="+")
    args.add_argument("--gpu", type=int, required=True, choices=range(8))
    opts = args.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(opts.gpu), OMP_NUM_THREADS="3", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    with (OUT / f"gpu{opts.gpu}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for job in opts.jobs:
            run(job)
        print(dt.datetime.now(TZ).isoformat(), "finished", flush=True)
