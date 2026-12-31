"""Dispatch paired confirmation and pruning experiments on a single local card."""

import argparse
import datetime as dt
import fcntl
import os

from stage7_queue import execute, run
from stage7_train import OUT, PY, ROOT, TZ


def confirmation(arm, seed, steps=2400):
    name = f"{arm}_mix_s{seed}_{steps}"
    return [f"train:{arm}:{seed}:{steps}:mix", f"holdout:{name}", f"images:{name}",
            f"structure:{name}", f"geneval:{name}:4"]


def prune(arm):
    execute(f"prune_{arm}_681", [PY, "-u", "scripts/stage7_prune.py", arm, "--seed", "681"])


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", required=True, type=int, choices=range(8))
    a = p.parse_args()
    gpu = a.gpu
    jobs = {
        0: confirmation("v4", 683),
        1: confirmation("n4", 683),
        2: confirmation("v4", 684),
        3: confirmation("n4", 684),
        4: ["prune:drift", "prune:D"],
        5: confirmation("rf", 683) + ["prune:F"],
        6: confirmation("rf", 684) + ["prune:P31"],
        7: ["prune:P"],
    }[gpu]
    os.environ.update(CUDA_VISIBLE_DEVICES=str(gpu), HF_HOME=str(ROOT / "weights/hf_home"),
                      TORCH_HOME=str(ROOT / "weights/torch_home"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false")
    print(dt.datetime.now(TZ).isoformat(), gpu, jobs, flush=True)
    with (OUT / f"gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for job in jobs:
            if job.startswith("prune:"):
                prune(job.split(":")[1])
            else:
                run(job)
    print(dt.datetime.now(TZ).isoformat(), "finished", flush=True)


if __name__ == "__main__":
    main()
