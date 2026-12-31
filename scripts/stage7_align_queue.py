"""Run held-out alignment for paired students once their training receipts are available."""

import argparse
import fcntl
import os
import subprocess
import time

from stage7_queue import execute, wait_for
from stage7_train import OUT, PY, ROOT, STOP


def wait_for_memory(gpu, teacher):
    need_mib = (37 if teacher == 9 else 27) * 1024
    while time.time() < STOP - 60:
        free = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=10)
        if int(free.strip()) >= need_mib:
            return
        time.sleep(15)
    raise TimeoutError("insufficient memory before alignment cutoff")


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, choices=range(8), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--teachers", nargs="+", type=int, choices=[4, 9], default=[9])
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--share", action="store_true", help="allow overlap with a running job if memory permits")
    args = p.parse_args()
    if len(args.arms) != len(set(args.arms)):
        p.error("duplicate model")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="2",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (OUT / f"gpu{args.gpu}.lock").open("a") as lock:
        if not args.share:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        run_groups(args)


def run_groups(args):
    for i in range(0, len(args.arms), 2):
        names = [f"{a}_s{args.seed}_{args.steps}" for a in args.arms[i:i+2]]
        wait_for([OUT / "train" / name / "complete.json" for name in names])
        for teacher in args.teachers:
            wait_for_memory(args.gpu, teacher)
            execute(f"align_t{teacher}_" + "_".join(names),
                    [PY, "-u", "scripts/stage7_alignment.py", "--teacher", str(teacher),
                     "--models", *names, "--batch", "4", "--group-size", "2", "--device", "cuda"])


if __name__ == "__main__":
    main()
