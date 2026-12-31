"""Queue the remaining paired 4B ablations and independent pruning evaluations."""

import argparse
import datetime as dt
import fcntl
import os

from stage7_queue import execute, run, wait_for
from stage7_train import OUT, PY, ROOT, TZ
from stage7_followup import confirmation


def pruning_eval(arm):
    name = f"prune_{arm}"
    folder = OUT / "pruning/full/s681_m4" / arm
    wait_for([folder / "complete.json"])
    execute("images_" + name, [PY, "-u", "scripts/stage7_images.py", "--model", name,
                               "--checkpoint", folder / "final"])
    for job in (f"structure:{name}", f"holdout:{name}", f"geneval:{name}:4"):
        run(job)


def ablate(arm, seed):
    name = f"{arm}_mix_s{seed}_800"
    for job in (f"train:{arm}:{seed}:800:mix", f"holdout:{name}", f"geneval:{name}:2"):
        run(job)
    execute("align_t4_" + name, [PY, "-u", "scripts/stage7_alignment.py", "--teacher", "4",
                                 "--models", name, "--device", "cuda"])


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, choices=range(8), required=True)
    p.add_argument("jobs", nargs="+")
    args = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(ROOT / "weights/hf_home"),
                      TORCH_HOME=str(ROOT / "weights/torch_home"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false")
    print(dt.datetime.now(TZ).isoformat(), args.jobs, flush=True)
    with (OUT / f"gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for job in args.jobs:
            if job in ("F", "P", "D", "P31"):
                pruning_eval(job)
            elif job.startswith("ablate:"):
                _, arm, seed = job.split(":")
                ablate(arm, seed)
            elif job.startswith("capacity:"):
                _, group, seed = job.split(":")
                if group not in ("P", "P31", "F", "D"):
                    raise ValueError(group)
                wait_for([OUT / "pruning/full/s681_m4" / group / "complete.json"])
                for part in confirmation("cap" + group.lower(), int(seed), steps=800):
                    run(part)
            else:
                run(job)
    print(dt.datetime.now(TZ).isoformat(), "finished", flush=True)


if __name__ == "__main__":
    main()
