"""Schedule paired long runs after the existing evaluation queue releases a GPU."""

import argparse
import fcntl
import os
import shutil
import time

from stage7_followup import confirmation
from stage7_disk import MIN_FREE_GIB
from stage7_pool import claim, dispatch, stamp
from stage7_queue import run
from stage7_train import OUT, ROOT, STOP


RUNS = (("rn4", 683), ("rv4", 683), ("rn4", 684), ("rv4", 684),
        ("capp31", 683), ("capp", 683), ("capp31", 684), ("capp", 684))


def ready(arm):
    if not arm.startswith("cap"):
        return True
    return (OUT / "pruning/full/s681_m4" / arm[3:].upper() / "complete.json").is_file()


def start(gpu):
    folder = OUT / "extension"
    folder.mkdir(exist_ok=True)
    with (OUT / f"gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for arm, seed in RUNS:
            if not ready(arm):
                continue
            model = f"{arm}_mix_s{seed}_2400"
            with claim(folder, model) as acquired:
                if not acquired:
                    continue
                remaining = (STOP - time.time()) / 3600
                trained = (OUT / "train" / model / "complete.json").exists()
                print(stamp(), gpu, model, "hours remaining", remaining, flush=True)
                # Previous runs took 11-12 hours plus about 100 minutes of evaluation.
                hours = 2.0 if trained else 15.0 if arm == "capp31" else 14.0
                if remaining < hours or shutil.disk_usage(OUT).free < MIN_FREE_GIB * 2**30:
                    print("skipping for remaining budget", flush=True)
                    continue
                for job in confirmation(arm, seed):
                    run(job)
                if not arm.startswith("cap"):
                    dispatch(f"t4:{model}")
                (folder / f"{model}.done.json").write_text('{"gpu": %d, "end": "%s"}\n' % (gpu, stamp()))
                print(stamp(), "finished", model, flush=True)
                return
    print(stamp(), "no available jobs", flush=True)


def main():
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, choices=range(8), required=True)
    a = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu), HF_HOME=str(ROOT / "weights/hf_home"),
                      TORCH_HOME=str(ROOT / "weights/torch_home"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false")
    start(a.gpu)


if __name__ == "__main__":
    main()
