"""Distribute the remaining independent evaluation jobs across free stage 7 GPUs."""

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import json
import os
import shutil
import time
import traceback

from stage7_images import write
from stage7_disk import MIN_FREE_GIB
from stage7_queue import execute, run
from stage7_train import OUT, PY, ROOT, STOP, TZ


def stamp():
    return dt.datetime.now(TZ).isoformat()


@contextmanager
def claim(folder, job):
    with (folder / f"{job}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield not (folder / f"{job}.done.json").exists()


def available(model):
    if model in {"base", "full", "pruned", "cloud"}:
        return True
    return (OUT / "train" / model / "complete.json").is_file()


def dispatch(job):
    action, model = job.split(":", 1)
    if action == "hps":
        execute("hps_" + model, [PY, "-u", "scripts/stage7_hps.py", "run", model])
    elif action == "subset":
        execute("subset_" + model, [PY, "-u", "scripts/stage7_subset.py", "run", model])
        if not (OUT / "hpsv2_subset" / model / "complete.json").is_file():
            raise RuntimeError(f"incomplete subset evaluation for {model}")
    elif action == "images":
        run(job)
        run("structure:" + model)
    elif action in ("t4", "t9"):
        execute(f"align_{action}_{model}", [PY, "-u", "scripts/stage7_alignment.py",
                                           "--teacher", action[1:], "--models", model, "--device", "cuda"])
    else:
        raise ValueError(job)


def jobs():
    for seed in (683, 684):
        for arm in ("v4", "n4", "rf"):
            yield f"hps:{arm}_mix_s{seed}_2400"
    for name in ("base", "full", "pruned", "cloud"):
        yield f"hps:{name}"
    for arm in ("h4", "a4", "rv4", "rn4"):
        for seed in (681, 682):
            yield f"images:{arm}_mix_s{seed}_800"
    for seed in (681, 682):
        for arm in ("capp", "capp31", "capd", "capf"):
            yield f"t4:{arm}_mix_s{seed}_800"
        for arm in ("rv4", "rn4", "h4", "a4"):
            yield f"t9:{arm}_mix_s{seed}_800"


def final_jobs():
    for arm in ("v4", "n4"):
        yield f"images:{arm}_mix_s682_800"
    for arms, seeds, steps in [
        (("rv4", "rn4"), (683, 684), 2400),
        (("capp", "capp31"), (683, 684), 2400),
        (("a4", "v4"), (685, 686), 800),
        (("capp", "capp31"), (681, 682), 800),
        (("capd", "capf"), (681, 682), 800),
        (("n4",), (685, 686), 800),
    ]:
        for seed in seeds:
            for arm in arms:
                yield f"subset:{arm}_mix_s{seed}_{steps}"
    for seed in (683, 684):
        for arm in ("capp", "capp31"):
            yield f"t4:{arm}_mix_s{seed}_2400"
        for arm in ("rn4", "rv4"):
            yield f"t9:{arm}_mix_s{seed}_2400"


def fits(job, seconds):
    # Observed 3,185-prompt runs take about 108 min on a 2.89B student.
    minimum = {"subset": 44*60, "images": 12*60, "t4": 4*60, "t9": 6*60}
    return seconds >= minimum[job.split(":")[0]]


def other_teacher_jobs():
    """Complete the 9B diagnostics on students trained with the 4B teacher."""
    for arms, seeds, steps in [
        (("capp", "capp31"), (683, 684), 2400),
        (("a4", "v4", "n4"), (685, 686), 800),
        (("capp", "capp31", "capf", "capd"), (681, 682), 800),
    ]:
        for seed in seeds:
            for arm in arms:
                yield f"t9:{arm}_mix_s{seed}_{steps}"


def worker(gpu, plan, *, final=False):
    folder = OUT / ("final_pool" if final else "pool")
    folder.mkdir(exist_ok=True)
    errors = set()
    while time.time() < STOP - (240 if final else 600) and not (OUT / "finished.json").exists():
        if shutil.disk_usage(OUT).free < MIN_FREE_GIB * 2**30:
            raise RuntimeError("disk reserve reached")
        for job in plan:
            if final and not fits(job, STOP - time.time()):
                continue
            if job in errors or not available(job.split(":", 1)[1]):
                continue
            key = job.replace(":", "_")
            with claim(folder, key) as acquired:
                if not acquired:
                    continue
                status = dict(gpu=gpu, job=job, start=stamp())
                print(status, flush=True)
                try:
                    dispatch(job)
                except Exception:
                    errors.add(job)
                    status.update(end=stamp(), error=traceback.format_exc())
                    print(status, flush=True)
                    write(folder / f"{key}.failed{gpu}.json", json.dumps(status, indent=2))
                    continue
                status.update(end=stamp())
                write(folder / f"{key}.done.json", json.dumps(status, indent=2))
                print(status, flush=True)
                break
        else:
            # No ready unclaimed job. Release this card for the next queued experiment.
            break
    if errors:
        raise RuntimeError(f"review job errors for GPU {gpu}: {sorted(errors)}")


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=range(8), required=True)
    parser.add_argument("--dry-run", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--final", action="store_true", help="short evaluations after the training queues")
    mode.add_argument("--other-teacher", action="store_true", help="9B diagnostics after short evaluations")
    args = parser.parse_args()
    plan = list(other_teacher_jobs() if args.other_teacher else final_jobs() if args.final else jobs())
    if len(plan) != len(set(plan)):
        parser.error("duplicate jobs")
    if args.dry_run:
        for job in plan:
            print("ready" if available(job.split(":", 1)[1]) else "pending", job)
        return
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(ROOT / "weights/hf_home"),
                      TORCH_HOME=str(ROOT / "weights/torch_home"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false")
    with (OUT / f"gpu{args.gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(stamp(), "start pool on", args.gpu, flush=True)
        worker(args.gpu, plan, final=args.final or args.other_teacher)
        print(stamp(), "done", flush=True)


if __name__ == "__main__":
    main()
