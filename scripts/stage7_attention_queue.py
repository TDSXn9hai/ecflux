"""Run a fresh-seed replication of the 800-step spatial attention comparison."""

import argparse
import fcntl
import json
import os
import shutil
import time

from stage7_images import write
from stage7_pool import claim, dispatch, stamp
from stage7_disk import MIN_FREE_GIB
from stage7_queue import run
from stage7_train import OUT, ROOT, STOP


PLAN = [(arm, seed) for seed in (685, 686) for arm in ("a4", "v4")] + [("n4", s) for s in (685, 686)]
LATE = "n4_mix_s686_800"


def late(gpu, role):
    """Use a second card for the last optional run if the ordinary queue skipped it.

    Invoked behind the ordinary replication queue, ahead of the final pool. Two
    distinct leases allow scoring *only after* the training receipt exists.
    """
    folder = OUT / "replication"
    folder.mkdir(exist_ok=True)
    start = folder / f"{LATE}.split.json"
    done = folder / f"{LATE}.done.json"
    trained = OUT / "train" / LATE / "complete.json"
    with (OUT / f"gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if done.exists() or shutil.disk_usage(OUT).free < MIN_FREE_GIB * 2**30:
            return
        with claim(folder, LATE if role == "train" else LATE + ".aux") as acquired:
            if not acquired:
                return
            if role == "train":
                # Previous runs took 229–232 minutes for training and 83 for
                # GenEval. The auxiliary card takes the other ~19 minutes.
                if trained.exists() or start.exists() or STOP - time.time() < 320 * 60:
                    print(stamp(), "split training not needed or insufficient budget", flush=True)
                    return
                write(start, json.dumps(dict(gpu=gpu, start=stamp())))
                run("train:n4:686:800:mix")
                run(f"geneval:{LATE}:4")
                part = "gen"
            else:
                if not start.is_file() or not trained.is_file() or STOP - time.time() < 10 * 60:
                    print(stamp(), "no eligible auxiliary evaluation", flush=True)
                    return
                run(f"holdout:{LATE}")
                if STOP - time.time() > 4 * 60:
                    dispatch("t4:" + LATE)
                if STOP - time.time() > 12 * 60:
                    dispatch("images:" + LATE)
                part = "aux"
            write(folder / f"{LATE}.{part}.done.json", json.dumps(dict(gpu=gpu, end=stamp())))
            with (folder / f"{LATE}.finish.lock").open("a") as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                receipts = [folder / f"{LATE}.{part}.done.json" for part in ("gen", "aux")]
                if (all(mark.is_file() for mark in receipts) and trained.is_file()
                        and (OUT / "geneval_4" / LATE / "scores.json").is_file()
                        and (OUT / "holdout" / LATE / "aux.jsonl").is_file()):
                    write(done, json.dumps(dict(split=[json.loads(mark.read_text()) for mark in receipts],
                                               end=stamp())))
            print(stamp(), "completed split", part, flush=True)


def replicate(gpu):
    folder = OUT / "replication"
    folder.mkdir(exist_ok=True)
    with (OUT / f"gpu{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for arm, seed in PLAN:
            name = f"{arm}_mix_s{seed}_800"
            with claim(folder, name) as acquired:
                if not acquired:
                    continue
                hours = (STOP - time.time()) / 3600
                if hours < 5.55 or shutil.disk_usage(OUT).free < MIN_FREE_GIB * 2**30:
                    print(stamp(), name, "insufficient time or space", flush=True)
                    return
                print(stamp(), name, "start on", gpu, flush=True)
                run(f"train:{arm}:{seed}:800:mix")
                run(f"holdout:{name}")
                run(f"geneval:{name}:4")
                if STOP - time.time() > 300:
                    dispatch("t4:" + name)
                if STOP - time.time() > 750:
                    dispatch("images:" + name)
                (folder / f"{name}.done.json").write_text('{"gpu": %d, "end": "%s"}\n' % (gpu, stamp()))
                print(stamp(), "finished", name, flush=True)
                return
    print(stamp(), "no ready replication", flush=True)


if __name__ == "__main__":
    os.chdir(ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, choices=range(8), required=True)
    p.add_argument("--late", choices=["train", "aux"], help="after the ordinary queue on two assigned cards")
    args = p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HOME=str(ROOT / "weights/hf_home"),
                      TORCH_HOME=str(ROOT / "weights/torch_home"), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false")
    if args.late:
        late(args.gpu, args.late)
    else:
        replicate(args.gpu)
