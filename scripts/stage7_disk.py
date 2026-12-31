"""Budget stage 7 disk writes and coalesce byte-identical, completed checkpoints."""

import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import uuid

OUT = Path(__file__).resolve().parents[1] / "outputs/stage7_20261228"
GIB = 2**30
FLOOR_GIB = 300
BUFFER_GIB = 50
MIN_FREE_GIB = FLOOR_GIB + BUFFER_GIB
WARN_GIB = MIN_FREE_GIB + 30
STOP_WRITE_GIB = FLOOR_GIB + 40
SHARED = ("model.safetensors", "projectors.pt", "prune_spec.json")


def check_write(root):
    free = shutil.disk_usage(root).free / GIB
    if free < STOP_WRITE_GIB:
        raise RuntimeError(f"disk reserve reached: {free:.1f} GiB free, stopping stage 7 writes")


def budget(steps):
    # At step 2000 the old and new resume directories coexist briefly.
    # Includes space for metadata and the larger 3.12B student.
    return 40 if steps > 1000 else 27


def held_by_others(folder):
    total = 0
    for marker in folder.glob("*.reserve"):
        with marker.open("r") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                total += int(stream.read())
    return total


@contextmanager
def reserve(root, name, steps):
    """Serialize admission and keep a live reservation until the run finishes."""
    folder = root / "disk"
    folder.mkdir(exist_ok=True)
    pending = budget(steps)
    with (folder / f"{name}.reserve").open("a+") as lease:
        with (folder / ".admission.lock").open("a") as gate:
            fcntl.flock(gate, fcntl.LOCK_EX)
            others = held_by_others(folder)
            free = shutil.disk_usage(root).free / GIB
            need = MIN_FREE_GIB + others + pending
            if free < need:
                raise RuntimeError(f"disk reserve reached: free {free:.1f} GiB, need {need} GiB for {name}")
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lease.truncate(0)
            lease.write(str(pending))
            lease.flush()
            print(f"disk admission {name} free={free:.1f} GiB reserved={others + pending} GiB", flush=True)
        yield


def identical_link(source, target, apply):
    """Never touch a final model, a unique file, or a previously linked pair."""
    a, b = source.lstat(), target.lstat()
    if not (stat.S_ISREG(a.st_mode) and stat.S_ISREG(b.st_mode)):
        raise ValueError(f"non-regular file at {source} or {target}")
    if a.st_dev != b.st_dev or a.st_ino == b.st_ino or b.st_nlink != 1:
        return 0
    if any(getattr(a, k) != getattr(b, k) for k in ("st_size", "st_mode", "st_uid", "st_gid")):
        return 0
    check = subprocess.run(["cmp", "--silent", "--", source, target])
    if check.returncode == 1:
        return 0
    check.check_returncode()
    if apply:
        tmp = target.with_name(f".same-{uuid.uuid4().hex}")
        os.link(source, tmp, follow_symlinks=False)
        try:
            for path, old in ((source, a), (target, b), (tmp, a)):
                new = path.lstat()
                if any(getattr(new, k) != getattr(old, k) for k in ("st_dev", "st_ino", "st_size", "st_mtime_ns")):
                    raise RuntimeError(f"checkpoint changed during comparison: {path}")
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
    return b.st_blocks * 512


def deduplicate(dest, apply=False):
    if dest.is_symlink() or not (dest / "complete.json").is_file():
        return 0
    metadata = json.loads((dest / "complete.json").read_text())
    if not (dest / "final/model.safetensors").is_file() or not metadata.get("sha256"):
        return 0
    steps = int(dest.name.rsplit("_", 1)[1])
    if f"step={steps - 1} " not in metadata["last_step"]:
        raise ValueError(f"missing completion step for {dest}")
    interval = min(steps // 2, 1000)
    snapshot = dest / f"step_{(steps - 1) // interval * interval}"
    resume = dest / "resume"
    if any(d.is_symlink() or not d.is_dir() for d in (snapshot, resume)):
        return 0
    with (dest / "complete.json").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sizes = {key: identical_link(snapshot / key, resume / key, apply)
                 for key in SHARED if (snapshot / key).exists() and (resume / key).exists()}
        if apply and sum(sizes.values()):
            (dest.parent.parent / "disk").mkdir(exist_ok=True)
            with (dest.parent.parent / "disk/saved.jsonl").open("a") as f:
                f.write(json.dumps(dict(time=dt.datetime.now(dt.timezone.utc).isoformat(), run=dest.name,
                                        snapshot=snapshot.name, bytes=sizes)) + "\n")
    return sum(sizes.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    saved = 0
    for mark in sorted(OUT.glob("train/*/complete.json")):
        count = deduplicate(mark.parent, args.apply)
        saved += count
        if count:
            print(mark.parent.name, f"{count/GIB:.2f} GiB", flush=True)
    print("shared" if args.apply else "eligible", f"{saved/GIB:.2f} GiB",
          "free", f"{shutil.disk_usage(OUT).free/GIB:.1f} GiB")


if __name__ == "__main__":
    main()
