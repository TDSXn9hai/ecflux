"""Read-only CPU guard for stage7_watch.py samples and local queue logs."""

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
import re
import shutil
import time
from zoneinfo import ZoneInfo

if __package__:
    from .stage7_disk import WARN_GIB
else:
    from stage7_disk import WARN_GIB


TZ = ZoneInfo("Asia/Shanghai")
OUT = Path(__file__).resolve().parents[1] / "outputs/stage7_20261228"
LIMIT = 240
MIN_FREE_GIB = WARN_GIB
MAX_GAP = 35  # stage7_watch normally appends a row every 10 seconds.
STALE = 60


def beijing(value):
    stamp = dt.datetime.fromisoformat(value)
    return stamp.astimezone(TZ) if stamp.tzinfo else stamp.replace(tzinfo=TZ)


def recent_samples(path, gpus):
    """Return the latest uninterrupted sequence, ignoring an unfinished append."""
    with path.open("rb") as stream:
        header = next(csv.reader([stream.readline().decode("ascii")]))
        start = stream.tell()
        end = stream.seek(0, 2)
        if end - start > 65536:
            stream.seek(end - 65536)
            stream.readline()
        else:
            stream.seek(start)
        lines = stream.read().split(b"\n")[:-1]

    samples = []
    for line in reversed(lines):
        try:
            values = next(csv.reader([line.decode("ascii")], strict=True))
            row = dict(zip(header, values, strict=True))
            stamp = beijing(row["beijing"])
            mean = float(row["mean_util"])
            memory = {gpu: int(row[f"gpu{gpu}_run_MiB"]) for gpu in gpus}
            if not 0 <= mean <= 100 or min(memory.values()) < 0:
                raise ValueError("invalid sample")
        except (KeyError, ValueError, csv.Error):
            if samples:
                break
            continue
        if samples and not 0 < (samples[-1][0] - stamp).total_seconds() <= MAX_GAP:
            break
        samples.append((stamp, mean, memory))
    return samples[::-1]


def check_samples(samples, now):
    if not samples:
        return {}, ["no valid GPU sample"]
    latest, mean, memory = samples[-1]
    age = (now - latest).total_seconds()
    info = dict(sample=latest.isoformat(), mean_util=mean, run_MiB=memory)
    if age > STALE or age < -5:
        return info, [f"GPU sample age {age:.1f}s"]

    # Only the suffix through the newest sample counts. Polling a frozen CSV
    # must never extend an idle interval.
    idle = {}
    low = None
    for stamp, util, usage in samples:
        low = (low or stamp) if util < 80 else None
        for gpu, mib in usage.items():
            if mib == 0:
                idle.setdefault(gpu, stamp)
            else:
                idle.pop(gpu, None)
    seconds = {gpu: (latest - start).total_seconds() for gpu, start in idle.items()}
    low_seconds = (latest - low).total_seconds() if low else 0
    info.update(idle_seconds=seconds, low_seconds=low_seconds)
    alarms = [f"GPU {gpu} run_MiB=0 for {duration:.1f}s"
              for gpu, duration in seconds.items() if duration > LIMIT]
    if low_seconds > LIMIT:
        alarms.append(f"mean_util below 80% for {low_seconds:.1f}s")
    return info, alarms


OVERLOAD = re.compile(rb"out of memory|\bOOM\b|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED", re.I)
FAILURE = re.compile(
    rb"Traceback \(most recent call last\)|\bfailed (?:with|\(-?\d+\))|"
    rb"\b(?:\w*Error|Exception|KeyboardInterrupt|FATAL)\b(?::|\r?$)|"
    rb"\b(?:SIGKILL|Killed process|Killed\b(?=\s*(?:\d+|\r?$)))|"
    rb"CUDA error|No space left on device|disk reserve reached|=\s*(?:nan|[+-]?inf)\b", re.I | re.M)


def phase(name, text):
    """Infer the last task phase from stage7_queue.execute and child output."""
    text = text.lower()
    if text.rstrip().split("\n")[-1].startswith("verified "):
        return "verified"
    if ("load_models" in text or "load checkpoint from local path" in text
            or name.startswith(("structure_", "score_")) or "scoring" in text
            or ("generated " in text and "loading weights" in text.rsplit("generated ", 1)[1])):
        return "scoring"
    if "done ->" in text or "sha256sum" in text or "verifying weights" in text:
        return "weight verification"
    if "step=" in text or "student params=" in text:
        return "training"
    if "generated " in text or re.search(r"\d+/\d+\s*$", text):
        return "generation/evaluation"
    if "loading weights" in text or "loading checkpoint" in text:
        return "initialization"
    if name.startswith(("align_t", "hps_", "train_cap")):
        return "weight verification"
    return "initialization"


def task_hints(logs, gpus, now):
    """Recent per-card context only. A busy GPU alone is no evidence of overload."""
    hints = {}
    recent = sorted(((s.st_mtime, p) for p, s in logs.items()
                     if now.timestamp() - s.st_mtime <= 600), reverse=True)
    for _, path in recent:
        try:
            lines = path.read_text(errors="replace").splitlines()
        except FileNotFoundError:
            continue
        for index in range(len(lines) - 1, -1, -1):
            if not lines[index].startswith("{"):
                continue
            try:
                job = json.loads(lines[index])
                gpu = int(job["gpu"])
            except (KeyError, ValueError, TypeError):
                continue
            if gpu in gpus and gpu not in hints and "argv" in job:
                text = "\n".join(lines[index + 1:])
                hints[gpu] = f"{path.stem} ({phase(path.stem, text)})"
            break
    return hints


def snapshot(out):
    files = {}
    for folder, pattern in (("logs", "*.log"), ("pool", "*.failed*.json")):
        for path in (out / folder).glob(pattern):
            if path.name.startswith(("tests", "judge_", "review", "daily", "monitor")):
                continue
            try:
                files[path] = path.stat()
            except FileNotFoundError:
                continue
    return files


def new_failures(previous, current):
    alarms = []
    for path, stat in current.items():
        old = previous.get(path)
        offset = 0
        if old and old.st_ino == stat.st_ino and old.st_dev == stat.st_dev:
            if old.st_size == stat.st_size and (path.suffix == ".log" or old.st_mtime_ns == stat.st_mtime_ns):
                continue
            if old.st_size < stat.st_size:
                offset = old.st_size
        if path.suffix == ".json":
            alarms.append(f"queue failure: {path.name}")
            continue
        # Read a small overlap so a diagnostic split between polls still matches.
        start = max(0, offset - 128)
        try:
            with path.open("rb") as stream:
                stream.seek(start)
                data = stream.read(stat.st_size - start)
        except FileNotFoundError:
            continue
        for pattern, kind in ((OVERLOAD, "resource overload"), (FAILURE, "queue failure")):
            match = next((m for m in pattern.finditer(data) if start + m.end() > offset), None)
            if match:
                detail = data[match.start():].splitlines()[0][:160].decode(errors="replace")
                alarms.append(f"{kind} in {path.name}: {detail}")
                break
    return alarms


def monitor(out, gpus, until):
    started = dt.datetime.now(TZ)
    previous = snapshot(out)
    last = None
    count = total = 0
    min_free = float("inf")
    max_idle = max_low = 0
    dips = {}
    while True:
        now = dt.datetime.now(TZ)
        current = snapshot(out)
        alarms = new_failures(previous, current)
        previous = current
        free = shutil.disk_usage(out).free / 2**30
        min_free = min(free, min_free)
        if free < MIN_FREE_GIB:
            alarms.append(f"disk below {MIN_FREE_GIB} GiB")
        samples = recent_samples(out / "gpu.csv", gpus)
        info, issues = check_samples(samples, now)
        alarms.extend(issues)
        for stamp, mean, _ in samples:
            if started <= stamp <= until and (last is None or stamp > last):
                total += mean
                count += 1
                last = stamp
                if stamp == samples[-1][0] and (mean < 80 or info.get("idle_seconds")):
                    affected = gpus if mean < 80 else info["idle_seconds"]
                    for gpu, hint in task_hints(current, affected, now).items():
                        dips.setdefault(f"GPU {gpu} {hint}", stamp.isoformat())
        max_idle = max(max_idle, max(info.get("idle_seconds", {}).values(), default=0))
        max_low = max(max_low, info.get("low_seconds", 0))
        if alarms or now >= until:
            return dict(start=started.isoformat(), end=now.isoformat(), alarms=alarms,
                        samples=count, mean=round(total / count, 2) if count else None,
                        min_free_GiB=round(min_free, 1), free_GiB=round(free, 1),
                        max_idle_seconds=round(max_idle, 1), max_low_seconds=round(max_low, 1),
                        latest=info, tasks=task_hints(current, gpus, now), dip_context=dips)
        time.sleep(max(0, min(5, (until - dt.datetime.now(TZ)).total_seconds())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", choices=range(8), default=list(range(8)))
    parser.add_argument("--until", type=beijing, default="2026-12-29T20:35:00",
                        help="ISO datetime, Beijing time by default")
    args = parser.parse_args()
    try:
        result = monitor(OUT, args.gpus, args.until)
    except (OSError, ValueError, csv.Error) as exc:
        result = {"alarms": [f"monitor input error: {exc}"]}
    print(json.dumps(result, ensure_ascii=False))
    return int(bool(result["alarms"]))


if __name__ == "__main__":
    raise SystemExit(main())
