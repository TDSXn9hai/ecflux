"""Monitor the local stage 7 runs, including daily 19:00 Beijing time rollups."""

import csv
import datetime as dt
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

TZ = dt.timezone(dt.timedelta(hours=8))
END = dt.datetime(2026, 12, 31, 10, tzinfo=TZ)
OUT = Path("outputs/stage7_20261228")


def query(kind, fields):
    return subprocess.check_output(["nvidia-smi", f"--query-{kind}={fields}",
                                    "--format=csv,noheader,nounits"], text=True, timeout=6).strip().splitlines()


def sample():
    cards = {}
    for line in query("gpu", "index,uuid,utilization.gpu,memory.used"):
        i, uuid, u, mem = line.split(", ")
        cards[uuid] = [int(i), int(u), int(mem), 0]
    for line in query("compute-apps", "gpu_uuid,pid,used_memory"):
        uuid, pid, mem = line.split(", ")
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
            if b"stage7" in argv or b"scripts/distill.py" in argv or b"structure_20261228" in argv:
                cards[uuid][-1] += int(mem)
        except (OSError, ValueError):
            continue
    return sorted(cards.values())


def progress(now, n, avg, recent, devices):
    info = {"time": now.isoformat(), "samples": n, "gpu_mean": round(avg, 3),
            "gpu_recent": round(recent, 3), "device_util_mem_run_mem": devices,
            "disk_free_GiB": round(shutil.disk_usage(".").free / 2**30, 1)}
    info["structure"] = {p.name: len(list(p.glob("*.png"))) for p in (OUT / "structure").glob("*") if p.is_dir()}
    info["cache"] = len(list(Path("data/cache/stage7_A").glob("*/*.pt")))
    logs = {}
    for path in (OUT / "logs").glob("*.log"):
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 6000))
            lines = f.read().decode(errors="replace").strip().splitlines()
        if lines:
            logs[path.stem] = re.sub(r"\x1b\[[0-9;]*m", "", lines[-1])[-350:]
    info["last_log"] = logs
    tmp = OUT / "progress.tmp"
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2))
    tmp.replace(OUT / "progress.json")
    if now.hour == 19:
        daily = OUT / "reports" / f"{now:%Y-%m-%d}-1900.md"
        if not daily.exists():
            daily.write_text(f"# 北京时间 {now:%Y-%m-%d %H:%M} 实验进度\n\n"
                             f"整机 GPU 均值 {avg:.1f}%，最近五分钟 {recent:.1f}%，含占卡进程。\n\n"
                             f"结构专项原图 {sum(info['structure'].values())} 张，训练特征缓存 {info['cache']} 条。"
                             f"剩余磁盘 {info['disk_free_GiB']} GiB。\n\n"
                             "## 任务日志摘要\n\n" + "\n".join(f"- `{k}`  {v}" for k, v in sorted(logs.items())))


def main():
    os.chdir(Path(__file__).resolve().parents[1])
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    path = OUT / "gpu.csv"
    total = n = 0
    window = []
    if path.exists():
        with path.open() as old:
            for row in csv.DictReader(old):
                total += float(row["mean_util"])
                n += 1
    with path.open("a", buffering=1) as f:
        w = csv.writer(f)
        if not f.tell():
            w.writerow(["beijing", "mean_util"] + [f"gpu{i}_{k}" for i in range(8)
                                                    for k in ("util", "used_MiB", "run_MiB")])
        while (now := dt.datetime.now(TZ)) < END and not (OUT / "finished.json").exists():
            try:
                cards = sample()
                assert len(cards) == 8
                u = sum(c[1] for c in cards) / 8
                w.writerow([now.isoformat(), u] + [v for c in cards for v in c[1:]])
                n += 1
                total += u
                window = (window + [u])[-30:]
                if n % 3 == 1 or now.hour == 19 and now.minute == 0:
                    progress(now, n, total / n, sum(window) / len(window), cards)
            except Exception as exc:
                print(now, repr(exc), flush=True)
            time.sleep(10)


if __name__ == "__main__":
    main()
