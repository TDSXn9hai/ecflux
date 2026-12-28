"""Record node utilization and Beijing time progress reports during a router run."""

import argparse
import csv
import fcntl
import json
import subprocess
import time
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

BJT = timezone(timedelta(hours=8))


def count(root, pattern):
    return sum(1 for path in root.glob(pattern) for line in path.open("rb") if line.endswith(b"\n"))


def report(root, stamp, utilization, peak):
    lines = [f"# 路由实验进度  {stamp:%Y-%m-%d %H:%M:%S} 北京时间", "",
             f"最近五分钟整机 GPU 平均利用率 {utilization:.1f}%，单卡显存采样峰值 {peak} MiB。"
             "采样包含其他进程，不能据此计算生成吞吐。", "",
             "| 范围 | 端侧图 | 云端图 | 计划图数 | 组合评分 | CLIP 与 HPS | 配对请求 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, label, target in (("development", "开发", 4480), ("test", "测试", 19200)):
        base = root / name
        counts = [count(base, f"pairs/{side}/shard-*/index.jsonl") for side in ("edge", "cloud")]
        scores = count(base, "bench/*/*/per_image.jsonl")
        aux = count(base, "aux/*/per_image.jsonl")
        pairs = count(base, "labels/requests.jsonl")
        lines.append(f"| {label} | {counts[0]} | {counts[1]} | {target} | {scores} | {aux} | {pairs} |")
    lines.extend(["", "图数按索引统计，最终结果以通过完整性核查的请求为准。", ""])
    frozen = root / "replay/thresholds.json"
    if frozen.exists():
        primary = [p for p in json.loads(frozen.read_text())["policies"] if p["objective"] == "bce"
                   and p["features"] == "emb+struct" and p["train_seed"] == 42 and p["budget"] == 0.3]
        names = {"direct": "直接路由", "cascade": "级联"}
        lines.append("30% 名义预算下，校准集的实际云调用情况如下。")
        lines.extend(f"- {names[p['strategy']]}使用 {p['calib_cloud_calls']}/{p['calib_n']} 次，"
                     f"其中先在端侧生成再转云 {p['calib_cascade_cloud_calls']} 次。" for p in primary)
        lines.append("")
    live = root / "live/routes.jsonl"
    if live.exists():
        with live.open("rb") as stream:
            records = [json.loads(line) for line in stream if line.endswith(b"\n")]
        counts = Counter(row["policy_id"] for row in records)
        failures = sum(row["status"] != "ok" for row in records)
        lines.extend([f"双卡时延实测累计 {len(records)} 个请求，其中失败 {failures} 个。"
                      "每项计划 384 个请求。", ""])
        lines.extend(f"- `{policy}` 完成 {n}/384。" for policy, n in counts.items())
        lines.append("")
    for path in [root / "phase.md", root / "results" / "summary.md"]:
        if path.is_file():
            lines.append(path.read_text(encoding="utf-8"))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--until", type=datetime.fromisoformat, required=True)
    args = parser.parse_args()
    root = args.out
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    recent = deque(maxlen=60)
    last = 0
    with (root / "gpu.csv").open("a", buffering=1) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        writer = csv.writer(stream)
        if not stream.tell():
            writer.writerow(["time_bjt", "gpu", "util_percent", "used_mib", "power_w"])
        while datetime.now(BJT) < args.until and not (root / "finished.json").exists():
            stamp = datetime.now(BJT)
            try:
                raw = subprocess.check_output([
                    "nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,power.draw",
                    "--format=csv,noheader,nounits"], text=True, timeout=5)
                rows = [line.split(", ") for line in raw.splitlines()]
                for row in rows:
                    writer.writerow([stamp.isoformat(timespec="seconds"), *row])
                recent.append((sum(float(r[1]) for r in rows) / len(rows), max(int(r[2]) for r in rows)))
                evening = reports / f"{stamp:%Y-%m-%d}-1900.md"
                due = stamp.hour == 19 and not evening.exists()
                if due or time.time() - last >= 29:
                    text = report(root, stamp, sum(r[0] for r in recent) / len(recent), max(r[1] for r in recent))
                    tmp = root / "progress.tmp"
                    tmp.write_text(text, encoding="utf-8")
                    tmp.replace(root / "progress.md")
                    if due:
                        evening.write_text(text, encoding="utf-8")
                    last = time.time()
            except (subprocess.SubprocessError, OSError, ValueError) as exc:
                print(stamp, exc, flush=True)
            time.sleep(5 - time.time() % 5)


if __name__ == "__main__":
    main()
