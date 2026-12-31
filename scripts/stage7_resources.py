"""Summarize Stage 7 GPU samples and hard-link savings on CPU using only the standard library."""

import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path


OUT = Path(__file__).resolve().parents[1] / "outputs/stage7_20261228"
TZ = dt.timezone(dt.timedelta(hours=8))
GPUS = range(8)
FIELDS = ["beijing", "mean_util"] + [f"gpu{i}_{k}" for i in GPUS for k in ("util", "used_MiB", "run_MiB")]
MAX_GAP = 35  # Same continuity rule as stage7_guard.py for the roughly 10 s samples.


def beijing(value):
    stamp = dt.datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("时间戳缺少时区")
    return stamp.astimezone(TZ)


def gpu_samples(lines):
    reader = csv.reader(lines, strict=True)
    previous = None
    try:
        if next(reader, None) != FIELDS:
            raise ValueError("需要 stage7_watch.py 的八卡表头")
        for row in reader:
            if len(row) != len(FIELDS):
                raise ValueError("采样列数错误")
            stamp = beijing(row[0])
            gap = None if previous is None else (stamp - previous).total_seconds()
            if gap is not None and gap <= 0:
                raise ValueError("采样时间须严格递增")
            previous = stamp
            values = list(map(int, row[2:]))
            util, used, run = values[::3], values[1::3], values[2::3]
            if min(util) < 0 or max(util) > 100 or min(used + run) < 0:
                raise ValueError("利用率须在 0 到 100 之间，显存读数须非负")
            # Eight integer percentages have an exactly representable binary mean.
            if float(row[1]) != sum(util) / len(GPUS):
                raise ValueError("mean_util 与八卡利用率均值不符")
            yield stamp, gap, util, used, run
    except (csv.Error, ValueError, OverflowError) as exc:
        raise ValueError(f"gpu.csv:{reader.line_num}: {exc}") from exc


def summarize_gpu(lines):
    total = [0] * len(GPUS)
    positive = [0] * len(GPUS)
    zero_filled = [0] * len(GPUS)
    samples = gaps = above_used = 0
    start = min_gap = max_gap = None
    empty_start = longest = None
    for stamp, gap, util, used, run in gpu_samples(lines):
        samples += 1
        if gap is None:
            start = stamp
        else:
            min_gap = gap if min_gap is None else min(min_gap, gap)
            max_gap = gap if max_gap is None else max(max_gap, gap)
            if gap > MAX_GAP:
                gaps += 1
                empty_start = None

        for i in GPUS:
            total[i] += util[i]
            # The device and process queries in stage7_watch.sample are sequential.
            above_used += run[i] > used[i]
            if run[i] > 0:
                positive[i] += 1
                zero_filled[i] += util[i]

        if any(run):
            empty_start = None
        else:
            if empty_start is None:
                empty_start, first_sample = stamp, samples
            if longest is None or stamp - empty_start > longest[1] - longest[0]:
                longest = empty_start, stamp, samples - first_sample + 1

    if not samples:
        raise ValueError("gpu.csv 没有采样记录")
    if longest is not None:
        first, last, count = longest
        longest = dict(start_beijing=first.isoformat(), end_beijing=last.isoformat(),
                       samples=count, minutes=(last - first).total_seconds() / 60)
    cards = [
        dict(gpu=i, mean_util_pct=total[i] / samples, run_positive_samples=positive[i],
             run_positive_fraction=positive[i] / samples, zero_filled_mean_util_pct=zero_filled[i] / samples)
        for i in GPUS
    ]
    return dict(start_beijing=start.isoformat(), end_beijing=stamp.isoformat(), samples=samples,
                min_gap_seconds=min_gap, max_gap_seconds=max_gap, gap_limit_seconds=MAX_GAP,
                gaps_over_limit=gaps, mean_util_pct=sum(total) / (samples * len(GPUS)),
                zero_filled_mean_util_pct=sum(zero_filled) / (samples * len(GPUS)), per_gpu=cards,
                run_above_used_card_samples=above_used, longest_all_zero=longest)


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("硬链接记录含重复字段或文件名")
    return fields


def summarize_hardlinks(lines):
    groups = set()
    saved = 0
    for number, line in enumerate(lines, 1):
        try:
            record = json.loads(line, object_pairs_hook=unique_fields)
            beijing(record["time"])
            group = record["run"], record["snapshot"]
            if not all(isinstance(s, str) and s.strip() for s in group) or group in groups:
                raise ValueError(f"无效或重复的硬链接组 {group}")
            sizes = record["bytes"]
            if (not isinstance(sizes, dict) or not sizes
                    or any(not name.strip() or type(n) is not int or n < 0 for name, n in sizes.items())
                    or not any(sizes.values())):
                raise ValueError("bytes 须按文件记录非负整数字节数，且合计大于零")
            groups.add(group)
            saved += sum(sizes.values())
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"disk/saved.jsonl:{number}: {exc}") from exc
    if not groups:
        raise ValueError("disk/saved.jsonl 没有硬链接记录")
    return dict(groups=len(groups), saved_bytes=saved, saved_GiB=saved / 2**30)


def read_log(root, name, summarize):
    """Hash exactly the bytes consumed, including the original line endings."""
    digest = hashlib.sha256()

    def lines(stream):
        for raw in stream:
            digest.update(raw)
            yield raw.decode("utf-8")

    with (root / name).open("rb") as stream:
        result = summarize(lines(stream))
    return dict(source=name, sha256=digest.hexdigest(), **result)


def build_report(root=OUT):
    gpu = read_log(root, "gpu.csv", summarize_gpu)
    disk = read_log(root, "disk/saved.jsonl", summarize_hardlinks)
    notes = dict(
        sampling="整机利用率含占卡进程。先对每次采样的八卡取均值，再对各次采样等权平均。"
                 "均值和比例均未按时长加权，非等间隔采样时不能精确换算为时间占比。",
        reference="逐卡在项目显存 `run_MiB` 为正时保留整卡利用率，否则按 0 计。每卡对全部样本取均值，"
                  "再对八卡等权平均得到整机参考均值。"
                  "同卡其他进程也可能贡献负载，不能据此推算项目独占计算时间。",
        continuity=f"相邻采样间隔超过 {MAX_GAP} 秒即断开。时长取段内首末采样时间之差，单点计 0 分钟。"
                   "起止仅精确到采样点，无法判断两次采样之间的状态。",
        hardlinks="按 `run` 和 `snapshot` 分组，累加 `bytes` 中各文件的节省字节数，1 GiB = 2³⁰ 字节。"
                  "这两份记录无法确定磁盘剩余空间的最低值。",
    )
    if gpu["run_above_used_card_samples"]:
        notes["memory"] = (f"整卡与项目显存分两次查询，有 {gpu['run_above_used_card_samples']} 个卡次的 "
                           "`run_MiB` 高于 `used_MiB`，按原始读数计入。")
    return dict(gpu=gpu, hardlinks=disk, notes=notes)


def time_range(row):
    start = dt.datetime.fromisoformat(row["start_beijing"])
    end = dt.datetime.fromisoformat(row["end_beijing"])
    return f"北京时间 {start:%Y-%m-%d %H:%M:%S} 至 {end:%Y-%m-%d %H:%M:%S}"


def markdown(report):
    gpu, disk, notes = report["gpu"], report["hardlinks"], report["notes"]
    interval = "仅一次采样，无相邻间隔。"
    if gpu["max_gap_seconds"] is not None:
        interval = (f"最小采样间隔 {gpu['min_gap_seconds']:.6f} 秒，最大采样间隔 {gpu['max_gap_seconds']:.6f} 秒，"
                    f"超过 {gpu['gap_limit_seconds']} 秒的间隔共 {gpu['gaps_over_limit']} 次。")
    span = gpu["longest_all_zero"]
    duration = "未观察到全卡项目显存同时为零的样本。"
    if span is not None:
        duration = f"{time_range(span)}，连续 {span['samples']} 次采样，跨度 **{span['minutes']:.2f} 分钟**。"
    lines = [
        "# Stage 7 运行资源汇总", "",
        f"`gpu.csv` 采样范围为{time_range(gpu)}，共 {gpu['samples']} 次。",
        interval, "",
        f"整机按样本平均利用率 **{gpu['mean_util_pct']:.2f}%**，无项目显存按 0 计的参考均值 "
        f"**{gpu['zero_filled_mean_util_pct']:.2f}%**。", "",
        notes["sampling"], "", notes["reference"], "",
        "| GPU | 整卡平均利用率 | 项目显存正值样本数 | 正值样本比例 | 参考均值 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for card in gpu["per_gpu"]:
        lines.append(f"| {card['gpu']} | {card['mean_util_pct']:.2f}% | {card['run_positive_samples']} | "
                     f"{card['run_positive_fraction']:.2%} | {card['zero_filled_mean_util_pct']:.2f}% |")
    if "memory" in notes:
        lines.extend(["", notes["memory"]])
    lines.extend([
        "", "## 全卡项目显存同时为零的最长连续时段", "", duration, "", notes["continuity"], "",
        "## 硬链接节省空间", "",
        f"`disk/saved.jsonl` 共记录 {disk['groups']} 组，合计节省 **{disk['saved_GiB']:.2f} GiB**"
        f"（{disk['saved_bytes']} 字节）。", "", notes["hardlinks"], "",
    ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT, help="Stage 7 root containing gpu.csv and disk/saved.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="new or empty directory for resources.json and .md")
    args = parser.parse_args(argv)
    out = args.out
    try:
        if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
            raise FileExistsError(f"请指定全新或空的输出目录 {out}")
        report = build_report(args.root)
        files = {"resources.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                 "resources.md": markdown(report)}
        out.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            with (out / name).open("x", encoding="utf-8") as stream:
                stream.write(text)
            print(out / name)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
