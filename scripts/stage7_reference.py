"""Pair two-seed stage 7 students with the fixed historical deployment weights."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import stage7_factorial as factorial
else:
    import stage7_factorial as factorial


HISTORY = ("base", "pruned", "full", "cloud")
ARMS = ("v4_mix", "n4_mix", "rf_mix")
EXTRA = ("rv4_mix", "rn4_mix", "capp_mix", "capp31_mix")
SEEDS = (683, 684)


def mean_groups(first, second):
    if first.keys() != second.keys() or any(first[k].shape != second[k].shape for k in first):
        raise ValueError("different prompt groups")
    return {k: (v + second[k]) / 2 for k, v in first.items()}


def summarize(data, arms, draws):
    def stat(groups):
        return factorial.estimate(groups, np.random.default_rng(7241), draws)

    def delta(left, right):
        return stat({k: v - right[k] for k, v in left.items()})

    result = {"history": {name: stat(data[name]) for name in HISTORY}, "candidates": {}}
    result["full-pruned"] = delta(data["full"], data["pruned"])
    for arm in arms:
        runs = {s: data[f"{arm}_s{s}_2400"] for s in SEEDS}
        # Compare each model with the very same full run. Average prompt-level
        # differences within a draw, preserving both training seeds together.
        avg = mean_groups(*runs.values())
        result["candidates"][arm] = dict(
            mean=stat(avg), vs_full=delta(avg, data["full"]), vs_base=delta(avg, data["base"]),
            vs_pruned=delta(avg, data["pruned"]),
            vs_full_by_seed={str(s): delta(g, data["full"]) for s, g in runs.items()},
        )
    return result


def build(root, arms, draws=10_000):
    if draws < 1 or not arms or len(arms) != len(set(arms)):
        raise ValueError("invalid draws or models")
    names = list(HISTORY) + [f"{a}_s{s}_2400" for a in arms for s in SEEDS]
    report = dict(draws=draws, bootstrap_seed=7241, seeds=list(SEEDS), steps=2400, metrics={})
    for folder, file, metrics, count, samples in [
        ("geneval_4", "results.jsonl", ("geneval",), 553, 4),
        ("holdout", "aux.jsonl", ("hps", "clip"), 200, 1),
    ]:
        reference, data = {}, {m: {} for m in metrics}
        expected = {(i, j) for i in range(count) for j in range(samples)}
        for name in names:
            path = root / folder / name / file
            if folder == "geneval_4" and not (path.parent / "scores.json").is_file():
                raise ValueError(f"incomplete evaluation for {name}")
            rows = factorial.read_run(path, metrics, expected, reference)
            for metric in metrics:
                groups = factorial.strata(rows[metric], None, samples)
                if len(groups) != (6 if metric == "geneval" else 1):
                    raise ValueError(f"unexpected categories for {name}")
                data[metric][name] = groups
        for metric in metrics:
            report["metrics"][metric] = summarize(data[metric], arms, draws)
    return report


def markdown(report):
    def interval(row):
        lo, hi = row["ci95"]
        return f"{row['macro']:+.5f} [{lo:+.5f}, {hi:+.5f}]"

    lines = [
        "# 2,400 步候选权重与固定历史参照", "",
        "历史 `base`、`pruned`、`full`、`cloud` 分别为原始 4B、仅剪枝、历史 20,000 步、原始 9B。"
        "每个历史模型只评一次，候选模型使用 683、684 两个训练种子。`cap` 开头的候选采用重新恢复的起点。",
        "GenEval 每条 4 张，553 条，六类等权。留出 HPSv2.1 和 CLIP 各用同一组 200 张图。"
        f"按提示词分层配对重抽 {report['draws']:,} 次，随机种子 {report['bootstrap_seed']}。"
        "保留全部生成种子，固定历史参照，在提示词内先对两个训练种子平均，再取 95% 百分位区间。",
        "本表用于比较部署候选。各方法的训练数据、步数、恢复起点或损失不同，无法归因给单项改动。"
        "区间不涵盖重新训练的波动，未对探索性多重比较进行校正。",
    ]
    for metric, table in report["metrics"].items():
        lines.extend(["", f"## {factorial.METRICS[metric]}", "",
                      "历史分数为 " + "，".join(f"`{n}` {r['macro']:.5f}" for n, r in table["history"].items())
                      + f"。`full` 减 `pruned` 为 {interval(table['full-pruned'])}。", "",
                      "| 候选 | 均值 | 相对 full 683 | 相对 full 684 | 相对 full 等权 [95% 区间] | 相对 base 等权 [95% 区间] |",
                      "|---|---:|---:|---:|---:|---:|"])
        for arm, row in table["candidates"].items():
            d = row["vs_full_by_seed"]
            lines.append(f"| `{arm}` | {row['mean']['macro']:.5f} | {d['683']['macro']:+.5f} | "
                         f"{d['684']['macro']:+.5f} | {interval(row['vs_full'])} | {interval(row['vs_base'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    result = build(factorial.OUT, ARMS + (EXTRA if args.extension else ()))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "reference.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.out / "reference.md").write_text(markdown(result))
