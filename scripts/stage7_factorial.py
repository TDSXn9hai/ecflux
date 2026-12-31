"""CPU-only paired Stage 7 tables for two fixed training seeds."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

# stage7_stats also imports its sibling stage7_train by name.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_stats import estimate, strata  # noqa: E402
from stage7_train import OUT  # noqa: E402


ARMS = ("rf", "vel", "legacy", "vh", "va", "new", "v4", "n4",
        "rf_mix", "vel_mix", "new_mix", "v4_mix", "n4_mix")
PRIMARY = "new-vel"
PAIRS = (
    PRIMARY, "new-legacy", "new-vh", "new-va", "vh-vel", "va-vel", "legacy-vel",
    "new_mix-vel_mix", "n4-v4", "n4_mix-v4_mix",
    "v4-vel", "n4-new", "v4_mix-vel_mix", "n4_mix-new_mix",
    "vel_mix-vel", "new_mix-new", "v4_mix-v4", "n4_mix-n4", "rf_mix-rf",
    "vel-rf", "new-rf", "v4-rf", "n4-rf",
    "vel_mix-rf_mix", "new_mix-rf_mix", "v4_mix-rf_mix", "n4_mix-rf_mix",
)
CONTRASTS = {name: name.split("-") for name in PAIRS}
# Each interaction subtracts two already paired, per-prompt contrasts.
for mix, real in (("new_mix-vel_mix", PRIMARY), ("n4_mix-v4_mix", "n4-v4")):
    CONTRASTS[f"({mix})-({real})"] = (mix, real)
METRICS = {"geneval": "GenEval", "hps": "HPSv2.1", "clip": "CLIP"}
CI = "按类分层，以提示词为单位配对重抽，绑定各组、生成种子和训练种子。95% 百分位区间不推断训练方差。"
NOTES = (
    "混合组每完整轮用 9B 合成图替换 20% 训练位置。`v4`、`n4` 分别对应 4B 的 `vel`、`new`。",
    "探索性表末两行为新损失 × 混合的差分之差，先算混合组差值，再减去真实组差值。",
)


def read_run(path, metrics, expected, reference):
    """Keep image provenance until validated and read both holdout scores together."""
    raw = {m: {} for m in metrics}
    remaining = expected.copy()
    layouts = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "geneval" in raw:
            image = Path(r["filename"])
            i, j = int(image.parents[1].name), int(image.stem)
            category = r["tag"]
            if r["correct"] not in (0, 1):
                raise ValueError(f"non-binary correctness at {i}")
        else:
            i, j = int(r["prompt_id"].removeprefix("holdout-")), 0
            if r["prompt_id"] != f"holdout-{i:03}":
                raise ValueError(f"unexpected prompt ID {r['prompt_id']}")
            category = r.get("category", "holdout")
            image = Path(r["image_path"]) if "image_path" in r else None
        if (i, j) not in remaining:
            raise ValueError(f"duplicate or unexpected image {(i, j)}")
        remaining.remove((i, j))
        # Old holdout files omit seed and batch_index. Both follow from the fixed grid.
        layouts.add(tuple(k in r for k in ("seed", "batch_index", "image_path")))
        if r.get("seed", 42 + j) != 42 + j or r.get("batch_index", i % 4) != i % 4:
            raise ValueError(f"wrong generation seed or batch index at {(i, j)}")
        if image is not None:
            run = image.parents[2].name
            folder = image.parents[3].name if len(image.parts) >= 5 else ""
            if (image.parts[-3:] != (f"{i:05}", "samples", f"{j:04}.png")
                    or (run and run != path.parent.name)
                    or (folder.startswith(("geneval_", "holdout")) and folder != path.parent.parent.name)):
                raise ValueError(f"wrong image path {image}")
        text = r["prompt"]
        if not all(isinstance(x, str) and x.strip() for x in (category, text)):
            raise ValueError(f"missing category or prompt at {i}")
        if reference.setdefault(i, (category, text)) != (category, text):
            raise ValueError(f"unpaired category or prompt at {i}")
        for metric, values in raw.items():
            score = float(r["correct"]) if metric == "geneval" else r[metric]
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError(f"invalid {metric} at {i}")
            values[category, i, j] = text, score
    if remaining or len(layouts) != 1:
        raise ValueError(f"incomplete grid or metadata, {len(remaining)} missing images")
    return raw


def load_dataset(root, steps, seeds, geneval_samples=None, *, arms=ARMS):
    if geneval_samples is None:
        folder, filename, metrics = "holdout", "aux.jsonl", ("hps", "clip")
        prompts, samples = 200, 1
    else:
        folder, filename, metrics = f"geneval_{geneval_samples}", "results.jsonl", ("geneval",)
        prompts, samples = 553, geneval_samples
    expected = {(i, j) for i in range(prompts) for j in range(samples)}
    inputs = {m: {} for m in metrics}
    missing, reference = [], {}
    for arm in arms:
        for seed in seeds:
            path = root / folder / f"{arm}_s{seed}_{steps}" / filename
            if not path.exists():
                missing.append(str(path.relative_to(root)))
                continue
            try:
                raw = read_run(path, metrics, expected, reference)
                for metric, values in raw.items():
                    groups = strata(values, None, samples)
                    if metric == "geneval" and len(groups) != 6:
                        raise ValueError("expected six GenEval categories")
                    inputs[metric][arm, seed] = groups
            except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
    runs = inputs[metrics[0]]
    counts = {k: len(v) for k, v in next(iter(runs.values()), {}).items()}
    coverage = dict(prompts=prompts, samples=samples, categories=counts,
                    generation_seeds=list(range(42, 42 + samples)),
                    available=len(runs), expected=len(arms) * len(seeds), missing=missing)
    return inputs, coverage


def summarize(inputs, seeds, draws, bootstrap_seed, *, arms=ARMS, contrasts=CONTRASTS, primary=PRIMARY):
    """Combine aligned prompt vectors before computing any bootstrap quantile."""
    vectors = dict(inputs)
    for name, (left, right) in contrasts.items():
        for s in seeds:
            if (left, s) in vectors and (right, s) in vectors:
                a, b = vectors[left, s], vectors[right, s]
                vectors[name, s] = {c: a[c] - b[c] for c in a}

    def stats(groups):
        # Identical category and prompt ordering gives all cells the same draws.
        return estimate(groups, np.random.default_rng(bootstrap_seed), draws)

    def row(name):
        values = {str(s): vectors[name, s] for s in seeds if (name, s) in vectors}
        average = None
        if len(values) == 2:
            a, b = values.values()
            average = stats({c: (a[c] + b[c]) / 2 for c in a})
        return dict(by_seed={s: stats(v) for s, v in values.items()}, mean=average)

    return dict(arms={name: row(name) for name in arms},
                contrasts={name: dict(role="primary" if name == primary else "exploratory", **row(name))
                           for name in contrasts})


def build_report(root=OUT, *, steps=800, seeds=(681, 682), samples=2, draws=10000, bootstrap_seed=7241,
                 arms=ARMS, contrasts=CONTRASTS, primary=PRIMARY):
    if len(seeds) != 2 or len(set(seeds)) != 2 or min(seeds) < 0:
        raise ValueError("expected two distinct nonnegative training seeds")
    if steps < 1 or draws < 1 or bootstrap_seed < 0 or samples not in (1, 2, 4):
        raise ValueError("invalid steps, draws, bootstrap seed or number of GenEval samples")
    available = set(arms)
    if not arms or len(available) != len(arms) or (primary is not None and primary not in contrasts):
        raise ValueError("invalid arms or primary contrast")
    for name, (left, right) in contrasts.items():
        if name in available or left == right or not {left, right} <= available:
            raise ValueError(f"invalid contrast {name}")
        available.add(name)  # Later interactions can use already paired contrasts.
    geneval, gen_counts = load_dataset(Path(root), steps, seeds, samples, arms=arms)
    holdout, aux_counts = load_dataset(Path(root), steps, seeds, arms=arms)
    coverage = dict(geneval=gen_counts, hps=aux_counts, clip=aux_counts)
    missing = gen_counts["missing"] + aux_counts["missing"]
    metrics = {m: summarize(v, seeds, draws, bootstrap_seed, arms=arms, contrasts=contrasts, primary=primary)
               for m, v in {**geneval, **holdout}.items()}
    return dict(steps=steps, seeds=list(seeds), samples=samples, draws=draws, bootstrap_seed=bootstrap_seed,
                ci=CI, primary=primary, coverage=coverage, missing=missing, metrics=metrics)


def markdown(report, *, title="Stage 7 配对结果", notes=NOTES):
    first, second = map(str, report["seeds"])
    metrics = report["metrics"]
    lines = [
        f"# {title} · {report['steps']} 步",
        "",
        f"训练种子固定为 {first} 和 {second}。GenEval 每条生成 {report['samples']} 张，留出集每条 1 张。",
        "先在提示词内平均生成结果，再对各类均值等权平均。差值为左减右，均使用原始分数尺度。",
        f"{report['ci']}重抽 {report['draws']} 次，随机种子 {report['bootstrap_seed']}。",
        "缺表示所需文件未齐。只有两个训练种子都配对完整才报告均值。探索性区间未做多重比较校正。",
    ]

    def table(title, label, rows, signed=True):
        def cell(result):
            if result is None:
                return "缺"
            lo, hi = result["ci95"]
            value = result["macro"]
            point = f"{value:+.5f}" if signed else f"{value:.5f}"
            return f"{point} [{lo:.5f}, {hi:.5f}]"

        lines.extend(["", f"## {title}", "",
                      f"| {label} | {first} [95% CI] | {second} [95% CI] | 双种子均值 [95% CI] |",
                      "|---|---:|---:|---:|"])
        for name, row in rows:
            a, b = (row["by_seed"].get(s) for s in (first, second))
            lines.append(f"| `{name}` | {cell(a)} | {cell(b)} | {cell(row['mean'])} |")

    if report["primary"] is not None:
        primary = {m: metrics[m]["contrasts"][report["primary"]] for m in METRICS}
        table(f"主对照 `{report['primary']}`", "指标", [(label, primary[m]) for m, label in METRICS.items()])
        lines.append("")
        for m, row in primary.items():
            if row["mean"] is not None:
                a, b = (round(v["macro"], 12) for v in row["by_seed"].values())
                direction = "均上升" if min(a, b) > 0 else "均下降" if max(a, b) < 0 else "方向不一致或有零效应"
                lines.append(f"- {METRICS[m]} 在两个训练种子上{direction}。")
        hps = primary["hps"]
        for name, result in [*hps["by_seed"].items(), ("均值", hps["mean"])]:
            if result is not None:
                flag = "超过" if round(result["macro"], 12) < -0.003 else "未超过"
                lines.append(f"- {name} 对应的 HPS 降幅{flag} 0.003。")

    lines.extend(["", "## 数据覆盖", "",
                  "| 指标 | 完整组次 / 计划组次 | 每组提示词 × 张数 | 生成种子 | 各类提示词数 |",
                  "|---|---:|---:|---|---|"])
    for m, c in report["coverage"].items():
        counts = ", ".join(f"{k} {n}" for k, n in c["categories"].items()) or "缺"
        seeds = ", ".join(map(str, c["generation_seeds"]))
        lines.append(f"| {METRICS[m]} | {c['available']} / {c['expected']} | {c['prompts']} × {c['samples']} "
                     f"| {seeds} | {counts} |")
    lines.extend(["", "每个组和训练种子的组合计一次。HPS 与 CLIP 共用留出集记录。"
                  "按生成序号校验种子，按提示词编号对 4 取余校验批内位置。旧文件整列缺省时按此规则推定。",
                  *notes])
    for m, label in METRICS.items():
        data = metrics[m]
        table(f"{label} 各组得分", "组", data["arms"].items(), signed=False)
        table(f"{label} 探索性对比", "对比",
              [(k, v) for k, v in data["contrasts"].items() if v["role"] == "exploratory"])
    lines.extend(["", f"## 缺失文件（{len(report['missing'])}）", ""])
    lines.extend(f"- `{path}`" for path in report["missing"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT, help="Stage 7 evaluation root")
    parser.add_argument("--out", type=Path, help="output directory or .md/.json path (writes both formats)")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seeds", nargs=2, type=int, default=[681, 682])
    parser.add_argument("--samples", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=7241)
    args = parser.parse_args(argv)
    out = args.out or args.root
    if out.suffix not in (".md", ".json") or out.is_dir():
        out = out / f"factorial_{args.steps}_{args.samples}_{args.seeds[0]}_{args.seeds[1]}"
    try:
        report = build_report(args.root, steps=args.steps, seeds=args.seeds, samples=args.samples,
                              draws=args.draws, bootstrap_seed=args.bootstrap_seed)
    except ValueError as exc:
        parser.error(str(exc))
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    text = markdown(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(payload + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(f"{out.with_suffix('.md')} + {out.with_suffix('.json')} ({len(report['missing'])} missing files)")


if __name__ == "__main__":
    main()
