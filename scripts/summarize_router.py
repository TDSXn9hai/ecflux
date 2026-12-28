"""Summarize frozen test replay with matched random masks and paired group CIs.

.venv-eval/bin/python scripts/summarize_router.py --replay run --out report \
    --draws 10000 --seed 20261225

The quality columns in methods.csv are unweighted category means. cloud_rate
is the actual request rate. Each random row represents one distinct test K.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.replay_router import MODEL_FIELDS, PRIMARY, iter_routes  # noqa: E402

QUALITY = ("t2i", "hps", "clip")
STATS = (*QUALITY, "cloud_calls", "cloud_rate", "edge_calls", "cascade_calls")
STRATEGIES = {"direct": "直接路由", "cascade": "HPS 级联"}
STRATIFICATION = "按 group_id 涉及的类别集合分层，层内按组等量有放回抽样。跨类别同组共享抽中次数，组内全部提示词和生成种子一起保留。"


def _primary(p):
    return p["strategy"] in STRATEGIES and tuple(p[k] for k in MODEL_FIELDS) == PRIMARY


def _read(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def _policies(path):
    policies = {}
    for p in _read(path / "policies.jsonl"):
        name = p["policy_id"]
        if name in policies or p["n"] < 1 or p["strategy"] not in ("edge", "cloud", "random", *STRATEGIES):
            raise ValueError(f"duplicate or invalid policy {name}")
        policies[name] = p
    if not {"edge", "cloud"} <= policies.keys() or not any(map(_primary, policies.values())):
        raise ValueError("missing edge, cloud or primary policy")
    n = policies["edge"]["n"]
    if any(p["n"] != n or p["cloud_rate"] != p["cloud_calls"] / n for p in policies.values()):
        raise ValueError("inconsistent request counts or cloud rates")
    if policies["edge"]["cloud_calls"] or policies["cloud"]["cloud_calls"] != n:
        raise ValueError("invalid edge or cloud baseline")
    return policies


def _logs(path, policies):
    """Check the common request order before using any positional random masks."""
    expected = {k for k, p in policies.items() if p["strategy"] != "random"}
    keys = None
    stream = iter_routes(path, include_random=False)
    for name, block in groupby(stream, key=lambda r: r["policy_id"]):
        if name not in expected:
            raise ValueError(f"duplicate or unexpected log for {name}")
        expected.remove(name)
        policy = policies[name]
        rows = list(block)
        if len(rows) != policy["n"] or any(r["split"] != "test" or r.get("status", "ok") != "ok"
                                          or r["strategy"] != policy["strategy"] for r in rows):
            raise ValueError(f"{name}: missing or failed test requests")
        ids = [(r["prompt_id"], r["seed"], r["category"], r["group_id"]) for r in rows]
        if keys is None:
            if name != "edge" or [k[:2] for k in ids] != sorted({k[:2] for k in ids}):
                raise ValueError("expected unique sorted edge requests first")
            keys = ids
        elif keys != ids:
            raise ValueError(f"{name}: request order or identity mismatch")
        quality = np.array([(r["score"], r["hps"], r["clip"]) for r in rows], dtype=float)
        if not np.isfinite(quality).all():
            raise ValueError(f"{name}: non-finite quality")
        calls = np.array([(r["cloud_called"], r["edge_called"], r["decision"] == "cascade") for r in rows])
        if calls.dtype != bool or tuple(calls.sum(axis=0)) != (
                policy["cloud_calls"], policy["edge_calls"], policy["cascade_calls"]):
            raise ValueError(f"{name}: inconsistent call counts")
        yield policy, keys, quality, calls
    if expected:
        raise ValueError(f"missing route log for {min(expected)}")


def _masks(path, policies):
    """Yield one (repeats, requests) boolean matrix per actual call count."""
    n = policies["edge"]["n"]
    expected = {k for k, p in policies.items() if p["strategy"] == "random"}
    counts = {p["cloud_calls"] for p in policies.values() if p["strategy"] in STRATEGIES}
    seeds = None
    for k, block in groupby(_read(path / "random_masks.jsonl"), key=lambda r: r["cloud_calls"]):
        if k not in counts:
            raise ValueError(f"unexpected or repeated random K={k}")
        counts.remove(k)
        masks, runs = [], []
        for row in block:
            name = row["policy_id"]
            if name not in expected:
                raise ValueError(f"duplicate or unexpected random mask {name}")
            expected.remove(name)
            p = policies[name]
            idx = np.asarray(row["cloud_indices"])
            if (row["n"] != n or p["cloud_calls"] != k or p["random_seed"] != row["random_seed"]
                    or p["edge_calls"] != n - k or p["cascade_calls"] != 0 or idx.shape != (k,)
                    or (k and (idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= n))):
                raise ValueError(f"invalid random mask {name}")
            mask = np.zeros(n, dtype=bool)
            if k:
                mask[idx] = True
            if mask.sum() != k:
                raise ValueError(f"duplicate random indices for {name}")
            masks.append(mask)
            runs.append(p)
        current = {p["random_seed"] for p in runs}
        missing = [name for name in expected if policies[name]["cloud_calls"] == k]
        if missing:
            raise ValueError(f"missing random mask for {min(missing)}")
        if len(current) != len(runs) or (seeds is not None and current != seeds):
            raise ValueError("inconsistent random seeds")
        seeds = current
        yield k, runs, np.stack(masks)
    if expected or counts:
        raise ValueError("missing random masks or matched call count")


def _stats(quality, calls, categories):
    """Inputs have shape (runs, requests, 3). Keep runs separate through macro averaging."""
    def measure(indices):
        scores = quality[:, indices, :].mean(axis=1)
        cloud, edge, cascade = calls[:, indices, :].sum(axis=1).T
        return np.column_stack((scores, cloud, cloud / len(indices), edge, cascade))

    by_category = {c: measure(indices) for c, indices in categories.items()}
    overall = measure(np.arange(quality.shape[1]))
    overall[:, :3] = np.mean([s[:, :3] for s in by_category.values()], axis=0)
    return {None: overall, **by_category}


def _summary_rows(meta, stats, categories):
    for category, values in stats.items():
        fields = meta if category is None else {
            key: meta[key] for key in ("policy_id", "strategy", *MODEL_FIELDS, "budget")}
        row = dict(fields, category=category, matched_k=meta["cloud_calls"],
                   n=meta["n"] if category is None else len(categories[category]), repeats=len(values))
        means = values[0] + (values - values[0]).mean(axis=0)
        row.update(zip(STATS, means.tolist()))
        if category is None:
            for field in STATS[3:]:
                row[field] = meta[field]
        if len(values) > 1:
            std = values.std(axis=0, ddof=1)
            std[np.ptp(values, axis=0) == 0] = 0
            row.update(zip((f"{s}_std" for s in STATS), std.tolist()))
        yield row


def paired_bootstrap(differences, categories, groups, draws, seed):
    """Return percentile bounds for all paired differences, grouped by category and macro.

    differences has one row per request and one column per comparison/metric.
    Within each category, resampled group sums are divided by the resampled
    request count, so a group with multiple prompts retains its original weight.
    """
    if draws < 1:
        raise ValueError("draws must be positive")
    rng = np.random.default_rng(seed)
    membership = defaultdict(set)
    for category, indices in categories.items():
        for i in indices:
            membership[groups[i]].add(category)
    strata = defaultdict(list)
    for group, labels in membership.items():
        strata[tuple(sorted(labels))].append(group)
    ids = {g: i for i, g in enumerate(membership)}
    group_idx = np.array([ids[g] for g in groups])
    cells = {}
    for category, indices in categories.items():
        active, inverse, sizes = np.unique(group_idx[indices], return_inverse=True, return_counts=True)
        sums = np.zeros((len(active), differences.shape[1]))
        np.add.at(sums, inverse, differences[indices])
        cells[category] = active, sizes, sums

    samples = {c: np.empty((draws, differences.shape[1])) for c in [None, *categories]}
    for start in range(0, draws, 256):
        batch = min(256, draws - start)
        weights = np.empty((batch, len(ids)))
        for members in strata.values():
            m = len(members)
            weights[:, [ids[g] for g in members]] = rng.multinomial(m, np.full(m, 1 / m), size=batch)
        macro = np.zeros((batch, differences.shape[1]))
        for category, (active, sizes, sums) in cells.items():
            freq = weights[:, active]
            denom = (freq * sizes).sum(axis=1, keepdims=True)
            values = np.einsum("ij,jk->ik", freq, sums) / denom
            samples[category][start:start + batch] = values
            macro += values
        samples[None][start:start + batch] = macro / len(cells)
    bounds = {c: np.percentile(values, [2.5, 97.5], axis=0) for c, values in samples.items()}
    info = dict(groups=len(ids), cross_category_groups=sum(len(v) > 1 for v in membership.values()),
                strata=[dict(categories=list(labels), groups=len(members)) for labels, members in strata.items()])
    return bounds, info


def _comparisons(methods, by_category, quality, categories, groups, draws, seed):
    lookup = {(r["policy_id"], r["category"]): r for r in methods + by_category}
    targets, differences = [], []
    for p in filter(_primary, methods):
        name = p["policy_id"]
        for ref in ("random", "edge", "cloud"):
            baseline = f"random-{p['matched_k']}" if ref == "random" else ref
            targets.append((p, ref, baseline))
            differences.append(quality[name] - quality[baseline])
    bounds, info = paired_bootstrap(np.column_stack(differences), categories, groups, draws, seed)
    rows = []
    for i, (p, ref, baseline) in enumerate(targets):
        for category, limits in bounds.items():
            measured = lookup[p["policy_id"], category]
            reference = lookup[baseline, category]
            for j, metric in enumerate(QUALITY):
                low, high = limits[:, len(QUALITY) * i + j]
                rows.append(dict(policy_id=p["policy_id"], strategy=p["strategy"], budget=p["budget"],
                                 matched_k=p["matched_k"], reference=ref, reference_id=baseline,
                                 category=category, metric=metric, estimate=measured[metric],
                                 reference_mean=reference[metric], delta=measured[metric] - reference[metric],
                                 ci_low=float(low), ci_high=float(high)))
    return rows, info


def compute(replay, draws=10000, seed=20261225):
    path = Path(replay)
    policies = _policies(path)
    quality, methods, by_category, random_runs = {}, [], [], []
    primary_counts = {p["cloud_calls"] for p in policies.values() if _primary(p)}
    for p, keys, scores, calls in _logs(path, policies):
        if p["strategy"] == "edge":
            indices = defaultdict(list)
            for i, (_, _, category, _) in enumerate(keys):
                indices[category].append(i)
            categories = {c: np.array(idx) for c, idx in sorted(indices.items())}
            groups = [key[3] for key in keys]
        if p["strategy"] in ("edge", "cloud") or _primary(p):
            quality[p["policy_id"]] = scores
        stats = _stats(scores[None, ...], calls[None, ...], categories)
        overall, *details = _summary_rows(p, stats, categories)
        methods.append(overall)
        by_category.extend(details)

    for k, runs, mask in _masks(path, policies):
        scores = np.where(mask[:, :, None], quality["cloud"], quality["edge"])
        calls = np.stack((mask, ~mask, np.zeros_like(mask)), axis=2)
        stats = _stats(scores, calls, categories)
        name = f"random-{k}"
        meta = dict(runs[0], policy_id=name, random_seed=None)
        overall, *details = _summary_rows(meta, stats, categories)
        methods.append(overall)
        by_category.extend(details)
        for p, values in zip(runs, stats[None]):
            random_runs.append(dict(p, **dict(zip(QUALITY, values.tolist()))))
        if k in primary_counts:
            # Center on the first run to keep identical selections exactly equal.
            quality[name] = scores[0] + (scores - scores[0]).mean(axis=0)

    comparisons, info = _comparisons(methods, by_category, quality, categories, groups, draws, seed)
    metadata = dict(draws=draws, seed=seed, ci=0.95, stratification=STRATIFICATION, **info,
                    n=len(keys), categories=list(categories), generation_seeds=sorted({k[1] for k in keys}),
                    random_repeats=len(runs), random_std_ddof=1, primary=dict(zip(MODEL_FIELDS, PRIMARY)))
    return dict(metadata=metadata, methods=methods, by_category=by_category,
                random_runs=random_runs, comparisons=comparisons)


def _macro_deltas(report):
    return {(r["policy_id"], r["reference"]): r for r in report["comparisons"]
            if r["category"] is None and r["metric"] == "t2i"}


def _markdown(report):
    info = report["metadata"]
    deltas = _macro_deltas(report)
    methods = {r["policy_id"]: r for r in report["methods"]}
    points = [p for p in methods.values() if _primary(p) and p["budget"] == 0.3]
    lines = ["# 路由回放 · 30% 名义预算", "",
             f"主模型为 `emb+struct` BCE，训练种子 42。测试集含 {info['n']:,} 次请求，"
             f"覆盖 {len(info['categories'])} 类，每条提示词有 {len(info['generation_seeds'])} 个生成种子。"
             "T2I、HPS 和 CLIP 先按类求均值，再对各类等权平均。云率为实际调用数 K 除以请求数。", ""]
    if points:
        lines.extend(["| 策略 | K | 云率 | 端生成数 | T2I | 同 K 随机均值 ± 标准差 | 差值及 95% 区间 | 相对全端 | 相对全云 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        findings = []
        for p in points:
            name = p["policy_id"]
            d = deltas[name, "random"]
            label = STRATEGIES[p["strategy"]]
            std = methods[d["reference_id"]].get("t2i_std")
            spread = f" ± {std:.5f}" if std is not None else ""
            lines.append(f"| {label} | {p['matched_k']} | {p['cloud_rate']:.2%} | {p['edge_calls']:.0f} | "
                         f"{p['t2i']:.5f} | {d['reference_mean']:.5f}{spread} | "
                         f"{d['delta']:+.5f} [{d['ci_low']:+.5f}, {d['ci_high']:+.5f}] | "
                         f"{deltas[name, 'edge']['delta']:+.5f} | {deltas[name, 'cloud']['delta']:+.5f} |")
            if d["ci_low"] > 0:
                findings.append(f"{label}的 T2I 高于同 K 随机均值。")
            elif d["ci_high"] < 0:
                findings.append(f"{label}的 T2I 低于同 K 随机均值。")
            else:
                findings.append(f"{label}的差值区间包含零，证据不足以判断优劣。")
        lines.extend(["", "".join(findings)])
    else:
        lines.append("本次未回放 30% 名义预算，其他预算结果见 `comparisons.csv`。")
    lines.extend(["", f"差值均为策略减参照。每个实际 K 共 {info['random_repeats']} 次固定随机分配，"
                  "标准差按重复间样本标准差计算。区间固定这些分配，逐请求减去随机均值后做配对 bootstrap，"
                  f"共 {info['draws']:,} 次，种子 {info['seed']}，取 2.5% 和 97.5% 分位数。", "",
                  STRATIFICATION + f"共 {info['groups']} 组，其中 {info['cross_category_groups']} 组跨类别。"
                  "只有一组的层每次固定出现一次。", "",
                  "![实际云率与组合质量](quality_vs_cloud.png)", "",
                  "![相对同调用数随机的组合分差](paired_deltas.png)"])
    return "\n".join(lines) + "\n"


def _plots(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    styles = {"direct": ("Direct", "#126a96", "o"), "cascade": ("HPS cascade", "#bd4a18", "D")}
    methods = report["methods"]
    primary = list(filter(_primary, methods))
    random = sorted((r for r in methods if r["strategy"] == "random"), key=lambda r: r["cloud_rate"])
    deltas = _macro_deltas(report)
    budgets = sorted({r["budget"] for r in primary})

    def canvas(title):
        fig, ax = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
        ax.set_title(title, loc="left", pad=14, weight="bold", fontsize=14)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bcc5cd")
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#e3e8ed")
        ax.set_axisbelow(True)
        return fig, ax

    def save(fig, ax, name):
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=5, frameon=False, fontsize=9)
        fig.savefig(out / name, dpi=165)
        plt.close(fig)

    fig, ax = canvas("T2I-CompBench quality by actual cloud use")
    for strategy, (label, color, marker) in styles.items():
        rows = sorted((r for r in primary if r["strategy"] == strategy), key=lambda r: r["cloud_rate"])
        ax.plot([r["cloud_rate"] for r in rows], [r["t2i"] for r in rows],
                color=color, label=label, marker=marker, markersize=8 if strategy == "direct" else 4,
                linestyle="-" if strategy == "direct" else "--", lw=2)
    ax.errorbar([r["cloud_rate"] for r in random], [r["t2i"] for r in random],
                yerr=[r.get("t2i_std", 0) for r in random], color="#63707d", label="Random ± SD",
                marker=".", linestyle="--", capsize=3, lw=1.2)
    for r in methods:
        if r["strategy"] in ("edge", "cloud"):
            ax.scatter(r["cloud_rate"], r["t2i"], marker="s", s=45, color="#30383e" if r["strategy"] == "edge"
                       else "#33866d", label="All " + r["strategy"])
    ax.set(xlabel="Actual cloud call rate", ylabel="Macro T2I score", xlim=(-0.035, 1.035))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, ax, "quality_vs_cloud.png")

    fig, ax = canvas("Macro T2I difference from matched random · 95% CI")
    ax.axhline(0, lw=1, color="#52606d")
    for offset, (strategy, (label, color, marker)) in zip((-0.1, 0.1), styles.items()):
        rows = [p for p in primary if p["strategy"] == strategy]
        x = [budgets.index(p["budget"]) + offset for p in rows]
        results = [deltas[p["policy_id"], "random"] for p in rows]
        ax.vlines(x, [r["ci_low"] for r in results], [r["ci_high"] for r in results], color=color, lw=2)
        ax.scatter(x, [r["delta"] for r in results], marker=marker, color=color, label=label, zorder=3)
    ax.set_xticks(range(len(budgets)), [f"{b:.0%}" for b in budgets])
    ax.set(xlabel="Nominal cloud budget", ylabel="Policy minus random", xlim=(-0.5, len(budgets) - 0.5))
    save(fig, ax, "paired_deltas.png")


def summarize(replay, out, draws=10000, seed=20261225):
    report = compute(replay, draws, seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        root = Path(tmp)
        for name in ("methods", "by_category", "random_runs", "comparisons"):
            rows = report[name]
            columns = dict.fromkeys(key for row in rows for key in row)
            with (root / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(columns))
                writer.writeheader()
                writer.writerows(rows)
        (root / "summary.json").write_text(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
        (root / "summary.md").write_text(_markdown(report), encoding="utf-8")
        _plots(report, root)
        for file in root.iterdir():
            file.replace(out / file.name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args(argv)
    try:
        report = summarize(args.replay, args.out, args.draws, args.seed)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Summarized {len(report['methods'])} methods on {report['metadata']['n']} requests in {args.out}")


if __name__ == "__main__":
    main()
