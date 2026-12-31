"""Offline distribution diagnostics for the six completed Stage 7 long runs.

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 .venv/bin/python -B scripts/stage7_transfer.py
"""

import argparse
from collections import Counter, defaultdict
from importlib import metadata, util
import json
from pathlib import Path
from statistics import median

import numpy as np

if __package__:
    from . import stage7_factorial as factorial
    from . import stage7_hps as hps
else:
    import stage7_factorial as factorial
    import stage7_hps as hps


PAIRS = {hps.PRIMARY: "N4−V4", "n4_mix-rf_mix": "N4−RF", "v4_mix-rf_mix": "V4−RF"}
RUNS = {(arm, seed): f"{arm}_s{seed}_2400" for arm in hps.ARMS for seed in hps.SEEDS}
DESIGN = dict(steps=2400, seeds=list(hps.SEEDS), primary=hps.PRIMARY,
              draws=hps.DRAWS, bootstrap_seed=hps.BOOTSTRAP_SEED)
CONTENT_LIMIT = 75
METHOD = (
    "六个混合数据长训权重各训练 2,400 步。每条生成 1 张，512 px，20 步，CFG 4.0，批量 4，生成种子 42。",
    "筛后完整样本保留原始行号和重复行，类内按行等权，四类等权。按类分层配对重抽 "
    f"{hps.DRAWS:,} 次，随机种子 {hps.BOOTSTRAP_SEED}，六组与两项评分共用索引。"
    "每次先在相同训练种子内左减右，再等权平均 683、684，最后取 95% 百分位区间。",
    "去类只作诊断，每次从同一批抽样中去掉指定类，其余三类各占 1/3。"
    "所有去类结果并列，不能据此选结论或替换完整四类宏分。",
    "去重沿用 stage7_hps.normalized 的大小写折叠和空白合并。类内去重先按类别和规范化文本"
    "对每个权重的各行评分取均值，跨类同文在各自类别保留。全局去重再对同文本的类均值等权平均，"
    "按原文件类别顺序归入首次出现的类别。两种诊断均按合并后的单位分层重抽，四类等权。",
)
LIMITS = (
    "长训组的选择参考了开发结果，两套提示词此前均已使用。本分析在观察到反转后开展，"
    "存在选择性，不能视为独立确认。四类集在出图前按固定词表过滤，未评估被排除行的影响。"
    "类别、去类、去重及 RF 对照的区间均未做多重比较校正。",
    "Pexels 留出描述与训练 A 同源，HPSv2 的 photo 类不能代替该留出集。"
    "四类与本轮真实及合成训练描述的规范化交集均为零，仍可能有近义内容。"
    "两套提示词只在各自集合内配对，不能据此分离题材、措辞、长度、筛选或评分器响应的因果作用。",
    "HPSv2 是四类提示词来源，HPSv2.1 是两套数据共用的偏好代理评分，"
    "CLIP 衡量图文相似度（100 × max(余弦相似度, 0)）。两者量纲不同，均不能替代人工偏好、"
    "GenEval 组合正确率或结构错误率，也不能据此判定过拟合或评分偏差。",
    "只有两个固定训练种子，每条只有一次生成。区间只反映给定权重和生成设置下"
    "的提示词抽样波动，不推断训练方差或生成随机性。重复文本可能相关，区间含零不能证明等效。"
    "结论仅限这六个权重及两套已评提示词，不外推至原始全量、历史成绩、其他域或任务。",
)
TRUNCATION_NOTE = (
    "这里统计的是 HPSv2.1 打分器的文本输入。超限时只保留前 75 个内容 token，"
    "不能据此推断生成器发生截断，也不能套用为 CLIP 评分器的截断比例。"
    "同一提示词下六个权重共用评分文本。两套数据的截断与提示词域高度重合，"
    "无法从这些观测中单独识别截断的影响或据此解释差值反转。"
)


def estimate(values):
    """Row 0 is observed. Keep each draw intact through all reweightings."""
    result = hps.estimate(values)
    limits = np.quantile(values[1:], [.025, .975], axis=0).T
    result["category_ci95"] = dict(zip(hps.CATEGORIES, limits.tolist(), strict=True))
    omitted = {}
    for i, category in enumerate(hps.CATEGORIES):
        kept = np.delete(values, i, axis=1).mean(axis=1)
        omitted[category] = dict(macro=float(kept[0]), ci95=np.quantile(kept[1:], [.025, .975]).tolist())
    result["leave_one_out"] = omitted
    return result


def summarize(rows, inputs, *, draws=hps.DRAWS):
    if set(inputs) != set(RUNS.values()):
        raise ValueError("expected all six long runs")
    if {r["category"] for r in rows} != set(hps.CATEGORIES) or draws < 1:
        raise ValueError("expected four nonempty categories and positive draws")
    samples = hps.bootstrap(rows, inputs, draws=draws)
    metrics = {}
    for j, metric in enumerate(hps.METRICS):
        contrasts = {}
        for pair in PAIRS:
            left, right = pair.split("-")
            paired = {str(s): samples[RUNS[left, s]][:, :, j] - samples[RUNS[right, s]][:, :, j]
                      for s in hps.SEEDS}
            contrasts[pair] = dict(
                role="primary" if pair == hps.PRIMARY else "exploratory",
                by_seed={s: estimate(v) for s, v in paired.items()},
                mean=estimate(np.mean(list(paired.values()), axis=0)),
            )
        metrics[metric] = dict(contrasts=contrasts)
    return metrics


def collapse(rows, inputs, *, within_category):
    """Pool all aligned scores in the same order, before any resampling.

    The global check takes the within-category means as its input. Ties use
    the first category in the verified source order, independent of scores.
    """
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        text = hps.normalized(row["prompt"])
        groups[(row["category"], text) if within_category else text].append(i)
    pooled = [dict(category=rows[idx[0]]["category"], prompt=rows[idx[0]]["prompt"])
              for idx in groups.values()]
    scores = {name: np.stack([values[idx].mean(axis=0) for idx in groups.values()])
              for name, values in inputs.items()}
    return pooled, scores


def check_reference(metrics, source, filename):
    """Require the original protocol and every published paired estimate."""
    if any(source[k] != v for k, v in DESIGN.items()):
        raise ValueError(f"protocol mismatch in {filename}")
    for key in hps.METRICS:
        for pair in PAIRS:
            observed = metrics[key]["contrasts"][pair]
            expected = source["metrics"][key]["contrasts"][pair]
            for seed in ("mean", *map(str, hps.SEEDS)):
                a = observed["mean"] if seed == "mean" else observed["by_seed"][seed]
                b = expected["mean"] if seed == "mean" else expected["by_seed"][seed]
                if not b or any(a[k] != b[k] for k in ("macro", "ci95", "categories")):
                    raise ValueError(f"disagreement with {filename}: {key} {pair} {seed}")


def holdout(rows):
    """Reproduce only the 200-caption columns of the long-run report."""
    folder = hps.ROOT / "data/composition_followup"
    manifest = folder / "hps_holdout.jsonl"
    receipt = hps.load(folder / "receipt.json")["splits"]["hps_holdout"]
    captions = [r["caption"] for r in hps.read(manifest)]
    if len(captions) != 200 or receipt["count"] != 200 or receipt["sha256"] != hps.digest(manifest):
        raise ValueError("invalid holdout receipt")
    reference = {i: ("holdout", text) for i, text in enumerate(captions)}
    inputs = {m: {} for m in hps.METRICS}
    for run, name in RUNS.items():
        path = hps.OUT / "holdout" / name / "aux.jsonl"
        raw = factorial.read_run(path, hps.METRICS, {(i, 0) for i in reference}, reference)
        for key, values in raw.items():
            inputs[key][run] = factorial.strata(values, None, 1)
    metrics = {}
    for key, data in inputs.items():
        table = factorial.summarize(data, hps.SEEDS, hps.DRAWS, hps.BOOTSTRAP_SEED,
                                    arms=hps.ARMS, contrasts={p: p.split("-") for p in PAIRS},
                                    primary=hps.PRIMARY)
        metrics[key] = dict(contrasts=table["contrasts"])
    filename = "followup_long_2400.json"
    check_reference(metrics, hps.load(hps.OUT / filename), filename)
    texts = {hps.normalized(t) for t in captions}
    return dict(count=len(captions), median_words=median(len(t.split()) for t in captions),
                normalized_overlap=len(texts & {hps.normalized(r["prompt"]) for r in rows}),
                metrics=metrics), captions


def length_stats(lengths):
    """Count prompt rows, excluding start/end tokens. Exactly 75 fits."""
    truncated = sum(n > CONTENT_LIMIT for n in lengths)
    q25, mid, q75, p95 = np.quantile(lengths, [.25, .5, .75, .95]).tolist()
    return dict(count=len(lengths), truncated=truncated, fraction=truncated / len(lengths),
                min=min(lengths), q25=q25, median=mid, q75=q75, p95=p95, max=max(lengths))


def truncation(rows, captions):
    """Load only HPSv2's local BPE module, bypassing model and package imports."""
    package = util.find_spec("hpsv2")
    if package is None:
        raise ImportError("local hpsv2 package required, use .venv/bin/python")
    folder = Path(package.origin).parent / "src/open_clip"
    config = hps.load(folder / "model_configs/ViT-H-14.json")["text_cfg"]
    if "hf_tokenizer_name" in config or config["context_length"] != CONTENT_LIMIT + 2:
        raise ValueError("unexpected HPSv2.1 text configuration")
    path = folder / "tokenizer.py"
    spec = util.spec_from_file_location("hpsv2.src.open_clip.tokenizer", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    encode = module._tokenizer.encode
    # The same prompt is scored once per weight. Count it once, before deduplication.
    lengths = [len(encode(r["prompt"])) for r in rows]
    groups = defaultdict(list)
    over_limit = {}
    for row, n in zip(rows, lengths, strict=True):
        groups[row["category"]].append(n)
        if n > CONTENT_LIMIT:
            over_limit[row["prompt_id"]] = n
    return dict(tokenizer=spec.name + "._tokenizer.encode", version=metadata.version("hpsv2"),
                tokenizer_sha256=hps.digest(path), bpe_sha256=hps.digest(Path(module.default_bpe())),
                context_length=config["context_length"], content_limit=CONTENT_LIMIT,
                holdout=length_stats([len(encode(text)) for text in captions]), filtered=length_stats(lengths),
                categories={c: length_stats(v) for c, v in groups.items()},
                filtered_over_limit=over_limit, interpretation=TRUNCATION_NOTE)


def build_report():
    rows, audit = hps.prompts()
    source = hps.load(hps.FOLDER / "summary.json")
    if source["dataset"] != audit or source["generation_seed"] != 42 or source["batch"] != hps.BATCH:
        raise ValueError("dataset or generation mismatch in summary.json")
    inputs = {}
    for name in RUNS.values():
        if not source["runs"][name]["complete"]:
            raise ValueError(f"incomplete in summary.json: {name}")
        inputs[name] = hps.evaluation(name, rows, audit, run=False)
    metrics = summarize(rows, inputs)
    check_reference(metrics, source, "summary.json")

    def sensitivity(units, values):
        return dict(count=len(units), categories=dict(Counter(r["category"] for r in units)),
                    metrics=summarize(units, values))

    grouped, means = collapse(rows, inputs, within_category=True)
    unique, global_means = collapse(grouped, means, within_category=False)
    if len(unique) != audit["filtered"]["normalized_distinct"]:
        raise ValueError("normalized text count mismatch")
    categories = {r["prompt_id"]: r["category"] for r in rows}
    shared = [ids for ids in audit["filtered"]["duplicate_groups"] if len({categories[i] for i in ids}) > 1]
    lengths = {c: median(len(r["prompt"].split()) for r in rows if r["category"] == c)
               for c in hps.CATEGORIES}
    held, captions = holdout(rows)
    return dict(**DESIGN, generation_seed=42, batch=hps.BATCH, runs=list(inputs), dataset=audit,
                metrics=metrics, holdout=held, median_words=lengths, cross_category_groups=shared,
                hps_truncation=truncation(rows, captions),
                deduplicated=sensitivity(grouped, means), global_deduplicated=sensitivity(unique, global_means),
                method=METHOD, limitations=LIMITS)


def cell(result):
    low, high = result["ci95"]
    return f"{result['macro']:+.5f} [{low:+.5f}, {high:+.5f}]"


def findings(report):
    """Use the full sample for the comparison. Reweighting only diagnoses sensitivity."""
    def includes_zero(result):
        lo, hi = result["ci95"]
        return lo <= 0 <= hi

    pair = "n4_mix-rf_mix"
    held = report["holdout"]["metrics"]["hps"]["contrasts"][pair]["mean"]
    scores = report["metrics"]["hps"]["contrasts"][pair]["mean"]
    categories = scores["categories"]
    photo = categories["photo"] / len(categories)
    other = scores["macro"] - photo
    lines = [
        f"N4−RF 的 HPSv2.1 在留出集为 {cell(held)}，在完整四类为 {cell(scores)}。"
        f"按每类 1/4 分解，photo 贡献 {photo:+.6f}，其余三类合计贡献 {other:+.6f}。"
        f"去掉 photo 后重新等权为 {cell(scores['leave_one_out']['photo'])}。",
    ]
    best = max(categories, key=categories.get)
    if held["macro"] > categories[best]:
        lines.append(f"四类中最大的 N4−RF HPSv2.1 点估计为 {best} 的 {categories[best]:+.5f}。"
                     "只改变四类权重，无法用这些点估计重现留出集的增幅。此为描述性比较。")
    rf = [p for p in PAIRS if p.endswith("-rf_mix")]
    omitted = [report["metrics"]["hps"]["contrasts"][p]["mean"]["leave_one_out"] for p in rf]
    if all([c for c, v in row.items() if v["macro"] > 0] == ["photo"] and includes_zero(row["photo"])
           for row in omitted):
        lines.append("两个 RF 对照的 HPSv2.1 都仅在去掉 photo 时三类均值为正，且区间均含零。"
                     "这说明点估计的方向对类别构成敏感，不能据此认定其余三类有稳定增益。")
    sets = (report["holdout"], report)
    if all(d["metrics"][m]["contrasts"][p]["by_seed"][str(s)]["macro"] * sign > 0
           for d, sign in zip(sets, (1, -1), strict=True) for p in rf for m in hps.METRICS for s in hps.SEEDS):
        lines.append("两个训练种子上，N4−RF 和 V4−RF 的两项评分差都从留出集为正转为四类为负。"
                     "V4 未加入两项辅助损失也出现同样方向的变化，不能把反转单独归因于这两项。")
    if all(includes_zero(d["metrics"][m]["contrasts"][hps.PRIMARY]["mean"]) for d in sets for m in hps.METRICS):
        lines.append("主对照 N4−V4 在两套提示词上的两项双种子宏分区间均含零，"
                     "未见稳定的整体增益。分类结果只用于探索。")
    clip = report["metrics"]["clip"]["contrasts"]
    if all(max(clip[p]["mean"]["categories"].values()) < 0 for p in rf):
        lines.append("CLIP 的两个 RF 对照在四类中的双种子平均差均为负，去掉任一类后仍为负。"
                     "各类区间见下表，方向一致不代表每类区间都排除零。")
    if all(report[k]["metrics"][m]["contrasts"][p]["mean"]["macro"] < 0
           for k in ("deduplicated", "global_deduplicated") for m in hps.METRICS for p in rf):
        lines.append("类内与全局去重后，两个 RF 对照的 HPSv2.1 和 CLIP 四类宏分差均为负。")
    return lines


def truncation_table(data):
    lines = [
        "## HPSv2.1 打分器的文本截断",
        "",
        f"使用本地 hpsv2 {data['version']} 的 `{data['tokenizer']}` 计算每条原文的内容 token 数。"
        f"ViT-H-14 上下文共 {data['context_length']} 位，起始和结束标记各占 1 位，"
        f"仅长度严格超过 {data['content_limit']} 才截断。按原行计数，不乘权重数，未剔除超限行。",
        "",
        "| 数据 | 超限 / 总行数 | 截断比例 | 最短 | P25 | 中位数 | P75 | P95 | 最长 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stats in {"Pexels 留出": data["holdout"], "HPSv2 筛后": data["filtered"],
                        **data["categories"]}.items():
        lengths = " | ".join(f"{stats[k]:g}" for k in ("min", "q25", "median", "q75", "p95", "max"))
        lines.append(f"| {name} | {stats['truncated']} / {stats['count']} | {stats['fraction']:.3%} | {lengths} |")
    if data["filtered_over_limit"]:
        ids = "、".join(f"`{key}`（{n}）" for key, n in data["filtered_over_limit"].items())
        lines.extend(["", f"筛后超限行及其原始内容 token 数为 {ids}。"])
    return [*lines, "", data["interpretation"]]


def markdown(report):
    audit = report["dataset"]
    full, held = audit["filtered"], report["holdout"]
    within, unique = report["deduplicated"], report["global_deduplicated"]
    lines = [
        "# Stage 7 · 长训权重的提示词分布敏感性",
        "",
        f"主结果保留筛后全部 {full['count']:,} 行。主对照 N4−V4（`{report['primary']}`）"
        "检验同一 4B 教师速度场上联合增加隐藏关系与空间注意力的效果。"
        "N4−RF、V4−RF 是与真值 RF 的探索性对照，无法单独识别辅助项作用。",
        "",
        "## 两套提示词的配对差与 95% 区间",
        "",
        "| 评分 | 对照 | 留出 200 双种子 | 四类 683 | 四类 684 | 四类双种子等权 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m, label in hps.METRICS.items():
        for pair, title in PAIRS.items():
            data = report["metrics"][m]["contrasts"][pair]
            cells = [cell(held["metrics"][m]["contrasts"][pair]["mean"])]
            cells.extend(cell(data["by_seed"][str(s)]) for s in hps.SEEDS)
            lines.append(f"| {label} | {title} | " + " | ".join(cells) + f" | {cell(data['mean'])} |")
    lines.extend(["", *("- " + line for line in findings(report)), "", "## 样本与统计口径", "",
                  f"HPSv2 原始 {audit['original']['count']:,} 行。留出 {held['count']} 条与筛后四类的"
                  f"规范化文本交集为 {held['normalized_overlap']} 条。留出描述按空白分词的长度中位数为 "
                  f"{held['median_words']:g}，仅用于描述文本差异，不代表模型分词数或截断量。",
                  "", "| 类别 | 筛后原行 | 类内去重 | 全局去重 | 空白分词长度中位数 |",
                  "|---|---:|---:|---:|---:|"])
    for c in hps.CATEGORIES:
        lines.append(f"| {c} | {full['categories'][c]} | {within['categories'][c]} | "
                     f"{unique['categories'][c]} | {report['median_words'][c]:g} |")
    lines.extend([f"| 合计 | {full['count']} | {within['count']} | {unique['count']} | — |", "",
                  *("- " + line for line in report["method"]),
                  "- 跨类重复组为 " + "、".join(" / ".join(ids) for ids in report["cross_category_groups"]) + "。",
                  "- 以 `stage7_hps` 只读核验筛后六组的设置、批次、图像哈希、评分配对和完成回执。"
                  "留出集按原清单核对六组评分。各对照的分种子与平均宏分、区间及分类点估计分别与"
                  " `summary.json` 和 `../followup_long_2400.json` 一致。", "",
                  *truncation_table(report["hps_truncation"])])
    for m, label in hps.METRICS.items():
        means = [report["metrics"][m]["contrasts"][p]["mean"] for p in PAIRS]
        for title, omitted in (("分类配对差", False), ("逐类去除后其余三类等权，仅诊断", True)):
            lines.extend(["", f"## {label} · {title}（双种子均值与 95% 区间）", "",
                          f"| {'去掉的类别' if omitted else '类别'} | " + " | ".join(PAIRS.values()) + " |",
                          "|---|---:|---:|---:|"])
            for c in hps.CATEGORIES:
                values = [v["leave_one_out"][c] if omitted else
                          dict(macro=v["categories"][c], ci95=v["category_ci95"][c]) for v in means]
                lines.append(f"| {c} | " + " | ".join(map(cell, values)) + " |")
    lines.extend(["", "## 规范化文本去重 · 双种子四类等权差与 95% 区间", "",
                  "| 评分 | 对照 | 完整原行 | 类内去重 | 全局去重 |", "|---|---|---:|---:|---:|"])
    for m, label in hps.METRICS.items():
        for pair, title in PAIRS.items():
            values = [cell(r["metrics"][m]["contrasts"][pair]["mean"]) for r in (report, within, unique)]
            lines.append(f"| {label} | {title} | " + " | ".join(values) + " |")
    lines.extend(["", "分种子、去重后分类与去类结果保存在 `transfer.json`。",
                  "", "## 解释边界", "", *("- " + line for line in report["limitations"])])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="recompute and print Markdown without writing")
    args = parser.parse_args(argv)
    paths = [hps.FOLDER / f"transfer.{suffix}" for suffix in ("json", "md")]
    if not args.check:
        for path in paths:
            if path.exists() or path.is_symlink():
                parser.error(f"{path} exists, use --check for a read-only run")
    try:
        report = build_report()
        text = markdown(report)
        if args.check:
            print(text, end="")
            return
        data = json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2) + "\n"
        for path, content in zip(paths, (data, text), strict=True):
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
            print(path)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
