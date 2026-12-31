"""Evaluate two-seed image selection against anonymous structure ratings, on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import stage7_paired_structure as paired
else:
    import stage7_paired_structure as paired


images = paired.review.images
STUDIES = {
    "ai_review": ("full", "pruned", "base", "cloud"),
    "review_bridge/report": ("full",),
    "review_deployment/report": ("full",),
}
SEED = 812813
DRAWS = 10000


def grid(rows, model):
    items = {}
    keys = [(p, s) for p in paired.PROMPTS for s in paired.GENERATION_SEEDS]
    for row in rows:
        if row["model"] != model:
            continue
        key = row["prompt_id"], row["seed"]
        if key in items:
            raise ValueError(f"{model}: duplicate record {key}")
        items[key] = row
    if set(items) != set(keys):
        raise ValueError(f"{model}: incomplete prompt or seed pairing")
    return [items[k] for k in keys]


def inputs(root, observations, model):
    folder = root / "structure" / model
    aux = folder / "aux.jsonl"
    manifest = grid(images.read(folder / "manifest.jsonl"), model)
    ratings = grid(observations, model)
    scores = grid(images.read(aux), model)
    for m, r, s in zip(manifest, ratings, scores, strict=True):
        if r["human"] is not False or r["ai_severity"] not in paired.review.GRADES:
            raise ValueError("expected AI structure ratings")
        if any(r[k] != m[k] or s[k] != m[k] for k in paired.MANIFEST_FIELDS):
            raise ValueError(f'{model}: unmatched image {m["prompt_id"]}')
        image = folder / f'{m["prompt_id"]}_{m["seed"]}.png'
        if images.digest(image) != m["image_sha256"]:
            raise ValueError(f"image changed: {image}")
    grades = np.array([-1 if r["ai_severity"] == "NA" else int(int(r["ai_severity"]) >= 2)
                       for r in ratings]).reshape(-1, 2)
    metrics = {k: np.array([s[k] for s in scores], dtype=float).reshape(-1, 2) for k in ("hps", "clip")}
    return grades, metrics, images.digest(aux)


def estimate(grades, scores, draws):
    """Grades are -1 for NA, 0 for pass and 1 for a clear or severe error."""
    if (grades.ndim != 2 or grades.shape[1] != 2 or grades.shape != scores.shape
            or not np.isin(grades, [-1, 0, 1]).all() or not np.isfinite(scores).all()):
        raise ValueError("invalid two-image data")
    valid = (grades >= 0).all(axis=1)
    different = valid & (grades[:, 0] != grades[:, 1])
    # The selector sees only the proxy scores. The evaluation masks are applied afterwards.
    best = scores == scores.max(axis=1, keepdims=True)
    weights = best / best.sum(axis=1, keepdims=True)
    error = (grades == 1).astype(float)
    selected = (error * weights).sum(axis=1)
    random = error.mean(axis=1)

    def ratio(values, eligible):
        den = eligible[draws].sum(axis=1)
        include = den > 0
        if not eligible.any():
            return dict(value=None, ci95=None, valid_draws=0)
        num = np.where(eligible, values, 0.0)[draws].sum(axis=1)
        return dict(value=float(values[eligible].mean()),
                    ci95=np.quantile(num[include] / den[include], [.025, .975]).tolist(),
                    valid_draws=int(include.sum()))

    return dict(prompts=len(grades), both_visible=int(valid.sum()), discordant=int(different.sum()),
                ties_on_discordant=int((different & best.all(axis=1)).sum()),
                correct=ratio(1 - selected, different),
                random_error=ratio(random, valid), selected_error=ratio(selected, valid),
                error_delta=ratio(selected - random, valid),
                random_na=float((grades < 0).mean()), selected_na=float(((grades < 0) * weights).sum(axis=1).mean()))


def report(root):
    rng = np.random.default_rng(SEED)
    draws = np.hstack([rng.integers(i, i + 40, (DRAWS, 40)) for i in (0, 40, 80)])
    runs = []
    for study, models in STUDIES.items():
        path = root / study / "observations.jsonl"
        observations = images.read(path)
        for model in models:
            grades, metrics, digest = inputs(root, observations, model)
            runs.append(dict(study=study, model=model, observations_sha256=images.digest(path),
                             scores_sha256=digest, metrics={k: estimate(grades, s, draws)
                                                           for k, s in metrics.items()}))
    return dict(primary="ai_review/full/hps/error_delta", draws=DRAWS, bootstrap_seed=SEED,
                seeds=paired.GENERATION_SEEDS, runs=runs)


def markdown(data):
    def pct(x):
        return f"{x:.2%}" if x is not None else "无"

    def interval(row):
        if row["value"] is None:
            return "无"
        lo, hi = row["ci95"]
        return f"{row['value']*100:+.2f} [{lo*100:+.2f}, {hi*100:+.2f}]"

    lines = [
        "# 同题生成两张，代理分数能否选出结构更完整的图", "",
        "事后探索。每个模型每题固定 812、813 两张图。每次只看一个自动指标，选择分数高的图，同分各计一半。"
        "参照为从原两张中等概率选一张的期望。主比较为首轮历史 `full` 按 HPSv2.1 选图的错误率差。",
        "AI 观察中 2、3 级计为错误。两张均可判时才计算错误率。仅一张错误时，选对率指选中 0、1 级的比例。"
        "选后 NA 和随机 NA 以全部 120 题为分母。选图不读取观察结果。",
        f"差值为选高分减等概率，单位为百分点。按类别内提示词整组重抽 {data['draws']:,} 次，种子 {data['bootstrap_seed']}。"
        "区间仅反映固定生成种子和 AI 观察下的题目抽样波动，未校正多重比较。复评使用相同图片，分轮列示。", "",
        "| 观察轮次 | 模型 | 指标 | 双方可判 | 仅一张错 | 选对率 | 随机错误率 | 选后错误率 | 差值 [95% 区间] | 随机 NA | 选后 NA |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for run in data["runs"]:
        for metric, row in run["metrics"].items():
            label = "HPSv2.1" if metric == "hps" else "CLIP"
            lines.append(f"| {run['study'].split('/')[0]} | {run['model']} | {label} | {row['both_visible']} | "
                         f"{row['discordant']} | {pct(row['correct']['value'])} | {pct(row['random_error']['value'])} | "
                         f"{pct(row['selected_error']['value'])} | {interval(row['error_delta'])} | "
                         f"{pct(row['random_na'])} | {pct(row['selected_na'])} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(images.OUT.parent)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "selection.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.out / "selection.md").write_text(markdown(result))
