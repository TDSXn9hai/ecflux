r"""离线汇总 Stage 7 的 AI 结构观察，按提示词配对，固定训练和生成种子。

.venv/bin/python -B scripts/stage7_paired_structure.py --plan long --reports report683 report684 --out paired_long
.venv/bin/python -B scripts/stage7_paired_structure.py --plan capacity --reports report681_682 --out paired_capacity
.venv/bin/python -B scripts/stage7_paired_structure.py --arms v4_mix n4_mix rf_mix --seeds 681 --steps 800 \
    --reports outputs/stage7_20261228/review4/report --out demo681

每个源目录须含 stage7_candidate_review.py 的 observations.jsonl 和 summary.json。
按 arms 顺序两两比较，后者减前者。仅指定一个训练种子时只做单种子演示。
"""

import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import re

import numpy as np

if __package__:
    from . import stage7_candidate_review as review
else:
    import stage7_candidate_review as review


PLANS = {
    "long": (("v4_mix", "n4_mix", "rf_mix"), (683, 684), 2400),
    "capacity": (("capp_mix", "capf_mix", "capd_mix", "capp31_mix"), (681, 682), 800),
}
GENERATION_SEEDS = review.images.SEEDS
GROUPS = {cat: [f"{cat}-{i:03}" for i in range(1, 41)] for cat in review.CATEGORIES}
PROMPTS = [pid for group in GROUPS.values() for pid in group]
LABELS = {"overall": "总体", "people": "人物", "objects": "物品", "scenes": "景物与建筑"}
MANIFEST_FIELDS = ("prompt_id", *review.blind.PROMPT_FIELDS, "model", "seed", "image_path", "image_sha256")
CI = "类别内按提示词有放回重抽，所有组和训练种子共享抽样，保留两次生成。95% 百分位区间仅反映提示词抽样波动，不能推断训练方差。"
SENSITIVITY = "敏感性界限以全样本为分母，保留已知判断。下界只将来源的 NA 计为错误，上界只将目标的 NA 计为错误。"


def _check_settings(draws, seed):
    if type(draws) is not int or draws < 1 or type(seed) is not int or seed < 0:
        raise ValueError("重抽次数须为正整数，重抽种子须为非负整数")


def _read_report(folder, prompts):
    """Verify the exported bytes, original image manifest and all published statistics."""
    summary_path = folder / "summary.json"
    raw = summary_path.read_bytes()
    summary = review.blind._parse(raw, summary_path)
    protocol = summary.pop("protocol")
    if (protocol["schema"] != review.SCHEMA or protocol["human"] is not False
            or not re.fullmatch("[0-9a-f]{64}", protocol["study_id"])):
        raise ValueError("需要带轮次标识的候选模型 AI 观察报告")
    path = folder / "observations.jsonl"
    data = path.read_bytes()
    if review.blind._digest(data) != protocol["observations_sha256"]:
        raise ValueError("observations.jsonl 的 SHA-256 与 summary.json 不符")
    _check_settings(protocol["draws"], protocol["seed"])
    models = list(summary["overall"]["models"])
    if len(models) < 2 or any(not m.replace("_", "").isalnum() for m in models):
        raise ValueError("源报告模型名无效")

    rows, codes, hashes = {}, set(), set()
    for number, line in enumerate(data.splitlines(), 1):
        r = review.blind._parse(line, f"{path}:{number}")
        model, pid, gen = r["model"], r["prompt_id"], r["seed"]
        key = (model, pid, gen)
        if (model not in models or pid not in GROUPS.get(r["category"], ())
                or type(gen) is not int or gen not in GENERATION_SEEDS or key in rows):
            raise ValueError(f"重复或无效的模型、提示词或生成种子 {key}")
        if (r["human"] is not False or r["study_id"] != protocol["study_id"]
                or r["ai_severity"] not in review.GRADES or not r["reason"].strip()
                or r["batch"] not in protocol["ratings"] or not r["code"] or r["code"] in codes):
            raise ValueError(f"AI 观察的轮次、盲码、等级或理由无效 {key}")
        meta = tuple(r[field] for field in review.blind.PROMPT_FIELDS)
        if (not all(isinstance(v, str) and v.strip() for v in meta)
                or prompts.setdefault(pid, meta) != meta):
            raise ValueError(f"提示词、类别、难度或观察重点不一致 {pid}")
        if (Path(r["image_path"]).parts[-2:] != (model, f"{pid}_{gen}.png")
                or not re.fullmatch("[0-9a-f]{64}", r["image_sha256"]) or r["image_sha256"] in hashes):
            raise ValueError(f"图片路径或摘要无效或重复 {key}")
        rows[key] = r
        codes.add(r["code"])
        hashes.add(r["image_sha256"])

    # stage7_images.validate writes the full model × prompt × generation grid in this order.
    manifest = []
    for key in product(models, PROMPTS, GENERATION_SEEDS):
        if key not in rows:
            raise ValueError(f"缺少 {key}，每个模型须有 240 张")
        entry = {field: rows[key][field] for field in MANIFEST_FIELDS}
        manifest.append(json.dumps(entry, ensure_ascii=False) + "\n")
    if review.blind._digest("".join(manifest).encode()) != protocol["manifest_sha256"]:
        raise ValueError("逐图记录还原的 manifest_sha256 与源清单摘要不符")
    if review.summarize(rows.values(), models, protocol["draws"], protocol["seed"]) != summary:
        raise ValueError("复算的分组或配对统计与 summary.json 不符")
    source = dict(directory=str(folder), summary_sha256=review.blind._digest(raw), models=models,
                  schema=protocol["schema"], draws=protocol["draws"], seed=protocol["seed"],
                  study_id=protocol["study_id"], manifest_sha256=protocol["manifest_sha256"],
                  observations_sha256=protocol["observations_sha256"])
    return rows, source


def _load(reports, requested):
    scores, prompts, sources = {}, {}, []
    missing = set(requested)
    for folder in reports:
        try:
            rows, source = _read_report(Path(folder), prompts)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"{folder} 源报告核验失败，{exc}") from exc
        selected = requested.intersection(source["models"])
        if not selected:
            raise ValueError(f"{folder} 不含所选组、训练种子和步数对应的模型")
        if selected - missing:
            raise ValueError(f"源报告重复包含模型 {sorted(selected - missing)}")
        missing -= selected
        scores.update((key, r["ai_severity"]) for key, r in rows.items() if key[0] in selected)
        source["selected"] = sorted(selected)
        sources.append(source)
    if missing:
        raise ValueError(f"缺少指定模型 {sorted(missing)}")
    return scores, sources


def _equal_weight(by_seed, samples):
    if len(by_seed) == 1:
        return None
    first, second = by_seed.values()
    delta = None
    if first["paired_n"] and second["paired_n"]:
        delta = (first["failure_rate_delta"] + second["failure_rate_delta"]) / 2
    # Filter *jointly* before taking the two ratios. Never pool the denominators.
    n = np.stack([sample.sum(axis=1) for sample in samples])
    valid = (n > 0).all(axis=0)
    ci = None
    if valid.any():
        net = np.stack([sample[:, 1] - sample[:, 2] for sample in samples])
        draws = (net[:, valid] / n[:, valid]).mean(axis=0)
        ci = np.quantile(draws, [.025, .975]).tolist()
    return dict(failure_rate_delta=delta, ci95=ci, valid_draws=int(valid.sum()),
                lower=(first["lower"] + second["lower"]) / 2, upper=(first["upper"] + second["upper"]) / 2)


def _scope(scores, runs, arms, seeds, ids, indices):
    total = len(ids) * len(GENERATION_SEEDS)
    models, failed, judged = {}, {}, {}
    for model in runs.values():
        grades = np.array([[scores[model, pid, gen] for gen in GENERATION_SEEDS] for pid in ids])
        failed[model] = np.isin(grades, ("2", "3"))
        judged[model] = grades != "NA"
        counts = Counter(grades.flat)
        errors, valid = int(failed[model].sum()), int(judged[model].sum())
        models[model] = dict(n=total, counts={g: counts[g] for g in review.GRADES}, judged=valid,
                             severe=errors, rate=review.blind._ratio(errors, valid),
                             lower=errors / total, upper=(errors + total - valid) / total)
    contrasts = {}
    for source, target in combinations(arms, 2):
        by_seed, samples = {}, []
        for seed in seeds:
            a, b = runs[source, seed], runs[target, seed]
            both = judged[a] & judged[b]
            x, y = failed[a], failed[b]
            counts, sample = review._draws(indices, both & ~x & ~y, both & ~x & y, both & x & ~y, both & x & y)
            pair = review.blind._summarize_pairs((a, b), total, counts, sample)
            left, right = models[a], models[b]
            pair.update(source_na=left["counts"]["NA"], target_na=right["counts"]["NA"],
                        both_na=int((~judged[a] & ~judged[b]).sum()),
                        lower=right["lower"] - left["upper"], upper=right["upper"] - left["lower"])
            by_seed[str(seed)] = pair
            samples.append(sample)
        contrasts[f"{target}-{source}"] = dict(source=source, target=target, by_seed=by_seed,
                                              mean=_equal_weight(by_seed, samples))
    return dict(prompts=len(ids), models=models, contrasts=contrasts)


def build_report(reports, *, arms=PLANS["long"][0], seeds=PLANS["long"][1], steps=PLANS["long"][2],
                 draws=10000, bootstrap_seed=83011):
    _check_settings(draws, bootstrap_seed)
    if len(arms) < 2 or len(set(arms)) != len(arms) or any(not a.replace("_", "").isalnum() for a in arms):
        raise ValueError("请指定至少两个不同的合法组名")
    if len(seeds) not in (1, 2) or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("请指定一个或两个不同的非负训练种子")
    if type(steps) is not int or steps < 1:
        raise ValueError("步数须为正整数")
    runs = {(a, s): f"{a}_s{s}_{steps}" for a in arms for s in seeds}
    scores, sources = _load(reports, set(runs.values()))
    protocol = dict(schema="stage7-paired-structure-v1", human=False, arms=list(arms), seeds=list(seeds),
                    single_seed_demo=len(seeds) == 1,
                    steps=steps, generation_seeds=list(GENERATION_SEEDS), draws=draws,
                    bootstrap_seed=bootstrap_seed, bootstrap=CI, sensitivity=SENSITIVITY,
                    primary="2、3 计错误。各训练种子分别按共同可判图计算目标减来源，双种子等权。零分母记 null。")
    report = dict(protocol=protocol, sources=sources)
    rng = np.random.default_rng(bootstrap_seed)
    # Match candidate_review's category order and random stream for direct single-run checks.
    for name in (*GROUPS, "overall"):
        ids, parts = [], []
        for group in (GROUPS.values() if name == "overall" else [GROUPS[name]]):
            parts.append(rng.integers(len(ids), len(ids) + len(group), size=(draws, len(group))))
            ids.extend(group)
        report[name] = _scope(scores, runs, arms, seeds, ids, np.hstack(parts))
    return report


def _points(value):
    return "无" if value is None else f"{value * 100:+.2f}"


def _interval(bounds):
    return "无" if bounds is None else f"[{_points(bounds[0])}, {_points(bounds[1])}]"


def markdown(report):
    p = report["protocol"]
    seeds = "、".join(map(str, p["seeds"]))
    gen = "、".join(map(str, p["generation_seeds"]))
    lines = [
        f"# Stage 7 AI 结构观察 · {p['steps']} 步",
        "",
        f"训练种子 {seeds}，生成种子 {gen}。每组每个训练种子 120 条提示词 × 2 张。每图一次 AI 观察，未经真人评审。",
        "等级 2、3 计错误，0（正常）和 1（轻微异常）不计错误。仅比较同一提示词、同一生成种子下双方均可判的图片。"
        "差值、区间及界限单位均为百分点，负值表示目标的错误率更低。",
        "",
        f"{p['bootstrap']}重抽 {p['draws']:,} 次，随机种子 {p['bootstrap_seed']}。",
    ]
    if p["single_seed_demo"]:
        lines.append("**单训练种子演示**，未计算双种子均值。")
    else:
        lines.append("每个训练种子先算（新增 − 修复）/ 共同可判数，再将两次差值等权平均。"
                     "等权区间仅使用两个训练种子均有共同可判样本的重抽。")
    lines.extend(["", "修复指从 2、3 级降至 0、1 级，新增则相反。任一方 NA 即排除，双方 NA 仅排除一次。零分母记为「无」。",
                  p["sensitivity"]])
    if set(p["arms"]) <= set(PLANS["capacity"][0]):
        lines.append("容量组的训练种子仅覆盖后续蒸馏，剪枝恢复使用种子 681。结构观察不能证明参数量相等。")
    if len(report["sources"]) > 1:
        lines.append("数据来自多份 AI 报告，不同轮次的评分尺度可能有差异。")

    for scope, label in LABELS.items():
        block = report[scope]
        lines.extend(["", f"## {label} · {block['prompts']} 条提示词", "",
                      "| 目标 − 来源 | 训练种子 | 错误率差 | 配对 95% 区间 | 有效重抽 | NA 敏感性界限 |",
                      "|---|---:|---:|---:|---:|---:|"])
        details = ["", "| 来源 → 目标 | 种子 | 共同可判 / 总数 | 来源错误率 | 目标错误率 | 修复 | 新增 | 排除 | NA 来源 / 目标 / 双方 |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for contrast in block["contrasts"].values():
            a, b = contrast["source"], contrast["target"]
            rows = dict(contrast["by_seed"])
            if contrast["mean"] is not None:
                rows["等权"] = contrast["mean"]
            for seed, row in rows.items():
                bounds = _interval((row["lower"], row["upper"]))
                lines.append(f"| `{b}` − `{a}` | {seed} | {_points(row['failure_rate_delta'])} | "
                             f"{_interval(row['ci95'])} | {row['valid_draws']:,} | {bounds} |")
                if seed == "等权":
                    continue
                left, right = row["source_failure_rate"], row["target_failure_rate"]
                rates = f"{left:.2%} | {right:.2%}" if row["paired_n"] else "无 | 无"
                details.append(f"| `{a}` → `{b}` | {seed} | {row['paired_n']} / {row['total']} | {rates} | "
                               f"{row['repairs']} | {row['new_failures']} | {row['excluded']} | "
                               f"{row['source_na']} / {row['target_na']} / {row['both_na']} |")
        lines.extend(details)
    lines.extend(["", "## 来源核验", "", "已核对逐图文件和清单的 SHA-256，并复算各源报告的统计量。完整摘要见 JSON。", ""])
    for source in report["sources"]:
        lines.append(f"- `{source['directory']}`，轮次 `{source['study_id']}`")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reports", "--report", type=Path, action="extend", nargs="+", required=True,
                        help="一个或多个源报告目录，可合并提供或按训练种子分开")
    parser.add_argument("--plan", choices=PLANS, default="long", help="预设长训或容量组，可逐项覆盖")
    parser.add_argument("--arms", nargs="+", help="按顺序两两对照的组名")
    parser.add_argument("--seeds", type=int, nargs="+", help="训练种子，单种子仅供演示")
    parser.add_argument("--steps", type=int, help="训练步数")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=83011)
    parser.add_argument("--out", type=Path, required=True, help="新的独立输出目录")
    args = parser.parse_args(argv)
    arms, seeds, steps = PLANS[args.plan]
    out = args.out
    try:
        if out.exists() or out.is_symlink():
            raise ValueError(f"{out} 已存在，请指定新目录")
        if any(out.resolve().is_relative_to(path.resolve()) for path in args.reports):
            raise ValueError("请将输出放在源报告目录之外")
        report = build_report(args.reports, arms=args.arms or arms, seeds=args.seeds or seeds,
                              steps=steps if args.steps is None else args.steps,
                              draws=args.draws, bootstrap_seed=args.bootstrap_seed)
        files = {"paired_structure.md": markdown(report),
                 "paired_structure.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"}
        out.mkdir(parents=True, mode=0o700)
        for name, text in files.items():
            with (out / name).open("x", encoding="utf-8") as f:
                f.write(text)
            print(out / name)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
