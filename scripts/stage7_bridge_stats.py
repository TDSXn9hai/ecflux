"""仅用 CPU 汇总 Stage 7 同轮匿名 AI 复评，并诊断同图跨轮观察的可靠性。

.venv/bin/python -B scripts/stage7_bridge_stats.py --out outputs/stage7_20261228/bridge_stats

读取 review_bridge/report 的完整报告，以及 ai_review、review_long/report 的 observations.jsonl。
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import stage7_paired_structure as paired
else:
    import stage7_paired_structure as paired


ROOT = paired.review.images.OUT.parent
BRIDGE = Path("review_bridge/report")
ARMS, SEEDS, STEPS = paired.PLANS["long"]
REFERENCES = ("full", "base")
PRIMARY = "n4_mix-full"
LONG = {(arm, seed): f"{arm}_s{seed}_{STEPS}" for arm in ARMS for seed in SEEDS}
HISTORY = {
    "ai_review": (Path("ai_review"), REFERENCES),
    "review_long": (Path("review_long/report"), tuple(LONG.values())),
}
DEPLOY = Path("review_deployment/report")
CAPACITY = ("capp_mix", "capp31_mix")
CAP_MODELS = {(a, s): f"{a}_s{s}_{STEPS}" for a in CAPACITY for s in SEEDS}
CAP_HISTORY = {
    "ai_review": HISTORY["ai_review"],
    "review_extension": (Path("review_extension/report"), tuple(CAP_MODELS.values())),
}
blind = paired.review.blind


def _binary(grade):
    if grade == "NA":
        return "NA"
    return "错误" if grade in ("2", "3") else "非错误"


def _agreement(cells):
    """行是旧轮，列是复评。二元一致性只使用左上方的共同可判四格。"""
    a, b = cells["非错误", "非错误"], cells["非错误", "错误"]
    c, d = cells["错误", "非错误"], cells["错误", "错误"]
    joint = a + b + c + d
    lost = cells["非错误", "NA"] + cells["错误", "NA"]
    gained = cells["NA", "非错误"] + cells["NA", "错误"]
    both_na = cells["NA", "NA"]
    total = joint + lost + gained + both_na
    old, new = joint + lost, joint + gained
    # 用整数边际积计算 κ，机会一致率为 1 或没有共同可判图时分母恰为 0。
    expected = (a + b) * (a + c) + (c + d) * (b + d)
    return dict(
        n=total, old_judged=old, new_judged=new, old_na=total - old, new_na=total - new,
        old_judged_rate=blind._ratio(old, total), new_judged_rate=blind._ratio(new, total),
        judged_rate_delta=blind._ratio(new - old, total),
        both_judged=joint, judged_to_na=lost, na_to_judged=gained, both_na=both_na,
        both_pass=a, pass_to_fail=b, fail_to_pass=c, both_fail=d,
        binary_agreement=blind._ratio(a + d, joint), chance_agreement=blind._ratio(expected, joint**2),
        kappa=blind._ratio((a + d) * joint - expected, joint**2 - expected),
    )


def _history(root, source, bridge=BRIDGE, history=HISTORY):
    # _load 只返回等级。再次读取同一份已核验的逐图文件，保留跨轮核对所需的清单字段。
    path = root / bridge / "observations.jsonl"
    data = path.read_bytes()
    if blind._digest(data) != source["observations_sha256"]:
        raise ValueError(f"{path} 在核验后发生变化")
    rows = (blind._parse(line, path) for line in data.splitlines())
    current = {r["image_sha256"]: r for r in rows}
    by_source, provenance, pooled = {}, {}, Counter()
    for name, (folder, models) in history.items():
        pending = {sha: r for sha, r in current.items() if r["model"] in models}
        path = root / folder / "observations.jsonl"
        data = path.read_bytes()
        cells = Counter()
        study_ids = set()
        for number, line in enumerate(data.splitlines(), 1):
            location = f"{path}:{number}"
            old = blind._parse(line, location)
            if not isinstance(old, dict) or not isinstance(old.get("image_sha256"), str):
                raise ValueError(f"{location} 缺少图片摘要或格式错误")
            sha = old["image_sha256"]
            if name == "ai_review" and old.get("model") in ("pruned", "cloud") and sha not in current:
                continue
            if (name == "review_extension" and old.get("model") in
                    {f"{a}_s{s}_2400" for a in ("rv4_mix", "rn4_mix") for s in SEEDS}
                    and sha not in current):
                continue
            new = pending.pop(sha, None)
            if new is None:
                raise ValueError(f"{location} 图片摘要重复或与该来源的复评图不匹配")
            if type(old.get("seed")) is not int or any(old.get(k) != new[k] for k in paired.MANIFEST_FIELDS):
                raise ValueError(f"{location} 同图清单元数据不一致")
            if old.get("human") is not False or old.get("ai_severity") not in paired.review.GRADES:
                raise ValueError(f"{location} 历史 AI 观察标记或等级无效")
            # 早期 ai_review 导出不含 study_id。
            study = old.get("study_id")
            if study is not None and (not isinstance(study, str) or not study or study == source["study_id"]):
                raise ValueError(f"{location} 历史轮次无效或与复评相同")
            study_ids.add(study)
            if len(study_ids) != 1:
                raise ValueError(f"{location} 同一历史来源混入多个轮次")
            cells[_binary(old["ai_severity"]), _binary(new["ai_severity"])] += 1
        if pending:
            raise ValueError(f"{path} 缺少 {len(pending)} 张复评图的历史观察")
        by_source[name] = _agreement(cells)
        pooled.update(cells)
        provenance[name] = dict(path=str(path), observations_sha256=blind._digest(data),
                                selected=list(models), study_id=next(iter(study_ids)))
    return dict(by_source=by_source, overall=_agreement(pooled), sources=provenance)


def _scope(scores, ids, indices, arms=ARMS, models_by_run=LONG):
    models, contrasts = {}, {}
    for arm in arms:
        for ref in REFERENCES:
            # 两个训练种子指向同一参照。所有对照共用同一组提示词抽样下标。
            runs = {(ref, seed): ref for seed in SEEDS}
            runs.update({(arm, seed): models_by_run[arm, seed] for seed in SEEDS})
            part = paired._scope(scores, runs, (ref, arm), SEEDS, ids, indices)
            models.update(part["models"])
            contrasts.update(part["contrasts"])
    return dict(prompts=len(ids), n=sum(m["n"] for m in models.values()), models=models, contrasts=contrasts)


def build_report(root=ROOT, *, draws=10000, bootstrap_seed=83011, deployment=False):
    paired._check_settings(draws, bootstrap_seed)
    root = Path(root)
    arms, models, directory, history, primary = (
        (CAPACITY, CAP_MODELS, DEPLOY, CAP_HISTORY, "capp31_mix-full") if deployment
        else (ARMS, LONG, BRIDGE, HISTORY, PRIMARY)
    )
    requested = {*REFERENCES, *models.values()}
    scores, sources = paired._load([root / directory], requested)
    if set(sources[0]["models"]) != requested:
        raise ValueError(f"同轮复评须恰好包含两个固定参照和 {len(models)} 个长训模型")
    reliability = _history(root, sources[0], directory, history)
    protocol = dict(
        schema="stage7-bridge-stats-v1", human=False, primary=primary, references=list(REFERENCES),
        arms=list(arms), seeds=list(SEEDS), steps=STEPS, generation_seeds=list(paired.GENERATION_SEEDS),
        draws=draws, bootstrap_seed=bootstrap_seed, bootstrap=paired.CI, sensitivity=paired.SENSITIVITY,
        grades="0、1 级为非错误，2、3 级为错误，NA 为不可判。零分母记「无」（JSON 为 null）。",
        paired="仅用复评，按提示词和生成种子配对。参照错误而目标非错误记修复，反向记新增。"
               "每个训练种子内，错误率差为（新增 − 修复）/ 共同可判数。两种子共享同一参照，先算差值再等权平均。",
        rates="修复率和新增率的分母分别为共同可判图中参照错误数和参照非错误数。",
        diagnostic="历史观察只用于同图可靠性诊断。每图只计一次，不合并打分或投票，不能替代人工评审。",
        agreement="共同可判图按错误与非错误二分。一致率 Po 为两轮判定相同的比例。"
                  "设 p、q 为这些图在旧轮、复评的错误率，机会一致率 Pe = pq + (1−p)(1−q)。"
                  "Cohen κ = (Po−Pe)/(1−Pe)。没有共同可判图时一致率与 κ 均无定义，Pe 为 1 时 κ 无定义。",
    )
    report = dict(protocol=protocol, sources=sources, reliability=reliability)
    rng = np.random.default_rng(bootstrap_seed)
    # 沿用 stage7_paired_structure 的类别顺序和随机数流。
    for name in (*paired.GROUPS, "overall"):
        ids, parts = [], []
        for group in (paired.GROUPS.values() if name == "overall" else [paired.GROUPS[name]]):
            parts.append(rng.integers(len(ids), len(ids) + len(group), size=(draws, len(group))))
            ids.extend(group)
        report[name] = _scope(scores, ids, np.hstack(parts), arms, models)
    return report


def _percent(value):
    return "无" if value is None else f"{value:.2%}"


def _diagnostic_tables(report):
    reliability = report["reliability"]
    long_source = ("`review_extension` 取两种容量的四个长训模型" if "review_extension" in reliability["by_source"]
                   else "`review_long` 取六个长训模型")
    lines = [
        "## 同图跨轮 AI 观察可靠性", "",
        "按图片 SHA-256 一对一匹配，并核对模型、提示词编号和文本、生成种子、类别、难度、观察重点及图像路径。"
        f"旧轮 `ai_review` 仅取两个固定参照，{long_source}。总体用全部同图计数重算。",
        "可判率以该来源全部匹配图为分母，变化为复评减旧轮，单位为百分点。箭头从旧轮指向复评。", "",
        "| 来源 | 图数 | 旧轮可判数及比例 | 复评可判数及比例 | 可判率变化 | 可判→NA | NA→可判 | 均 NA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    binary = [
        "", report["protocol"]["agreement"], "",
        "| 来源 | 共同可判 | 均非错误 | 非错误→错误 | 错误→非错误 | 均错误 | 二元一致率 | 机会一致率 | Cohen κ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in (*reliability["by_source"].items(), ("总体", reliability["overall"])):
        lines.append(f"| {name} | {r['n']} | {r['old_judged']} ({_percent(r['old_judged_rate'])}) | "
                     f"{r['new_judged']} ({_percent(r['new_judged_rate'])}) | "
                     f"{paired._points(r['judged_rate_delta'])} | {r['judged_to_na']} | "
                     f"{r['na_to_judged']} | {r['both_na']} |")
        kappa = "无" if r["kappa"] is None else f"{r['kappa']:.4f}"
        binary.append(f"| {name} | {r['both_judged']} | {r['both_pass']} | {r['pass_to_fail']} | "
                      f"{r['fail_to_pass']} | {r['both_fail']} | {_percent(r['binary_agreement'])} | "
                      f"{_percent(r['chance_agreement'])} | {kappa} |")
    return lines + binary


def markdown(report):
    p = report["protocol"]
    primary = report["overall"]["contrasts"][p["primary"]]
    mean = primary["mean"]
    missing = [seed for seed, row in primary["by_seed"].items() if not row["paired_n"]]
    if missing:
        result = f"训练种子 {'、'.join(missing)} 没有共同可判图，无法计算双种子等权差值及其区间。"
    else:
        result = f"双种子等权错误率差为 {paired._points(mean['failure_rate_delta'])} 个百分点，"
        result += (f"95% 区间为 {paired._interval(mean['ci95'])}。" if mean["ci95"] is not None
                   else "没有同时有效的重抽，无法计算 95% 区间。")
    lines = [
        "# 阶段 7 同轮匿名 AI 结构复评", "",
        f"**主比较 `{primary['target']}` − `{primary['source']}`**　{result}", "",
        f"复用 {report['overall']['n']:,} 张原图，每个模型 120 条提示词，生成种子 812、813。"
        "`base` 为原始 4B，`full` 为历史 20,000 步权重，各只有 240 张。"
        f"{'两个容量组' if 'capp_mix' in p['arms'] else '三个混合组'}各有 683、684 两个训练种子的 2,400 步权重。每图本轮由 AI 观察一次。"
        f"{p['diagnostic']}", "",
        p["grades"] + "任一方 NA 即排除，双方 NA 只排除一次。参照和目标的配对错误率均限于共同可判图。",
        p["paired"] + "负值表示长训模型的错误率较低。参照图数和各对照的配对数不可跨行相加。",
        p["rates"], "",
        f"{p['bootstrap']}重抽 {p['draws']:,} 次，随机种子 {p['bootstrap_seed']}。"
        "等权区间仅保留两个训练种子都存在共同可判图的重抽。差值、区间和界限均以百分点表示。",
        p["sensitivity"] + "来源为固定参照，目标为长训模型。等权界限取两个种子对应端点的均值。",
    ]
    for scope, label in paired.LABELS.items():
        block = report[scope]
        lines.extend(["", f"## {label} · {block['prompts']} 条提示词，{block['n']:,} 张图", "",
                      "| 目标 − 参照 | 训练种子 | 错误率差 | 配对 95% 区间 | 有效重抽 | 极端缺失界限 |",
                      "|---|---:|---:|---:|---:|---:|"])
        details = ["", "| 参照 → 目标 | 种子 | 共同可判 / 总数 | 参照错误率 | 目标错误率 | 修复 | 新增 | 排除 | NA 参照 / 目标 / 双方 |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for key in sorted(block["contrasts"], key=lambda k: k != p["primary"]):
            contrast = block["contrasts"][key]
            ref, arm = contrast["source"], contrast["target"]
            for seed, r in (*contrast["by_seed"].items(), ("等权", contrast["mean"])):
                bounds = paired._interval((r["lower"], r["upper"]))
                lines.append(f"| `{arm}` − `{ref}` | {seed} | {paired._points(r['failure_rate_delta'])} | "
                             f"{paired._interval(r['ci95'])} | {r['valid_draws']:,} | {bounds} |")
                if seed != "等权":
                    details.append(f"| `{ref}` → `{arm}` | {seed} | {r['paired_n']} / {r['total']} | "
                                   f"{_percent(r['source_failure_rate'])} | {_percent(r['target_failure_rate'])} | "
                                   f"{r['repairs']} | {r['new_failures']} | {r['excluded']} | "
                                   f"{r['source_na']} / {r['target_na']} / {r['both_na']} |")
        lines.extend(details)
    lines.extend(["", *_diagnostic_tables(report), "", "## 数据来源", "",
                  "已核验复评逐图文件和清单摘要并复算复评汇总。各输入文件的摘要见 JSON。", "",
                  f"- 复评 `{report['sources'][0]['directory']}`，轮次 `{report['sources'][0]['study_id']}`"])
    for source in report["reliability"]["sources"].values():
        lines.append(f"- 历史观察 `{source['path']}`")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help="阶段 7 根目录，默认 outputs/stage7_20261228")
    parser.add_argument("--out", type=Path, required=True, help="独立的新输出目录")
    parser.add_argument("--deployment", action="store_true", help="同一历史参照与两种容量的长训权重")
    parser.add_argument("--draws", type=int, default=10000, help="重抽次数，默认 10000")
    parser.add_argument("--bootstrap-seed", type=int, default=83011, help="重抽随机种子，默认 83011")
    args = parser.parse_args(argv)
    out = args.out
    try:
        if out.exists() or out.is_symlink():
            raise ValueError(f"{out} 已存在，请指定新目录")
        inputs = (BRIDGE, DEPLOY, *(folder for folder, _ in (*HISTORY.values(), *CAP_HISTORY.values())))
        if any(out.resolve().is_relative_to((args.root / path).resolve())
               for folder in inputs for path in (folder, folder.parts[0])):
            raise ValueError("请将输出放在各轮观察目录之外")
        report = build_report(args.root, draws=args.draws, bootstrap_seed=args.bootstrap_seed,
                              deployment=args.deployment)
        files = {"bridge_stats.md": markdown(report),
                 "bridge_stats.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"}
        out.mkdir(parents=True, mode=0o700)
        for name, text in files.items():
            with (out / name).open("x", encoding="utf-8") as f:
                f.write(text)
            print(out / name)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
