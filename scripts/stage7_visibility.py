r"""仅用 CPU 诊断同一轮 Stage 7 AI 结构观察的缺失敏感性。

.venv/bin/python -B scripts/stage7_visibility.py --report review_capacity/report \
    --arms capp_mix capf_mix capd_mix capp31_mix --seeds 681 682 --steps 800 \
    --out review_capacity/visibility

输入仅需 stage7_candidate_review 导出的 summary.json 和 observations.jsonl。
按组名顺序两两配对，后者减前者。默认使用 stage7_paired_structure 的长训配置。
"""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import stage7_paired_structure as paired
else:
    import stage7_paired_structure as paired


ARMS, SEEDS, STEPS = paired.PLANS["long"]
STATES = ("0/1", "2/3", "NA")
GRADE_INDEX = {"0": 0, "1": 0, "2": 1, "3": 1, "NA": 2}


def _rates(states):
    counts = np.bincount(states.ravel(), minlength=len(STATES))
    return dict(n=states.size, counts=dict(zip(STATES, counts.tolist())),
                rates=dict(zip(STATES, (counts / states.size).tolist())))


def _transitions(source, target, indices):
    # 行为来源，列为目标。第 0 张表为观测值，之后每次重抽一张表。
    cells = 3 * source + target
    counts, sample = paired.review._draws(indices, *(cells == k for k in range(9)))
    return np.vstack((counts, sample)).reshape(-1, 3, 3)


def _diagnosis(joint, missing):
    """仅比较全图 2/3 级净计数的两项，不推断 NA 图本身的等级。"""
    if not missing:
        return "仅共同可判项有净变化" if joint else "两项均无净变化"
    if not joint:
        return "仅涉及 NA 项有净变化"
    if abs(joint) == abs(missing):
        return "两项完全抵消" if joint != missing else "两项同向且等大"
    direction = "两项同向" if joint * missing > 0 else "两项反向"
    return direction + ("，共同可判项较大" if abs(joint) > abs(missing) else "，涉及 NA 项较大")


def _contrast(tables):
    # 训练种子 × (观测及重抽) × 来源状态 × 目标状态。
    # _load 核验了完整网格，每个种子的全图分母相同，合计计数除以总数即等权率差。
    combined = tables.sum(axis=0)
    observed = combined[0]
    n = int(observed.sum())
    delta = (combined.sum(axis=1) - combined.sum(axis=2)) / n
    ci = np.quantile(delta[1:], [.025, .975], axis=0).T

    # 原指标的分母随种子和重抽变化。任何种子分母为零时，该次等权差无定义。
    both = tables[..., :2, :2].sum(axis=(-2, -1))
    net = tables[..., 0, 1] - tables[..., 1, 0]
    ratios = np.divide(net, both, out=np.full(both.shape, np.nan), where=both > 0).mean(axis=0)
    valid = ratios[1:][np.isfinite(ratios[1:])]
    paired_n = int(both[:, 0].sum())
    common = dict(paired_n=paired_n, coverage=paired_n / n,
                  failure_rate_delta=float(ratios[0]) if np.isfinite(ratios[0]) else None,
                  ci95=np.quantile(valid, [.025, .975]).tolist() if valid.size else None,
                  valid_draws=valid.size)
    joint = int(net[:, 0].sum())
    missing = int(observed[2, 1] - observed[1, 2])
    return dict(n=n, transitions=observed.tolist(), delta=dict(zip(STATES, delta[0].tolist())),
                ci95=dict(zip(STATES, ci.tolist())), common=common,
                severe_components=dict(joint=joint / n, involving_na=missing / n),
                diagnostic=_diagnosis(joint, missing))


def _scope(scores, runs, arms, seeds, ids, indices):
    states, groups, contrasts = {}, {}, {}
    for arm in arms:
        by_seed = {}
        for seed in seeds:
            model = runs[arm, seed]
            by_seed[str(seed)] = np.array([[GRADE_INDEX[scores[model, pid, gen]]
                                            for gen in paired.GENERATION_SEEDS] for pid in ids])
        states[arm] = np.stack(list(by_seed.values()))
        groups[arm] = dict(**_rates(states[arm]), by_seed={s: _rates(v) for s, v in by_seed.items()})
    for source, target in combinations(arms, 2):
        tables = np.stack([_transitions(a, b, indices) for a, b in zip(states[source], states[target])])
        by_seed = {str(s): _contrast(t[None]) for s, t in zip(seeds, tables)}
        contrasts[f"{target}-{source}"] = dict(source=source, target=target, by_seed=by_seed,
                                              mean=_contrast(tables) if len(seeds) > 1 else None)
    return dict(prompts=len(ids), arms=groups, contrasts=contrasts)


def build_report(report, *, arms=ARMS, seeds=SEEDS, steps=STEPS, draws=10000, bootstrap_seed=83011):
    paired._check_settings(draws, bootstrap_seed)
    if len(arms) < 2 or len(set(arms)) != len(arms) or any(not a.replace("_", "").isalnum() for a in arms):
        raise ValueError("请指定至少两个不同的合法组名")
    if len(seeds) not in (1, 2) or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("请指定一个或两个不同的非负训练种子")
    if type(steps) is not int or steps < 1:
        raise ValueError("步数须为正整数")
    runs = {(a, s): f"{a}_s{s}_{steps}" for a in arms for s in seeds}
    scores, sources = paired._load([Path(report)], set(runs.values()))
    protocol = dict(
        schema="stage7-visibility-v1", human=False, exploratory=True, arms=list(arms), seeds=list(seeds),
        steps=steps, single_seed_demo=len(seeds) == 1, generation_seeds=list(paired.GENERATION_SEEDS),
        draws=draws, bootstrap_seed=bootstrap_seed, bootstrap=paired.CI, states=list(STATES),
        rates="0/1 级为可确认正常或轻微异常，2/3 级为可确认明显结构错误，NA 为无法判断。"
              "三种状态互斥，均以全部原图为分母。NA 单独列示，不赋值为正常或错误。"
              "可确认明显率不能解释为全部原图的真实错误率。",
        pairing="同一训练种子、提示词和生成种子内配对。按组名顺序两两比较，目标减来源。"
                "各训练种子先算率和率差，再等权平均。计数跨训练种子合计，转移表行是来源、列是目标。",
        common="原评测只纳入双方均可判的配对，覆盖率为这些配对占全部配对的比例。"
               "原差值为各训练种子在共同可判对内的 2/3 级率差的等权均值。任一种子没有共同可判对时，"
               "原差值记「无」（JSON 为 null）。原差值的区间只采用所有种子都有共同可判对的重抽。"
               "全图三种状态的区间使用全部重抽。",
        decomposition="全图 2/3 级率差 = 共同可判项（0/1→2/3 减 2/3→0/1）+ 涉及 NA 项（NA→2/3 减 2/3→NA），"
                      "两项均除以全部配对数。比较两项的方向和绝对值可看出缺失转移对点估计的影响。"
                      "若可确认明显率下降，需同时查看可确认正常或轻微率是否上升、NA 率是否增加。"
                      "即使 NA 率差为零，也可能存在双向转移，无法据此排除选择偏差或证明因果。",
    )
    result = dict(protocol=protocol, sources=sources)
    rng = np.random.default_rng(bootstrap_seed)
    # 与 stage7_paired_structure 使用相同的分层顺序和随机数流，总体保持各类别提示词数不变。
    for name in (*paired.GROUPS, "overall"):
        ids, parts = [], []
        for group in (paired.GROUPS.values() if name == "overall" else [paired.GROUPS[name]]):
            parts.append(rng.integers(len(ids), len(ids) + len(group), size=(draws, len(group))))
            ids.extend(group)
        result[name] = _scope(scores, runs, arms, seeds, ids, np.hstack(parts))
    return result


def _estimate(delta, ci):
    return f"{paired._points(delta)} {paired._interval(ci)}" if delta is not None else "无"


def _tables(block):
    lines = ["| 组 | 全部原图 | 可确认正常或轻微（0/1） | 可确认明显（2/3） | NA |",
             "|---|---:|---:|---:|---:|"]
    for arm, r in block["arms"].items():
        cells = [f"{r['counts'][s]}（{r['rates'][s]:.2%}）" for s in STATES]
        lines.append(f"| `{arm}` | {r['n']} | " + " | ".join(cells) + " |")
    lines.extend(["", "### 全图配对率差与 95% 区间", "",
                  "| 目标 − 来源 | 0/1 级 | 2/3 级 | NA |", "|---|---:|---:|---:|"])
    common = ["", "### 原结果的覆盖率与全图 2/3 级率差分解", "",
              "| 目标 − 来源 | 共同可判 / 全部（覆盖率） | 原差值与 95% 区间 | 共同可判项 | 涉及 NA 项 | 点估计比较 |",
              "|---|---:|---:|---:|---:|---|"]
    transitions = ["", "### 3×3 转移计数", "",
                   "| 来源 → 目标 | 来源状态 | 目标 0/1 | 目标 2/3 | 目标 NA |",
                   "|---|---|---:|---:|---:|"]
    for pair in block["contrasts"].values():
        a, b = pair["source"], pair["target"]
        row = pair["mean"] or next(iter(pair["by_seed"].values()))
        estimates = [_estimate(row["delta"][s], row["ci95"][s]) for s in STATES]
        lines.append(f"| `{b}` − `{a}` | " + " | ".join(estimates) + " |")
        c, parts = row["common"], row["severe_components"]
        common.append(f"| `{b}` − `{a}` | {c['paired_n']} / {row['n']}（{c['coverage']:.2%}） | "
                      f"{_estimate(c['failure_rate_delta'], c['ci95'])} | {paired._points(parts['joint'])} | "
                      f"{paired._points(parts['involving_na'])} | {row['diagnostic']} |")
        for state, counts in zip(STATES, row["transitions"]):
            name = f"`{a}` → `{b}`" if state == STATES[0] else ""
            transitions.append(f"| {name} | {state} | " + " | ".join(map(str, counts)) + " |")
    return lines + common + transitions


def markdown(report):
    p, source = report["protocol"], report["sources"][0]
    seeds = "、".join(map(str, p["seeds"]))
    gen = "、".join(map(str, p["generation_seeds"]))
    lines = [
        f"# Stage 7 结构评测缺失敏感性诊断 · {p['steps']} 步", "",
        f"同轮 AI 观察，每张原图一次，未经真人评审。结果仅供探索性分析。训练种子 {seeds}，生成种子 {gen}。", "",
        p["rates"], "", p["pairing"] + "差值及区间单位均为百分点，JSON 保存比例和分种子结果。", "",
        f"{p['bootstrap']}重抽 {p['draws']:,} 次，随机种子 {p['bootstrap_seed']}。区间未作多重比较校正。",
        "", p["common"], "", p["decomposition"],
    ]
    if p["single_seed_demo"]:
        lines.extend(["", "**单训练种子演示**，仅报告该种子的结果。"])
    if set(p["arms"]) <= set(paired.PLANS["capacity"][0]):
        lines.extend(["", "容量组的训练种子仅覆盖后续蒸馏，剪枝恢复使用种子 681。"])
    for scope, label in paired.LABELS.items():
        block = report[scope]
        lines.extend(["", f"## {label} · {block['prompts']} 条提示词", "", *_tables(block)])
    lines.extend(["", "## 来源核验", "",
                  f"源报告 `{source['directory']}`，轮次 `{source['study_id']}`。"
                  "已核对逐图文件和清单摘要，并复算源报告统计。摘要见 JSON。"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True, action="append", help="单个候选模型 AI 观察报告目录")
    parser.add_argument("--arms", nargs="+", default=ARMS, help="按顺序两两对照的组名")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="训练种子，单种子仅供演示")
    parser.add_argument("--steps", type=int, default=STEPS, help="训练步数")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=83011)
    parser.add_argument("--out", type=Path, required=True, help="新的独立输出目录")
    args = parser.parse_args(argv)
    if len(args.report) != 1:
        parser.error("仅可指定一个源报告目录")
    folder, out = args.report[0], args.out
    try:
        if out.exists() or out.is_symlink():
            raise ValueError(f"{out} 已存在，请指定新目录")
        if out.resolve().is_relative_to(folder.resolve()):
            raise ValueError("请将输出放在源报告目录之外")
        report = build_report(folder, arms=args.arms, seeds=args.seeds, steps=args.steps,
                              draws=args.draws, bootstrap_seed=args.bootstrap_seed)
        files = {"visibility.md": markdown(report),
                 "visibility.json": json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"}
        out.mkdir(parents=True, mode=0o700)
        for name, text in files.items():
            with (out / name).open("x", encoding="utf-8") as f:
                f.write(text)
            print(out / name)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
