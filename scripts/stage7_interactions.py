"""CPU-only post-hoc paired interactions for the Stage 7 800-step evaluations.

.venv/bin/python -B scripts/stage7_interactions.py
"""

import argparse
import json
from pathlib import Path

if __package__:
    from . import stage7_factorial as factorial
else:
    import stage7_factorial as factorial


STEPS, SEEDS, SAMPLES = 800, (681, 682), 2
NOTES = (
    "首轮主对照为 9B 真实数据的 `new-vel`。本次交互和跨教师检验均为事后探索，"
    "主要考察 GenEval 六类宏平均的双种子等权差，留出 HPSv2.1 和 CLIP 为补充。",
    "所有组均保留速度场。混合组用 9B 合成图替换 20% 训练位置。"
    "9B 真实与 4B 混合同时改变教师和数据，两者的交互项不能直接归因于教师。",
    "差别依据逐题配对的差分之差及其区间判断。一个区间跨零、另一个不跨零不能证明两者有差别。"
    "区间含零也不能证明等效或严格相加。",
    "复用开发评测题目和留出题目，未做多重比较校正。区间仅反映固定训练种子下的提示词抽样不确定性。"
    "不做因果推断，也不能据此断言训练机制上的协同或冲突。",
)


def _design():
    # factorial.summarize resolves these dependencies in insertion order, per prompt.
    contrasts = {}

    def difference(left, right):
        name = f"({left})-({right})" if left in contrasts else f"{left}-{right}"
        contrasts[name] = (left, right)
        return name

    def losses(v, h, a, joint):
        h0, h1 = difference(h, v), difference(joint, a)
        return dict(hidden_without_attention=h0, hidden_with_attention=h1,
                    attention_without_hidden=difference(a, v), attention_with_hidden=difference(joint, h),
                    interaction=difference(h1, h0))

    def teachers(v9, joint9, v4, joint4):
        delta9, delta4 = difference(joint9, v9), difference(joint4, v4)
        return dict(joint_9b=delta9, joint_4b=delta4, interaction=difference(delta4, delta9))

    loss = {"9B 真实": losses("vel", "vh", "va", "new"),
            "4B 混合": losses("v4_mix", "h4_mix", "a4_mix", "n4_mix")}
    teacher = {"真实": teachers("vel", "new", "v4", "n4"),
               "混合": teachers("vel_mix", "new_mix", "v4_mix", "n4_mix")}
    return loss, teacher, contrasts


LOSS, TEACHER, CONTRASTS = _design()
ARMS = tuple(dict.fromkeys(arm for pair in CONTRASTS.values() for arm in pair if arm not in CONTRASTS))
LABELS = {
    "hidden_without_attention": "无注意力时加隐藏关系",
    "hidden_with_attention": "有注意力时加隐藏关系",
    "attention_without_hidden": "无隐藏关系时加空间注意力",
    "attention_with_hidden": "有隐藏关系时加空间注意力",
    "joint_9b": "9B 联合减速度场",
    "joint_4b": "4B 联合减速度场",
}


def build_report(root=factorial.OUT, *, draws=10000, bootstrap_seed=7241):
    report = factorial.build_report(
        root, steps=STEPS, seeds=SEEDS, samples=SAMPLES, draws=draws, bootstrap_seed=bootstrap_seed,
        arms=ARMS, contrasts=CONTRASTS, primary=None,
    )
    report.update(original_primary=factorial.PRIMARY, focus_metric="geneval", notes=list(NOTES),
                  loss=LOSS, teacher=TEACHER)
    report["summary"] = list(_geneval_summary(report))
    return report


def _cell(result, metric):
    if result is None:
        return "缺"
    # The mixed 4B HPS upper bound is very close to zero.
    digits = 8 if metric == "hps" else 5
    lo, hi = result["ci95"]
    return f"{result['macro']:+.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _cells(row, metric, first, second):
    results = row["by_seed"].get(first), row["by_seed"].get(second), row["mean"]
    return " | ".join(_cell(r, metric) for r in results)


def _reading(mean, kind):
    if mean is None:
        return "配对不全"
    lo, hi = mean["ci95"]
    if lo <= 0 <= hi:
        return "不足以断言协同或冲突" if kind == "loss" else "教师间差异未定"
    if kind == "loss":
        return "超加性迹象" if lo > 0 else "次加性迹象"
    return "4B 下的差值更高" if lo > 0 else "9B 下的差值更高"


def _geneval_summary(report):
    rows = report["metrics"]["geneval"]["contrasts"]
    for kind in ("loss", "teacher"):
        for context, effects in report[kind].items():
            means = {key: rows[name]["mean"] for key, name in effects.items()}
            delta = means["interaction"]
            if delta is None:
                continue
            values = {k: f"{v['macro']:+.5f}" for k, v in means.items()}
            if kind == "loss":
                detail = (f"单加隐藏关系和单加空间注意力时，分数分别变化 {values['hidden_without_attention']}、"
                          f"{values['attention_without_hidden']}。已有另一项时，对应增量分别为 "
                          f"{values['hidden_with_attention']}、{values['attention_with_hidden']}。交互项")
            else:
                detail = (f"联合相对速度场的变化在 4B 下为 {values['joint_4b']}，"
                          f"在 9B 下为 {values['joint_9b']}。跨教师差分（4B − 9B）")
            yield f"**{context}**　{detail}为 {_cell(delta, 'geneval')}，{_reading(delta, kind)}。"


def markdown(report):
    first, second = map(str, report["seeds"])
    gen, aux = report["coverage"]["geneval"], report["coverage"]["hps"]
    lines = [
        f"# Stage 7 辅助损失交互与跨教师差分 · {report['steps']} 步", "",
        report["notes"][0], "",
    ]
    if report["summary"]:
        lines.extend(["## GenEval 事后主推断 · 双种子等权均值 [95% CI]", ""])
        lines.extend(f"- {sentence}" for sentence in report["summary"])
        lines.append("")
    lines.extend([
        "## 配对方法与解释范围", "",
        f"训练种子固定为 {first}、{second}。GenEval 每组次 {gen['prompts']} 题 × {gen['samples']} 张"
        f"（生成种子 42、43），完整 {gen['available']}/{gen['expected']} 组次。"
        f"留出 {aux['prompts']} 题各 1 张（生成种子 42），两个指标共用 {aux['available']}/{aux['expected']} 组次。", "",
        "沿用 `stage7_factorial`，从 `geneval_2` 和 `holdout` 逐图读入。先在题内平均，再逐题计算差值和差分之差。"
        "等权列先平均同题的两个训练种子，再重抽并等权平均各类。各指标均为原始分数，越高越好。"
        f"{report['ci']}重抽 {report['draws']} 次，随机种子 {report['bootstrap_seed']}。", "",
        *(f"- {note}" for note in report["notes"][1:]), "",
    ])
    columns = f"{first} [95% CI] | {second} [95% CI] | 双种子等权均值 [95% CI]"
    for kind, title, description in (
        ("loss", "隐藏关系 × 空间注意力",
         "交互项 =（联合 − 仅加注意力）−（仅加隐藏关系 − 仅速度场），也等于两种隐藏关系条件下加注意力的效应之差。"
         "正值表示联合变化高于两项单加变化之和，负值表示低于该和。"
         "超加性和次加性仅描述分数尺度上的偏离，区间端点接近零时尤其要谨慎。"),
        ("teacher", "相同训练数据下的教师差异",
         "跨教师差分 =（联合 − 速度场）4B −（联合 − 速度场）9B。正值表示 4B 下增幅更大或降幅更小，"
         "不代表 4B 联合组本身优于其速度场基线。"),
    ):
        contexts = report[kind]
        lines.extend([f"## {title}", "", description, "",
                      f"| 条件 | 指标 | {columns} | 等权区间解读 |", "|---|---|---:|---:|---:|---|"])
        for metric, label in factorial.METRICS.items():
            for context, effects in contexts.items():
                row = report["metrics"][metric]["contrasts"][effects["interaction"]]
                lines.append(f"| {context} | {label} | {_cells(row, metric, first, second)} "
                             f"| {_reading(row['mean'], kind)} |")
        for context, effects in contexts.items():
            lines.extend(["", f"### {context} · `{effects['interaction']}`", "",
                          f"| 指标 | 条件效应 | 对照 | {columns} |", "|---|---|---|---:|---:|---:|"])
            for metric, label in factorial.METRICS.items():
                for key, name in effects.items():
                    if key == "interaction":
                        continue
                    row = report["metrics"][metric]["contrasts"][name]
                    lines.append(f"| {label} | {LABELS[key]} | `{name}` | {_cells(row, metric, first, second)} |")
        lines.append("")
    if report["missing"]:
        lines.extend(["## 缺失文件", "", "缺表示配对不全，单个训练种子不能代替双种子均值。", ""])
        lines.extend(f"- `{path}`" for path in report["missing"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=factorial.OUT)
    parser.add_argument("--out", type=Path, help="output directory (default ROOT/interactions)")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=7241)
    args = parser.parse_args(argv)
    out = args.out or args.root / "interactions"
    inputs = ("geneval_2", "geneval_4", "holdout")
    if any(out.resolve().is_relative_to((args.root / name).resolve()) for name in inputs):
        parser.error("choose an output directory outside the evaluation inputs")
    try:
        md, js = out / "interactions.md", out / "interactions.json"
        for path in (md, js):
            if path.exists() or path.is_symlink():
                parser.error(f"{path} exists, choose a different --out directory")
        report = build_report(args.root, draws=args.draws, bootstrap_seed=args.bootstrap_seed)
        payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        out.mkdir(parents=True, exist_ok=True)
        for path, text in ((md, markdown(report)), (js, payload)):
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
            print(path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
