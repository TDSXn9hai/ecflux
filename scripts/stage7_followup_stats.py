"""CPU-only paired GenEval and holdout reports for Stage 7 follow-ups.

.venv/bin/python scripts/stage7_followup_stats.py --plan all --out /tmp/stage7-tables
.venv/bin/python scripts/stage7_followup_stats.py --plan extension --out /tmp/stage7-tables
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

if __package__:
    from . import stage7_factorial as factorial
else:
    import stage7_factorial as factorial


@dataclass(frozen=True)
class Plan:
    title: str
    steps: int
    seeds: tuple[int, int]
    samples: int
    arms: tuple[str, ...]
    pairs: tuple[str, ...]
    note: str
    primary: str | None = None


MIX = ("v4_mix", "n4_mix", "rf_mix")
MIX_PAIRS = ("n4_mix-v4_mix", "n4_mix-rf_mix", "v4_mix-rf_mix")
PRUNING = {"capp_mix": "P", "capd_mix": "D", "capf_mix": "F", "capp31_mix": "P31"}
# Keep the original batch stable. The post-hoc extension is opt-in.
ALL_PLANS = ("long", "ablation", "capacity")
PLANS = {
    "long": Plan(
        "长程复核", 2400, (683, 684), 4, MIX, MIX_PAIRS,
        "复核同源 4B 教师下两项辅助损失的影响，另列真值 RF 对照。"
        "评测提示词和部分生成种子沿用开发集。结构错误率由结构专项另报。",
        primary="n4_mix-v4_mix",
    ),
    "ablation": Plan(
        "同源教师消融（仅探索）", 800, (681, 682), 2,
        MIX + ("h4_mix", "a4_mix", "rv4_mix", "rn4_mix"),
        MIX_PAIRS + (
            "h4_mix-v4_mix", "a4_mix-v4_mix", "n4_mix-h4_mix", "n4_mix-a4_mix",
            "rn4_mix-rv4_mix", "rv4_mix-v4_mix", "rn4_mix-n4_mix",
            "rv4_mix-rf_mix", "rn4_mix-rf_mix",
        ),
        "`h4_mix`、`a4_mix` 在速度场上分别增加隐藏关系、空间注意力。"
        "`rv4_mix` 等权混合真值 RF 和教师速度场，`rn4_mix` 再增加两项辅助损失。",
    ),
    "capacity": Plan(
        "剪枝策略与容量（仅探索）", 800, (681, 682), 4, tuple(PRUNING),
        ("capd_mix-capp_mix", "capf_mix-capp_mix", "capd_mix-capf_mix", "capp31_mix-capp_mix"),
        "剪枝恢复只用种子 681，双种子仅覆盖后续蒸馏。P、D、F 分别为固定渐进、动态 APRA、固定一次性。"
        "P31 与 P 比较多保留两个 Single Block 的整体策略。回执缺失或未达 0.5% 容差时不能视为等参数比较。",
    ),
    "extension": Plan(
        "长程扩展（仅探索）", 2400, (683, 684), 4,
        MIX + ("rv4_mix", "rn4_mix", "capp_mix", "capp31_mix"),
        ("rn4_mix-rv4_mix", "rn4_mix-n4_mix", "rv4_mix-v4_mix",
         "rn4_mix-rf_mix", "rv4_mix-rf_mix", "capp31_mix-capp_mix"),
        "六项对照均为事后探索，复用长程复核的三组结果、评测题目和随机种子。"
        "`rv4_mix` 等权混合真值 RF 和教师速度场，`rn4_mix` 再增加隐藏关系和空间注意力。"
        "P31 相对 P 多保留两个 Single Block。剪枝恢复只用种子 681，双种子仅覆盖后续蒸馏。",
    ),
}


def pruning_receipts(root, *, arms=PRUNING):
    """Keep the single recovery run separate from the two distillation seeds."""
    receipts = {}
    for arm in arms:
        source = PRUNING[arm]
        path = root / "pruning/full/s681_m4" / source / "complete.json"
        if not path.exists():
            receipts[arm] = None
            continue
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
            params, target, rejected = r["params_final"], r["target_params"], r["rejected_rounds"]
            if (r["arm"] != source or r["seed"] != 681 or r["smoke"] is not False
                    or not all(type(n) is int for n in (params, target, rejected))
                    or min(params, target) <= 0 or r["tolerance"] != 0.005
                    or r["target_met"] is not (abs(params - target) <= target * r["tolerance"])
                    or r["attempted_steps"] != 12000 or not 0 <= rejected <= 5
                    or r["trained_steps"] != 12000 - 2000 * rejected):
                raise ValueError("inconsistent pruning receipt")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        receipts[arm] = r
    return receipts


def build_report(plan, root=factorial.OUT, *, draws=10000, bootstrap_seed=7241):
    spec = PLANS[plan]
    report = factorial.build_report(
        root, steps=spec.steps, seeds=spec.seeds, samples=spec.samples, draws=draws,
        bootstrap_seed=bootstrap_seed, arms=spec.arms, primary=spec.primary,
        contrasts={name: name.split("-") for name in spec.pairs},
    )
    report.update(plan=plan, note=spec.note)
    pruned = [arm for arm in spec.arms if arm in PRUNING]
    if pruned:
        report["pruning"] = pruning_receipts(Path(root), arms=pruned)
    return report


def markdown(report):
    spec = PLANS[report["plan"]]
    notes = [report["note"]]
    if "pruning" in report:
        notes.extend(["", "## 剪枝恢复", "",
                      "| 蒸馏组 | 参数量 | 目标参数量 | 达到容差 | 回滚轮数 | 保留步数 / 尝试步数 |",
                      "|---|---:|---:|---|---:|---:|"])
        for arm, r in report["pruning"].items():
            if r is None:
                notes.append(f"| `{arm}` | 缺 | 缺 | 缺 | 缺 | 缺 |")
            else:
                met = "是" if r["target_met"] else "否"
                notes.append(f"| `{arm}` | {r['params_final']:,} | {r['target_params']:,} | {met} "
                             f"| {r['rejected_rounds']} | {r['trained_steps']} / {r['attempted_steps']} |")
    return factorial.markdown(report, title=f"Stage 7 {spec.title}", notes=notes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", choices=(*PLANS, "all"), default="all",
                        help="all runs long, ablation and capacity only. Select extension separately.")
    parser.add_argument("--root", type=Path, default=factorial.OUT, help="Stage 7 evaluation root")
    parser.add_argument("--out", type=Path, help="output directory (defaults to --root, no overwrite)")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=7241)
    args = parser.parse_args(argv)
    out = args.out or args.root
    plans = ALL_PLANS if args.plan == "all" else [args.plan]
    files = {}
    try:
        for plan in plans:
            stem = out / f"followup_{plan}_{PLANS[plan].steps}"
            report = build_report(plan, args.root, draws=args.draws, bootstrap_seed=args.bootstrap_seed)
            files[stem.with_suffix(".md")] = markdown(report)
            files[stem.with_suffix(".json")] = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        for path in files:
            if path.exists() or path.is_symlink():
                parser.error(f"{path} exists, choose a different --out directory")
        out.mkdir(parents=True, exist_ok=True)
        for path, text in files.items():
            with path.open("x", encoding="utf-8") as f:
                f.write(text)
            print(path)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
