"""CPU-only paired Stage 7 attention replication and original 800-step comparison."""

import argparse
import json
from pathlib import Path

if __package__:
    from . import stage7_factorial as factorial
else:
    import stage7_factorial as factorial


STEPS = 800
SEEDS = (685, 686)
ORIGINAL_SEEDS = (681, 682)
ARMS = ("v4_mix", "a4_mix")
PRIMARY = "a4_mix-v4_mix"
NOTE = "本次复核依据原消融结果事后选定，沿用原评测提示词。更换训练种子仍无法消除事后选择的影响。"
GENEVAL = {
    "geneval": (42, 43, 44, 45),
    "geneval_42_43": (42, 43),
    "geneval_44_45": (44, 45),
}


def load_geneval(root, arms):
    """Validate each four-image file once, before selecting either half by sample index."""
    expected = {(i, j) for i in range(553) for j in range(4)}
    inputs = {key: {} for key in GENEVAL}
    reference, missing = {}, []
    for arm in arms:
        for seed in SEEDS:
            path = root / "geneval_4" / f"{arm}_s{seed}_{STEPS}" / "results.jsonl"
            if not path.exists():
                missing.append(str(path.relative_to(root)))
                continue
            try:
                raw = factorial.read_run(path, ("geneval",), expected, reference)["geneval"]
                for key, generations in GENEVAL.items():
                    selected = {k: v for k, v in raw.items() if 42 + k[2] in generations}
                    groups = factorial.strata(selected, None, len(generations))
                    if len(groups) != 6:
                        raise ValueError("expected six GenEval categories")
                    inputs[key][arm, seed] = groups
            except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path}: {exc}") from exc

    runs = inputs["geneval"]
    counts = {c: len(v) for c, v in next(iter(runs.values()), {}).items()}
    coverage = {
        key: dict(source="geneval_4", prompts=553, samples=len(generations), categories=counts,
                  generation_seeds=list(generations), available=len(runs), expected=len(arms) * len(SEEDS),
                  missing=missing)
        for key, generations in GENEVAL.items()
    }
    return inputs, coverage


def build_report(root=factorial.OUT, *, include_n4=False, draws=10000, bootstrap_seed=7241):
    if draws < 1 or bootstrap_seed < 0:
        raise ValueError("invalid draws or bootstrap seed")
    root = Path(root)
    arms = ARMS
    pairs = [PRIMARY]
    if include_n4:
        arms += ("n4_mix",)
        pairs.extend(("n4_mix-a4_mix", "n4_mix-v4_mix"))
    contrasts = {pair: pair.split("-") for pair in pairs}
    gen, coverage = load_geneval(root, arms)
    aux, aux_counts = factorial.load_dataset(root, STEPS, SEEDS, arms=arms)
    coverage.update(hps=aux_counts, clip=aux_counts)
    metrics = {
        key: factorial.summarize(runs, SEEDS, draws, bootstrap_seed, arms=arms, contrasts=contrasts,
                                 primary=PRIMARY if key == "geneval" else None)
        for key, runs in {**gen, **aux}.items()
    }
    # Keep the original two-image development comparison separate from the replication.
    historical = factorial.build_report(
        root, steps=STEPS, seeds=ORIGINAL_SEEDS, samples=2, draws=draws, bootstrap_seed=bootstrap_seed,
        arms=ARMS, contrasts={PRIMARY: contrasts[PRIMARY]}, primary=None,
    )
    missing = coverage["geneval"]["missing"] + aux_counts["missing"] + historical["missing"]
    return dict(steps=STEPS, seeds=list(SEEDS), samples=4, draws=draws, bootstrap_seed=bootstrap_seed,
                ci=factorial.CI, note=NOTE, primary=PRIMARY, primary_metric="geneval", coverage=coverage,
                metrics=metrics, historical=historical, missing=missing)


def _cell(result, signed):
    if result is None:
        return "缺"
    point = format(result["macro"], "+.5f" if signed else ".5f")
    lo, hi = result["ci95"]
    return f"{point} [{lo:.5f}, {hi:.5f}]"


def markdown(report):
    lines = [
        f"# Stage 7 空间注意力复核 · {report['steps']} 步", "",
        f"主比较为 `{report['primary']}` 的 GenEval 六类宏平均差，每题 4 张。差值为左减右。",
        "前两张（42、43）和后两张（44、45）均从完整的 `geneval_4` 取出。分组结果及其他对照仅作补充。",
        "原消融使用 `geneval_2`，与复核分开统计。两轮均在 200 条留出提示词上报告 HPSv2.1 和 CLIP。",
        report["note"],
        f"{report['ci']}重抽 {report['draws']} 次，随机种子 {report['bootstrap_seed']}。",
        "缺表示输入未齐。双种子均值仅在两个训练种子均有完整数据时计算。",
    ]
    for title, block in (("新训练种子复核", report), ("原 800 步消融对照", report["historical"])):
        first, second = map(str, block["seeds"])
        gen, aux = block["coverage"]["geneval"], block["coverage"]["hps"]
        lines.extend(["", f"## {title}", "",
                      f"GenEval 完整 {gen['available']}/{gen['expected']} 组次，每组次 553 题 × {gen['samples']} 张。"
                      f"留出集完整 {aux['available']}/{aux['expected']} 组次。", "",
                      f"| 指标 | 组或对照 | {first} [95% CI] | {second} [95% CI] | 双种子均值 [95% CI] |",
                      "|---|---|---:|---:|---:|"])
        for section in ("contrasts", "arms"):
            for name in block["metrics"]["geneval"][section]:
                for key, data in block["metrics"].items():
                    row = data[section][name]
                    if key in GENEVAL:
                        seeds = "、".join(map(str, block["coverage"][key]["generation_seeds"]))
                        label = f"GenEval {seeds}"
                    else:
                        label = factorial.METRICS[key]
                    if row.get("role") == "primary":
                        label = f"**{label}**"
                    results = [row["by_seed"].get(s) for s in (first, second)] + [row["mean"]]
                    cells = " | ".join(_cell(r, section == "contrasts") for r in results)
                    lines.append(f"| {label} | `{name}` | {cells} |")
    if report["missing"]:
        lines.extend(["", f"## 缺失文件（{len(report['missing'])}）", ""])
        lines.extend(f"- `{path}`" for path in report["missing"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=factorial.OUT, help="Stage 7 evaluation root")
    parser.add_argument("--out", type=Path, help="output directory (default ROOT/attention_stats)")
    parser.add_argument("--include-n4", action="store_true", help="add n4_mix comparisons for seeds 685 and 686")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=7241)
    args = parser.parse_args(argv)
    out = args.out or args.root / "attention_stats"
    if any(out.resolve().is_relative_to((args.root / name).resolve())
           for name in ("geneval_2", "geneval_4", "holdout")):
        parser.error("choose an output directory outside the evaluation inputs")
    try:
        report = build_report(args.root, include_n4=args.include_n4, draws=args.draws,
                              bootstrap_seed=args.bootstrap_seed)
        files = {out / "attention_800.md": markdown(report),
                 out / "attention_800.json": json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"}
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
