"""CPU-only report for the four undistilled Stage 7 pruning runs.

    .venv/bin/python -B scripts/stage7_prune_stats.py --out /tmp/stage7-prune
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

if __package__:
    from . import stage7_factorial as factorial, stage7_followup_stats as followup, stage7_stats as stats
else:
    import stage7_factorial as factorial
    import stage7_followup_stats as followup
    import stage7_stats as stats


PRUNING = Path("pruning/full/s681_m4")
ARMS = {"P": "固定渐进", "D": "动态 APRA", "F": "固定一次性", "P31": "保守容量"}
MODELS = tuple(f"prune_{arm}" for arm in ARMS)
PAIRS = (("D", "P"), ("F", "P"), ("D", "F"), ("P31", "P"))
STEP = 2000
GATES = ("traj_ref", "hps_ref")
CI = ("按提示词配对，在题内绑定生成种子，先取题内均值，再等权平均各类。"
      "在每类内按提示词有放回重抽，报告 95% 百分位区间。差值按左减右计算。"
      "仅有一个剪枝恢复种子 681，区间不反映训练方差。探索性比较未校正多重性。")
LIMITS = ("未达目标 ±0.5% 或缺少回执时不能视为等参数比较。回滚会减少保留的训练预算。"
          "P31 与 P 比较保留更多 Single Block 的整体策略。留出集曾用于旧实验，结果限于本轮条件。")


def read_json(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("expected a JSON object")
        return obj
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def number(row, key):
    value = row[key]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid {key}")
    return value


def load_drift(root, missing):
    folder = PRUNING / "drift"
    path = folder / "complete.json"
    if not (root / path).exists():
        missing.append(str(path))
        return {}
    info = read_json(root / path)
    if (info.get("arm") != "drift" or info.get("seed") != 681 or info.get("smoke") is not False
            or info.get("trained_steps") != 6 * STEP):
        raise ValueError(f"{path}: inconsistent drift receipt")
    checkpoints = {}
    for k in range(1, 7):
        path = folder / f"ckpt_{k}/metrics.json"
        if not (root / path).exists():
            missing.append(str(path))
            continue
        row = read_json(root / path)
        try:
            if row["chunk"] != k or row["steps"] != k * STEP:
                raise ValueError("misaligned drift checkpoint")
            checkpoints[str(k)] = dict(chunk=k, steps=k * STEP, hps_abs=number(row, "hps_abs"),
                                       traj_vs_orig=number(row, "traj_vs_orig"))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return checkpoints


def diagnostics(aux, score, steps, initial, drift, dynamic):
    """Keep measured distances on the drift trajectory distinct from differences of two MSEs."""
    chunk = steps // STEP
    result = dict(trained_steps=steps, score=score, hps_abs=number(aux, "hps_abs"),
                  hps=number(aux, "hps"), drift_chunk=None, drift_delta=None)
    if score != number(aux, "traj_velocity_mse"):
        raise ValueError("inconsistent trajectory score")
    result["cumulative"] = dict(traj_velocity_mse=score - initial["traj_velocity_mse"],
                                hps=initial["hps_abs"] - result["hps_abs"])
    if dynamic:
        if aux["ref_ckpt"] != chunk:
            raise ValueError("misaligned ref_ckpt")
        result.update(ref_ckpt=chunk, **{k: number(aux, k) for k in GATES})
    ref = drift.get(str(chunk))
    if ref:
        gap = ref["hps_abs"] - result["hps_abs"]
        if dynamic and not math.isclose(gap, result["hps_ref"], abs_tol=1e-9):
            raise ValueError("hps_ref disagrees with drift checkpoint")
        result.update(drift_chunk=chunk, drift_delta=dict(hps_drop=gap, traj_vs_orig=score - ref["traj_vs_orig"]))
    return result


def gate_limits(path):
    try:
        policy = read_json(path)["config"]["apra"]
        return {k: dict(low=number(policy["gates"][k], "low"), high=number(policy["gates"][k], "high"),
                        cumulative=number(policy["gate_cumulative"], k)) for k in GATES}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid dynamic gate configuration: {exc}") from exc


def summarize_history(history, receipt, drift, limits):
    dynamic = receipt["arm"] == "D"
    removed = history["removed_single_blocks"]
    if (not isinstance(removed, list) or any(type(i) is not int or not 0 <= i < 20 for i in removed)
            or len(set(removed)) != len(removed)):
        raise ValueError("invalid removed_single_blocks")
    if (len(history["rounds"]) != 5 or history["params_final"] != receipt["params_final"]
            or history["trained_steps"] != receipt["trained_steps"]):
        raise ValueError("history disagrees with pruning receipt")
    base = history["aux_0"]
    initial = diagnostics(base, number(history, "score_0"), STEP, base, drift, dynamic)
    kept, rounds = initial, []
    for i, row in enumerate(history["rounds"], 1):
        # APRA records the candidate before rollback. Even rejected attempts consume a data chunk.
        steps = kept["trained_steps"] + STEP
        status, rejected = row["status"], row["rejected"]
        if (row["round"] != i or row["trained_steps"] != steps or status not in ("high", "mid", "low")
                or rejected is not (dynamic and status == "high")):
            raise ValueError(f"inconsistent decision or steps in round {i}")
        point = diagnostics(row["aux"], number(row, "score"), steps, base, drift, dynamic)
        point.update(round=i, status=status, rejected=rejected, params=number(row, "params"),
                     delta=number(row, "delta"), rates={k: number(row["rates"], k) for k in sorted(row["rates"])},
                     attempted_steps=(i + 1) * STEP)
        if not math.isclose(point["delta"], point["score"] - kept["score"], abs_tol=1e-9):
            raise ValueError(f"inconsistent delta in round {i}")
        if dynamic:
            for key, ref in (("gate_deltas", kept), ("gate_cumulative", initial)):
                point[key] = {k: number(row[key], k) for k in GATES}
                if any(not math.isclose(point[key][k], point[k] - ref[k], abs_tol=1e-9) for k in GATES):
                    raise ValueError(f"inconsistent {key} in round {i}")
            if limits:
                point["exceeded"] = [
                    f"{key}.{k}" for key, limit in (("gate_deltas", "high"), ("gate_cumulative", "cumulative"))
                    for k in GATES if point[key][k] > limits[k][limit]
                ]
                if bool(point["exceeded"]) != rejected:
                    raise ValueError(f"gate limits disagree with rollback in round {i}")
        if not rejected:
            kept = point
        point.update(retained_steps=kept["trained_steps"], retained_round=kept.get("round", 0))
        if dynamic:
            point["retained_gate_cumulative"] = {k: kept[k] - initial[k] for k in GATES}
        rounds.append(point)
    if (kept["trained_steps"] != receipt["trained_steps"]
            or kept.get("params", receipt["params_final"]) != receipt["params_final"]):
        raise ValueError("retained state disagrees with pruning receipt")
    final = diagnostics(history["aux_final"], number(history, "final_score"), receipt["trained_steps"],
                        base, drift, dynamic)
    if dynamic:
        final["gate_cumulative"] = {k: final[k] - initial[k] for k in GATES}
    return dict(params_orig=number(history, "params_orig"), removed_single_blocks=sorted(removed),
                initial=initial, rounds=rounds, final=final, gate_limits=limits)


def load_pruning(root, drift, missing):
    # Use the same receipt checks as the downstream capacity study, without importing the trainer.
    receipts = {followup.PRUNING[k]: v for k, v in followup.pruning_receipts(root).items()}
    pruning = {}
    for arm in ARMS:
        receipt = receipts[arm]
        folder = PRUNING / arm
        if receipt is None:
            missing.append(str(folder / "complete.json"))
            pruning[arm] = None
            continue
        full = receipt["rejected_rounds"] == 0
        if receipt.get("retained_full_budget", full) is not full:
            raise ValueError(f"{folder}/complete.json: inconsistent retained_full_budget")
        delta = receipt["params_final"] - receipt["target_params"]
        pruning[arm] = dict(receipt, retained_full_budget=full, params_delta=delta,
                            relative_error=delta / receipt["target_params"],
                            retained_fraction=receipt["trained_steps"] / receipt["attempted_steps"],
                            removed_single_blocks=None, initial=None, rounds=None, final=None)
        limits = None
        if arm == "D":
            protocol = folder / "protocol.json"
            if (root / protocol).exists():
                limits = gate_limits(root / protocol)
            else:
                missing.append(str(protocol))
        path = folder / "history.json"
        try:
            if (root / path).exists():
                pruning[arm].update(summarize_history(read_json(root / path), receipt, drift, limits))
            else:
                missing.append(str(path))
            path = folder / "final/prune_spec.json"
            if (root / path).exists():
                retained = [block["orig"] for block in read_json(root / path)["single"]]
                removed = [i for i in range(20) if i not in retained]
                if (sorted(retained + removed) != list(range(20))
                        or pruning[arm]["removed_single_blocks"] not in (None, removed)):
                    raise ValueError("inconsistent Single blocks in history and structure")
                pruning[arm]["removed_single_blocks"] = removed
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return pruning


def load_dataset(root, folder, filename, metrics, prompts, samples, draws, seed):
    expected = {(i, j) for i in range(prompts) for j in range(samples)}
    reference, runs, missing = {}, {}, []
    for model in MODELS:
        path = Path(folder) / model / filename
        if not (root / path).exists():
            missing.append(str(path))
            continue
        try:
            runs[model] = factorial.read_run(root / path, metrics, expected, reference)
            if "geneval" in metrics and len({cat for cat, _ in reference.values()}) != 6:
                raise ValueError("expected six GenEval categories")
        except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc

    def estimate(metric, left, right=None):
        if left not in runs or (right and right not in runs):
            return None
        # Pair by image key before averaging generations or drawing any quantile.
        groups = stats.strata(runs[left][metric], runs[right][metric] if right else None, samples)
        return stats.estimate(groups, np.random.default_rng(seed), draws)

    tables = {}
    for metric in metrics:
        arms = {model: estimate(metric, model) for model in MODELS}
        contrasts = {f"prune_{a}-prune_{b}": estimate(metric, f"prune_{a}", f"prune_{b}") for a, b in PAIRS}
        tables[metric] = dict(arms=arms, contrasts=contrasts)
    counts = {}
    for category, _ in reference.values():
        counts[category] = counts.get(category, 0) + 1
    coverage = dict(available=len(runs), expected=len(MODELS), missing=missing, prompts=prompts,
                    samples=samples, generation_seeds=list(range(42, 42 + samples)), categories=counts)
    return tables, coverage


def build_report(root=factorial.OUT, *, draws=10000, bootstrap_seed=7241):
    if draws < 1 or bootstrap_seed < 0:
        raise ValueError("invalid draws or bootstrap seed")
    root = Path(root)
    missing = []
    drift = load_drift(root, missing)
    pruning = load_pruning(root, drift, missing)
    gen, gen_counts = load_dataset(root, "geneval_4", "results.jsonl", ("geneval",), 553, 4, draws, bootstrap_seed)
    aux, aux_counts = load_dataset(root, "holdout", "aux.jsonl", ("hps", "clip"), 200, 1, draws, bootstrap_seed)
    comparisons = {}
    for a, b in PAIRS:
        left, right = pruning[a], pruning[b]
        name = f"prune_{a}-prune_{b}"
        comparisons[name] = None
        if left and right:
            comparisons[name] = dict(
                params_delta=left["params_final"] - right["params_final"],
                retained_steps_delta=left["trained_steps"] - right["trained_steps"],
                same_target_met=(a != "P31" and left["target_params"] == right["target_params"]
                                 and left["target_met"] and right["target_met"]),
            )
    return dict(pruning_root=str(PRUNING), seed=681, pruning=pruning, drift=drift, comparisons=comparisons,
                metrics={**gen, **aux}, coverage=dict(geneval=gen_counts, hps=aux_counts, clip=aux_counts),
                draws=draws, bootstrap_seed=bootstrap_seed, ci=CI, limitations=LIMITS,
                missing=missing + gen_counts["missing"] + aux_counts["missing"])


def score_cell(result, signed):
    if result is None:
        return "缺"
    lo, hi = result["ci95"]
    point = format(result["macro"], "+.5f" if signed else ".5f")
    return f"{point} [{lo:.5f}, {hi:.5f}]"


def gate_pair(values):
    return " / ".join(f"{values[k]:+.5f}" for k in GATES) if values else "—"


def round_tables(arm, run):
    lines = ["", f"### {arm} · {ARMS[arm]}", "",
             "| 轮 | 状态 | 决策 | 候选参数 | 候选步 → 保留步 | 轨迹 Δ | 各组本轮目标率 |",
             "|---|---|---|---:|---:|---:|---|"]
    for row in run["rounds"]:
        action = "回滚" if row["rejected"] else "保留"
        rates = " ".join(f"{k} {v:.3%}" for k, v in row["rates"].items())
        lines.append(f"| {row['round']} | {row['status']} | {action} | {row['params']:,} "
                     f"| {row['trained_steps']} → {row['retained_steps']} | {row['delta']:+.5f} | {rates} |")
    points = [("前置", run["initial"]), *((r["round"], r) for r in run["rounds"]), ("最终", run["final"])]
    lines.extend(["", "| 轮 | 轨迹 MSE | HPS 绝对值 | HPS 损失 | 累计轨迹增量 | 累计 HPS 损失 "
                  "| 漂移 ckpt | 轨迹 MSE 差 | 相对漂移 HPS 损失 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for label, row in points:
        gap, cum = row["drift_delta"], row["cumulative"]
        drift = (f"{row['drift_chunk']} | {gap['traj_vs_orig']:+.5f} | {gap['hps_drop']:+.5f}"
                 if gap else "缺 | 缺 | 缺")
        lines.append(f"| {label} | {row['score']:.5f} | {row['hps_abs']:.5f} | {row['hps']:+.5f} "
                     f"| {cum['traj_velocity_mse']:+.5f} | {cum['hps']:+.5f} | {drift} |")
    if arm == "D":
        lines.extend(["", "动态门控的每对数值依次为 `traj_ref`、`hps_ref`。增量相对上一保留状态，累计相对前置恢复后。"])
        if run["gate_limits"]:
            lines.append("两项增量均低于低阈值时上调，任一增量或累计量超过相应上限时回滚并下调。")
            for k, limit in run["gate_limits"].items():
                lines.append(f"- `{k}` 增量低阈值 {limit['low']}，增量上限 {limit['high']}，累计上限 {limit['cumulative']}。")
        else:
            lines.append("缺少动态协议，未核对触发阈值。")
        lines.extend(["", "| 轮 | 参照 ckpt | 实测损伤 | 门控增量 | 门控累计 | 保留状态累计 | 超限项 |",
                      "|---|---:|---:|---:|---:|---:|---|"])
        for label, row in points:
            exceeded = ", ".join(row.get("exceeded", [])) or ("缺" if row.get("rejected") else "—")
            lines.append(f"| {label} | {row['ref_ckpt']} | {gate_pair(row)} "
                         f"| {gate_pair(row.get('gate_deltas'))} | {gate_pair(row.get('gate_cumulative'))} "
                         f"| {gate_pair(row.get('retained_gate_cumulative'))} | {exceeded} |")
    return lines


def markdown(report):
    lines = ["# Stage 7 未蒸馏剪枝比较", "",
             f"数据来自 `{report['pruning_root']}`。缺表示所需输入未齐，不补零。{report['limitations']}",
             "", "## 剪枝与恢复", "",
             "| 组 | 实删 Single | 最终参数 | 目标参数 | 偏差 | 达到 ±0.5% | 回滚轮数 | 保留步 / 尝试步 |",
             "|---|---|---:|---:|---:|---|---:|---:|"]
    for arm, run in report["pruning"].items():
        label = f"{arm} {ARMS[arm]}"
        if run is None:
            lines.append(f"| {label} | 缺 | 缺 | 缺 | 缺 | 缺 | 缺 | 缺 |")
            continue
        blocks = run["removed_single_blocks"]
        removed = "缺" if blocks is None else ", ".join(map(str, blocks)) or "无"
        met = "是" if run["target_met"] else "否"
        lines.append(f"| {label} | {removed} | {run['params_final']:,} | {run['target_params']:,} "
                     f"| {run['params_delta']:+,} ({run['relative_error']:+.3%}) | {met} | {run['rejected_rounds']} "
                     f"| {run['trained_steps']} / {run['attempted_steps']} ({run['retained_fraction']:.1%}) |")

    gen, aux = report["coverage"]["geneval"], report["coverage"]["hps"]
    lines.extend(["", "## 标准评测", "",
                  f"`geneval_4` 完整 {gen['available']}/4 组，每组六类 553 题 × 4 张，种子 42 至 45。"
                  f"`holdout` 完整 {aux['available']}/4 组，每组 200 题 × 1 张，种子 42。",
                  f"{report['ci']}重抽 {report['draws']} 次，随机种子 {report['bootstrap_seed']}。"])
    for key, title in (("arms", "模型"), ("contrasts", "配对差值")):
        lines.extend(["", f"| {title} | GenEval [95% CI] | HPSv2.1 [95% CI] | CLIP [95% CI] |",
                      "|---|---:|---:|---:|"])
        for name in report["metrics"]["geneval"][key]:
            cells = [score_cell(report["metrics"][m][key][name], key == "contrasts") for m in factorial.METRICS]
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
    lines.extend(["", "| 对照 | 参数差 | 保留步数差 | 同目标且均达容差 |", "|---|---:|---:|---|"])
    for name, pair in report["comparisons"].items():
        if pair is None:
            lines.append(f"| `{name}` | 缺 | 缺 | 缺 |")
        else:
            matched = "是" if pair["same_target_met"] else "否"
            lines.append(f"| `{name}` | {pair['params_delta']:+,} | {pair['retained_steps_delta']:+} | {matched} |")

    lines.extend(["", "## 恢复诊断", "",
                  "此处 HPS 仅用于剪枝诊断，与标准留出集分开。轨迹 MSE 与 HPS 损失均相对原始 4B，"
                  "累计量从删块并前置恢复 2000 步后算起。各轮展示回滚前的候选值，最终行取实际保留模型。",
                  "轨迹 Δ 相对上一保留状态。仅 D 依据门控动态调整，固定组的状态标签不改变日程。",
                  "漂移按模型保留步数对齐，候选按回滚前步数对齐。轨迹 MSE 差为两者各自对原始 4B 的 MSE 之差"
                  "（模型减漂移），不能替代在漂移轨迹上实测的 `traj_ref`。相对漂移 HPS 损失为漂移减模型。"])
    if report["drift"]:
        lines.extend(["", "| 未剪枝漂移 ckpt | 步数 | 轨迹 MSE | HPS 绝对值 |", "|---|---:|---:|---:|"])
        for k, ref in report["drift"].items():
            lines.append(f"| {k} | {ref['steps']} | {ref['traj_vs_orig']:.5f} | {ref['hps_abs']:.5f} |")
    for arm, run in report["pruning"].items():
        if run and run["rounds"]:
            lines.extend(round_tables(arm, run))
    lines.extend(["", f"## 缺失文件（{len(report['missing'])}）", ""])
    lines.extend(f"- `{path}`" for path in report["missing"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=factorial.OUT, help="Stage 7 experiment root")
    parser.add_argument("--out", type=Path, help="separate report directory (default ROOT/prune_stats)")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=7241)
    args = parser.parse_args(argv)
    out = args.out or args.root / "prune_stats"
    if out.resolve() == args.root.resolve() or any(out.resolve().is_relative_to((args.root / folder).resolve())
                                                 for folder in ("pruning", "geneval_4", "holdout")):
        parser.error("choose an output directory separate from the inputs")
    try:
        report = build_report(args.root, draws=args.draws, bootstrap_seed=args.bootstrap_seed)
        files = {out / "prune_stats.md": markdown(report),
                 out / "prune_stats.json": json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"}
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
