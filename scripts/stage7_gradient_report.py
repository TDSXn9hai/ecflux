"""Read-only stage 7 diagnostics. The cutoff is an inclusive, zero-based step.

    .venv-eval/bin/python scripts/stage7_gradient_report.py --through 500 --plot
    python scripts/stage7_gradient_report.py --seed 682 --steps 800 --data mix --arms new vel

Only --plot requires matplotlib. All results go under <root>/gradients.
"""

import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1] / "outputs/stage7_20261228"
ARMS = ("new", "legacy", "vel")
TERMS = ("vel", "hid", "attn")
PAIRS = tuple(combinations(TERMS, 2))
STEP = re.compile(r"(?:^|\s)step=(\d+)\b(.*)")


def number(x, field):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError(f"{field} missing or nonfinite")
    return x


def weights_at(cfg, step):
    start, end = cfg["ramp_start"], cfg["ramp_end"]
    scale = 1.0
    if cfg["progressive"]:
        scale = min(1., max(0., (step - start) / (end - start))) if end > start else float(step >= start)
    return {t: cfg[f"lambda_{t}"] * (1 if t == "vel" else scale) if cfg[f"use_{t}"] else 0.
            for t in TERMS}


def check_loss(text, step, cfg):
    metrics = {}
    for token in text.split():
        key, value = token.split("=", 1)
        if key in metrics:
            raise ValueError(f"duplicate {key}")
        metrics[key] = number(float(value), key)
    for term, weight in weights_at(cfg, step).items():
        # Trainer prints averages of microbatches to five significant digits.
        if not math.isclose(metrics[f"w_{term}"], weight, rel_tol=5e-5):
            raise ValueError(f"unexpected w_{term}")
        if weight > 0 and metrics[f"loss_{term}"] < 0:
            raise ValueError(f"negative loss_{term}")
        if not weight and f"loss_{term}" in metrics:
            raise ValueError(f"inactive loss_{term} reported")
    return metrics["loss_vel"]


def check_gradient(row, step, cfg):
    params = cfg["grad_diagnostics"].get("params", ["x_embedder.weight"])
    if row["rank"] != 0 or row["microbatch"] != 0 or row["params"] != params:
        raise ValueError("wrong rank, microbatch or parameters")
    weights, norms = row["weights"], row["norm"]
    for term, expected in weights_at(cfg, step).items():
        w = number(weights[term], f"w_{term}")
        if w < 0 or not math.isclose(w, expected):
            raise ValueError(f"unexpected w_{term}={w}")
        status, norm = row["status"][term], norms[term]
        if w > 0:
            if status != "ok" or number(norm, term) <= 0:
                raise ValueError(f"active {term} status={status} norm={norm}")
        elif status != "inactive" or norm is not None:
            raise ValueError(f"expected inactive {term} with null norm")

    for a, b in PAIRS:
        key = f"{a}_{b}"
        value = row["cos"][key]
        if weights[a] > 0 and weights[b] > 0:
            if not -1 <= number(value, key) <= 1:
                raise ValueError(f"invalid cosine {key}")
        elif value is not None:
            raise ValueError(f"expected null cosine {key}")

    # The diagnostic already differentiates w * loss, before accumulation.
    weighted, unweighted = {}, {}
    for t in ("hid", "attn"):
        weighted[t] = unweighted[t] = None
        if weights[t] and weights["vel"]:
            weighted[t] = number(norms[t] / norms["vel"], t)
            unweighted[t] = number(weighted[t] * weights["vel"] / weights[t], t)
    return dict(row, ratio_to_vel=weighted, unweighted_ratio_to_vel=unweighted)


def read_steps(path, expected, through, cfg, issues, *, gradient):
    """Reject duplicate steps entirely, including the first occurrence."""
    records, seen = {}, set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        issues.append(str(exc))
        return records
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            if gradient:
                row = json.loads(line)
                step = row["step"]
                if type(step) is not int or step < 0:
                    raise ValueError("invalid diagnostic step")
            else:
                match = STEP.search(line)
                if not match:
                    continue
                step = int(match[1])
            if step > through:
                continue
            if step in seen:
                records.pop(step, None)
                raise ValueError(f"duplicate step {step}")
            seen.add(step)
            if step not in expected:
                raise ValueError(f"unscheduled step {step}")
            records[step] = (check_gradient(row, step, cfg) if gradient
                             else check_loss(match[2], step, cfg))
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            issues.append(f"{path.name} line {line_no} {exc}")
    return records


def gradient_summary(rows):
    summary = {}
    for term in TERMS:
        active = [row for row in rows if row["status"][term] == "ok"]
        summary[term] = {"active_ok": len(active)}
        if term != "vel" and active:
            summary[term].update(median_ratio_to_vel=median(r["ratio_to_vel"][term] for r in active),
                                 median_cos_vel=median(r["cos"][f"vel_{term}"] for r in active))
    return summary


def inspect_run(root, arm, suffix, seed, steps, through):
    name = arm + suffix
    folder = root / "train" / name
    issues = []
    run = dict(name=name, issues=issues, gradients=[], losses={}, missing_log=[], missing_gradients=[])
    try:
        config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))["config"]
        train, cfg = config["train"], config["distill"]
        if config["seed"] != seed or train["max_steps"] != steps or not train["paired_order"]:
            raise ValueError("wrong seed, training budget or paired_order")
        if not cfg["use_vel"] or number(cfg["lambda_vel"], "lambda_vel") <= 0:
            raise ValueError("requires an active velocity term")
        if arm in ARMS:
            for term in ("hid", "attn"):
                if cfg[f"use_{term}"] != (arm != "vel"):
                    raise ValueError(f"unexpected use_{term} for {arm}")
                if arm != "vel" and number(cfg[f"lambda_{term}"], term) <= 0:
                    raise ValueError(f"expected positive lambda_{term}")
        every = train["log_every"]
        if type(every) is not int or every < 1:
            raise ValueError("invalid log_every")
        logs = set(range(0, through + 1, every))
        if through == steps - 1:
            logs.add(through)
        probe = cfg["grad_diagnostics"]
        probes = {s for s in probe["steps"] if s <= through}
        if 0 not in probes:
            raise ValueError("missing step 0 in diagnostics schedule")
        if 5 * steps // 8 <= through and 5 * steps // 8 not in probes:
            raise ValueError("missing stage 7 diagnostic at 5/8 of budget")
        run.update(pairing=dict(data=config["data"], batch=train["global_batch_size"],
                                micro=train["micro_batch_size"], log_every=every,
                                params=probe.get("params", ["x_embedder.weight"])),
                   ramp_start=cfg["ramp_start"], ramp_end=cfg["ramp_end"],
                   expected_log=sorted(logs), expected_gradients=sorted(probes))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        issues.append(f"run_config.json {exc}")
        return run

    losses = read_steps(root / "logs" / f"{name}.log", logs, through, cfg, issues, gradient=False)
    gradients = read_steps(folder / "grad_diagnostics.jsonl", probes, through, cfg, issues, gradient=True)
    run.update(losses=losses, gradients=[gradients[s] for s in sorted(gradients)],
               missing_log=sorted(logs - losses.keys()), missing_gradients=sorted(probes - gradients.keys()))
    run["gradient_summary"] = gradient_summary(run["gradients"])
    return run


def paired_stats(rows, arms):
    result = {"n": len(rows), "mean_loss": {}, "differences": {}}
    if not rows:
        return result
    for arm in arms:
        result["mean_loss"][arm] = mean(r[arm] for r in rows)
    for a, b in combinations(arms, 2):
        key = f"{a}-{b}"
        diffs = [r[key] for r in rows]
        result["differences"][key] = dict(mean=mean(diffs), median=median(diffs),
                                          mean_abs=mean(map(abs, diffs)), lower=sum(d < 0 for d in diffs))
    return result


def build_report(root=ROOT, *, arms=ARMS, seed=681, steps=800, through=None, data=""):
    if through is None:
        through = 5 * steps // 8
    if not 0 <= through < steps or len(set(arms)) != len(arms) or len(arms) < 2:
        raise ValueError("require 0 <= through < steps and at least two distinct arms")
    if "step" in arms or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", a) for a in arms):
        raise ValueError("invalid arm")
    if data and not re.fullmatch(r"[A-Za-z0-9_]+", data):
        raise ValueError("invalid arm or data suffix")
    suffix = f"{'_' + data if data else ''}_s{seed}_{steps}"
    runs = {a: inspect_run(root, a, suffix, seed, steps, through) for a in arms}
    issues = []
    for arm, run in runs.items():
        issues.extend(f"{arm} {msg}" for msg in run["issues"])
        for key in ("missing_log", "missing_gradients"):
            if run[key]:
                issues.append(f"{arm} {key} {run[key]}")

    common = set.intersection(*(set(r["losses"]) for r in runs.values()))
    first = runs[arms[0]]
    if any(r.get("pairing") != first.get("pairing") for r in runs.values()):
        issues.append("incompatible data, batch, logging interval or probe parameters")
        common.clear()
    if any(r.get("expected_gradients") != first.get("expected_gradients") for r in runs.values()):
        issues.append("incompatible diagnostic schedules")
    curve = []
    for step in sorted(common):
        row = {a: r["losses"][step] for a, r in runs.items()}
        row.update({f"{a}-{b}": row[a] - row[b] for a, b in combinations(arms, 2)})
        curve.append(dict(step=step, **row))
    zero = {a: r["losses"].get(0) for a, r in runs.items()}
    equal = len(set(zero.values())) == 1 if None not in zero.values() else None
    if equal is False:
        issues.append("step 0 loss_vel differs at logged precision")
    periods = {"all": paired_stats(curve, arms)}
    starts = {r.get("ramp_start") for r in runs.values()}
    if len(starts) == 1 and None not in starts:
        start = starts.pop()
        periods[f"step <= {start}"] = paired_stats([r for r in curve if r["step"] <= start], arms)
        periods[f"step > {start}"] = paired_stats([r for r in curve if r["step"] > start], arms)
    return dict(status="incomplete" if issues else "complete", issues=issues, seed=seed, steps=steps,
                through=through, data=data, runs=runs, step0_loss_vel=zero, step0_equal=equal,
                paired_curve=curve, paired_stats=periods, stem=f"{'-'.join(arms)}{suffix}_step{through}")


def fmt(value):
    return "-" if value is None else f"{value:.6g}"


def markdown(report, plot):
    runs = report["runs"]
    through = report["through"]
    state = "完成" if report["status"] == "complete" else "未完成"
    lines = [f"# 种子 {report['seed']} 的训练诊断（第 0 至 {through} 步，{state}）", ""]
    lines.extend(f"- {issue}" for issue in report["issues"])
    lines.extend(["", "## 速度损失", "",
                  "日志按相同步号取所有组的交集，每点是该优化步的微批平均值。均值按记录等权计算，未插值。",
                  "", "| 组别 | 有效日志 | 有效诊断 | 第 0 步 | 第 " + str(through) + " 步 | 配对均值 |",
                  "|---|---:|---:|---:|---:|---:|"])
    means = report["paired_stats"]["all"]["mean_loss"]
    for arm, run in runs.items():
        losses = run["losses"]
        lines.append(f"| {run['name']} | {len(losses)}/{len(run.get('expected_log', []))} "
                     f"| {len(run['gradients'])}/{len(run.get('expected_gradients', []))} "
                     f"| {fmt(losses.get(0))} | {fmt(losses.get(through))} | {fmt(means.get(arm))} |")
    lines.extend(["", "| 区间 | 配对点数 | 前组减后组 | 平均差 | 中位差 | 前组更低的点数 |",
                  "|---|---:|---|---:|---:|---:|"])
    for period, stats in report["paired_stats"].items():
        for key, d in stats["differences"].items():
            lines.append(f"| {period} | {stats['n']} | {key} | {fmt(d['mean'])} | {fmt(d['median'])} "
                         f"| {d['lower']} |")
    if plot:
        lines.extend(["", f"![配对速度损失曲线]({report['stem']}_velocity.png)"])
    lines.extend(["", "## 局部梯度", "",
                  "诊断限于 rank 0 的首个微批，累积前测量。V、H、A 分别为速度、隐藏、注意力项。"
                  "范数已含训练权重，比值以速度项为分母，还原值按两项权重反算。横杠表示未启用或无有效值。",
                  "", "| 组别 | V 有效活动次数 | H 有效活动次数 | A 有效活动次数 | 活动 H/V 中位数 | 活动 A/V 中位数 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm, run in runs.items():
        summary = run.get("gradient_summary", {})
        values = [summary.get(t, {}).get("active_ok") for t in TERMS]
        values += [summary.get(t, {}).get("median_ratio_to_vel") for t in TERMS[1:]]
        lines.append(f"| {arm} | " + " | ".join(map(fmt, values)) + " |")
    lines.extend([
                  "", "| 组别 | 步 | V 范数 | H 范数 | A 范数 | H/V | A/V | 还原 H/V | 还原 A/V "
                  "| cos(V,H) | cos(V,A) | cos(H,A) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for arm, run in runs.items():
        for g in run["gradients"]:
            values = [g["norm"][t] for t in TERMS]
            values += [g[key][t] for key in ("ratio_to_vel", "unweighted_ratio_to_vel") for t in TERMS[1:]]
            values += [g["cos"][f"{a}_{b}"] for a, b in PAIRS]
            lines.append(f"| {arm} | {g['step']} | " + " | ".join(map(fmt, values)) + " |")
    probes = sorted({p for r in runs.values() for g in r["gradients"] for p in g["params"]})
    lines.extend(["", f"观测参数为 `{', '.join(probes) or '-'}`。仅描述训练和局部梯度，不推断生成质量。", ""])
    return "\n".join(lines)


def plot_velocity(report, path):
    from matplotlib.figure import Figure

    arms = list(report["runs"])
    ref = "vel" if "vel" in arms else arms[-1]
    others = [a for a in arms if a != ref]
    colors = dict(zip(arms, ["#047565", "#be4c2e", "#385493", "#974b86", "#735223"]))
    fig = Figure(figsize=(10, 3.4 + 1.6 * len(others)), layout="constrained")
    axes = fig.subplots(len(arms), sharex=True, height_ratios=[2] + [1] * len(others))
    points = {r["step"]: r for r in report["paired_curve"]}
    xs = sorted({s for run in report["runs"].values() for s in run.get("expected_log", [])})
    for a in arms:
        ys = [points.get(x, {}).get(a, math.nan) for x in xs]
        axes[0].plot(xs, ys, ".--" if a == ref else ".-", lw=1.6, color=colors.get(a), label=a)
    axes[0].legend(ncol=len(arms), frameon=False)
    axes[0].set_ylabel("Velocity loss")
    axes[0].set_title(f"Seed {report['seed']}   /   {len(points)} paired steps   /   {report['status']}",
                      loc="left", weight="bold", pad=12)
    for ax, a in zip(axes[1:], others):
        ys = [points[x][a] - points[x][ref] if x in points else math.nan for x in xs]
        ax.axhline(0, color="#677888", lw=1)
        ax.plot(xs, ys, ".-", lw=1.4, color=colors.get(a))
        ax.set_ylabel(f"{a} - {ref}")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e7ec")
        ax.set_axisbelow(True)
        ax.margins(x=.01)
    axes[-1].set_xlabel("Training step")
    fig.savefig(path, dpi=160)


def write_report(report, root, plot=False):
    folder = root / "gradients"
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / report["stem"]
    base.with_suffix(".json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    arms = list(report["runs"])
    fields = ["step", *arms, *(f"{a}-{b}" for a, b in combinations(arms, 2))]
    with (folder / f"{base.name}_velocity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["paired_curve"])
    if plot:
        plot_velocity(report, folder / f"{base.name}_velocity.png")
    base.with_suffix(".md").write_text(markdown(report, plot), encoding="utf-8")
    return base.with_suffix(".md")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=681)
    parser.add_argument("--steps", type=int, default=800, help="total training budget")
    parser.add_argument("--through", type=int, help="inclusive step, defaults to 5/8 of budget")
    parser.add_argument("--data", default="", help="run name suffix, e.g. mix")
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--plot", action="store_true", help="render PNG using .venv-eval")
    args = parser.parse_args()
    try:
        report = build_report(args.root, arms=args.arms, seed=args.seed, steps=args.steps,
                              through=args.through, data=args.data)
    except ValueError as exc:
        parser.error(str(exc))
    path = write_report(report, args.root, args.plot)
    print(report["status"], len(report["paired_curve"]), "paired steps", path)
    for issue in report["issues"]:
        print(issue)
    return int(report["status"] != "complete")


if __name__ == "__main__":
    raise SystemExit(main())
