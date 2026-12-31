"""Plot Stage 7 capacity and deployment comparisons from six aggregate tables.

CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg .venv-eval/bin/python -B scripts/stage7_capacity_plot.py

CSV differences and paired intervals use the figure units. The two raw columns
hold the original scores or the error rates on jointly assessable pairs.
"""

import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/experiments/2026-12-28-stage7/tables"
OUT = ROOT / "outputs/stage7_20261228/figures"
P31, P, HISTORICAL = "capp31_mix", "capp_mix", "full"


@dataclass(frozen=True)
class Comparison:
    steps: int
    seeds: tuple[int, int]
    reference: str
    scores: str
    structure: str
    review: str

    @property
    def historical(self):
        return self.reference == HISTORICAL


COMPARISONS = (
    Comparison(800, (681, 682), P, "followup_capacity_800.json", "structure_capacity.json",
               "review_capacity"),
    Comparison(2400, (683, 684), P, "followup_extension_2400.json", "structure_long_cap.json",
               "review_extension"),
    Comparison(2400, (683, 684), HISTORICAL, "reference_extended.json", "deployment_stats.json",
               "review_deployment"),
)
PROMPTS = {"geneval": 553, "hps": 200, "overall": 120, "people": 40}


@dataclass(frozen=True)
class Estimate:
    candidate: float
    reference: float
    delta: float
    ci95: tuple[float, float]
    by_seed: tuple[float, float]
    paired: tuple[int, int] | None = None
    total_pairs: int | None = None

    def __post_init__(self):
        values = (self.candidate, self.reference, self.delta, *self.ci95, *self.by_seed)
        if not all(type(x) in (float, int) and math.isfinite(x) for x in values):
            raise ValueError("missing or non-finite estimate")
        low, high = self.ci95
        if low > high:
            raise ValueError("reversed paired interval")
        if (not math.isclose(self.delta, self.candidate - self.reference, abs_tol=1e-12)
                or not math.isclose(self.delta, sum(self.by_seed) / 2, abs_tol=1e-12)):
            raise ValueError("inconsistent equal-seed difference")

    @property
    def direction(self):
        low, high = self.ci95
        if low <= 0 <= high:
            return "includes_zero"
        return "above_zero" if low > 0 else "below_zero"

    @property
    def coverage_pct(self):
        return 100 * sum(self.paired) / self.total_pairs if self.paired else None

    def scaled(self, metric):
        factor = 1 if metric == "hps" else 100
        return tuple(x * factor for x in (self.delta, *self.ci95, *self.by_seed))


@dataclass(frozen=True)
class Summary:
    p31_params: int
    p_params: int
    estimates: dict[Comparison, dict[str, Estimate]]

    @property
    def extra_pct(self):
        return 100 * (self.p31_params - self.p_params) / self.p_params


def check(row, **expected):
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"expected {key}={value!r}, got {row[key]!r}")


def seed_rows(rows, comparison):
    if set(rows) != {str(s) for s in comparison.seeds}:
        raise ValueError("unexpected distillation seeds")
    return tuple(rows[str(s)] for s in comparison.seeds)


def score(report, comparison, metric):
    table = report["metrics"][metric]
    if comparison.historical:
        candidate = table["candidates"][P31]
        reference = table["history"][HISTORICAL]
        mean = candidate["vs_full"]
        seeds = candidate["vs_full_by_seed"]
    else:
        samples = 4 if metric == "geneval" else 1
        check(report["coverage"][metric], prompts=PROMPTS[metric], samples=samples,
              generation_seeds=list(range(42, 42 + samples)), missing=[])
        candidate = table["arms"][P31]
        reference = table["arms"][P]["mean"]
        pair = table["contrasts"][f"{P31}-{P}"]
        mean, seeds = pair["mean"], pair["by_seed"]
        for seed in comparison.seeds:
            c = candidate["by_seed"][str(seed)]["macro"]
            r = table["arms"][P]["by_seed"][str(seed)]["macro"]
            if not math.isclose(c - r, seeds[str(seed)]["macro"], abs_tol=1e-12):
                raise ValueError(f"inconsistent {metric} difference for seed {seed}")
    return Estimate(candidate["mean"]["macro"], reference["macro"], mean["macro"],
                    tuple(mean["ci95"]), tuple(s["macro"] for s in seed_rows(seeds, comparison)))


def structural_error(report, comparison, subset):
    data = report[subset]
    check(data, prompts=PROMPTS[subset])
    pair = data["contrasts"][f"{P31}-{comparison.reference}"]
    check(pair, target=P31, source=comparison.reference)
    rows = seed_rows(pair["by_seed"], comparison)
    selected = report["sources"][0]["selected"]
    for seed, row in zip(comparison.seeds, rows):
        suffix = f"_s{seed}_{comparison.steps}"
        source = HISTORICAL if comparison.historical else P + suffix
        check(row, target=P31 + suffix, source=source, total=2 * data["prompts"])
        if row["target"] not in selected or source not in selected:
            raise ValueError("missing model in the AI review round")
        n = row["paired_n"]
        excluded = row["source_na"] + row["target_na"] - row["both_na"]
        if (not 0 < n <= row["total"] or n != row["total"] - excluded
                or n != sum(row[k] for k in ("both_pass", "both_fail", "repairs", "new_failures"))):
            raise ValueError(f"invalid joint coverage for seed {seed}")
        expected = (row["new_failures"] - row["repairs"]) / n
        if not math.isclose(expected, row["failure_rate_delta"], abs_tol=1e-12):
            raise ValueError(f"inconsistent paired error rate for seed {seed}")

    # Only coverage pools counts. Each seed has equal weight in the difference,
    # and its reference images may be shared with the other seed.
    mean = pair["mean"]
    check(mean, valid_draws=report["protocol"]["draws"])
    return Estimate(sum(r["target_failure_rate"] for r in rows) / 2,
                    sum(r["source_failure_rate"] for r in rows) / 2,
                    mean["failure_rate_delta"], tuple(mean["ci95"]),
                    tuple(r["failure_rate_delta"] for r in rows),
                    tuple(r["paired_n"] for r in rows), sum(r["total"] for r in rows))


def load_summary(tables=TABLES):
    estimates = {}
    params = None
    for comp in COMPARISONS:
        scores = json.loads((tables / comp.scores).read_text(encoding="utf-8"))
        structure = json.loads((tables / comp.structure).read_text(encoding="utf-8"))
        try:
            check(scores, steps=comp.steps, seeds=list(comp.seeds), draws=10_000)
            if not comp.historical:
                pruning = scores["pruning"]
                for arm, name in ((P31, "P31"), (P, "P")):
                    check(pruning[arm], arm=name, seed=681, target_met=True, smoke=False)
                sizes = (pruning[P31]["params_final"], pruning[P]["params_final"])
                if not sizes[0] > sizes[1] > 0 or (params and sizes != params):
                    raise ValueError("inconsistent pruning parameter counts")
                params = sizes

            check(structure["protocol"], human=False, steps=comp.steps, seeds=list(comp.seeds),
                  generation_seeds=[812, 813], draws=10_000,
                  schema="stage7-bridge-stats-v1" if comp.historical else "stage7-paired-structure-v1")
            # Reject comparisons assembled from ratings in different AI rounds.
            source, = structure["sources"]
            check(source, schema="stage7-candidate-ai-v1")
            if Path(source["directory"]).parent.name != comp.review:
                raise ValueError("unexpected AI review round")
            estimates[comp] = {
                "geneval": score(scores, comp, "geneval"),
                "hps": score(scores, comp, "hps"),
                "overall": structural_error(structure, comp, "overall"),
                "people": structural_error(structure, comp, "people"),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{comp.scores} / {comp.structure}: {exc}") from exc

    # The same P31 checkpoints appear in the two 2,400-step score tables.
    # Their structural ratings come from separate rounds and can differ.
    _, extension, deployment = COMPARISONS
    for metric in ("geneval", "hps"):
        if estimates[extension][metric].candidate != estimates[deployment][metric].candidate:
            raise ValueError(f"different P31 scores at 2,400 steps for {metric}")
    return Summary(*params, estimates)


def csv_records(summary):
    for comp, estimates in summary.estimates.items():
        for metric, est in estimates.items():
            delta, low, high, first, second = est.scaled(metric)
            yield dict(
                comparison="historical_deployment" if comp.historical else "same_pruning_batch",
                candidate_arm=P31, reference_arm=comp.reference, candidate_steps=comp.steps,
                reference_steps=20_000 if comp.historical else comp.steps,
                candidate_params=summary.p31_params, reference_params=None if comp.historical else summary.p_params,
                extra_params_pct=None if comp.historical else summary.extra_pct,
                metric=f"structure_error_{metric}" if est.paired else metric, prompts=PROMPTS[metric],
                better="lower" if est.paired else "higher", delta_unit="raw_score" if metric == "hps" else "pp",
                candidate_raw=est.candidate, reference_raw=est.reference, delta=delta,
                ci95_low=low, ci95_high=high, ci_direction=est.direction, bootstrap_unit="prompt",
                distillation_seed_1=comp.seeds[0], delta_seed_1=first,
                distillation_seed_2=comp.seeds[1], delta_seed_2=second,
                paired_n_seed_1=est.paired[0] if est.paired else None,
                paired_n_seed_2=est.paired[1] if est.paired else None,
                paired_n=sum(est.paired) if est.paired else None, total_pairs=est.total_pairs,
                coverage_pct=est.coverage_pct, ai_round=comp.review if est.paired else None,
                source=comp.structure if est.paired else comp.scores,
            )


def write_csv(summary, stream):
    rows = list(csv_records(summary))
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


INK, MUTED, RULE = "#152c40", "#425869", "#cbd7de"
TEAL, RUST = "#006963", "#a64520"


def signed(x, digits):
    return f"{x:+.{digits}f}".replace("-", "−") if x else "0"


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    width, height = 740, 523
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
    FigureCanvasAgg(fig)
    page = fig.add_axes((0, 0, 1, 1))
    page.set(xlim=(0, width), ylim=(height, 0))
    page.set_axis_off()

    def text(x, y, label, size=10.5, color=INK, bold=False, align="center"):
        page.text(x, y, label, fontsize=size, color=color, va="center", ha=align,
                  fontfamily="DejaVu Sans", weight="bold" if bold else "normal")

    text(14, 19, "Model capacity and image quality", 18, bold=True, align="left")
    for x, fill, label in ((452, INK, "95% CI excludes zero"), (598, "white", "95% CI includes zero")):
        page.plot(x, 19, "o", ms=6.5, mfc=fill, mec=INK, mew=1.4)
        text(x + 10, 19, label, color=MUTED, align="left")
    text(14, 41, f"P31 ({summary.p31_params / 1e9:.3f}B) retains two more blocks than P "
         f"({summary.p_params / 1e9:.3f}B), increasing the parameter count by {summary.extra_pct:.2f}%.",
         11.6, align="left")

    centers = (233, 429, 627)
    text(14, 67.5, "Difference [95% CI]", 10.4, bold=True, align="left")
    text(14, 92, "P31 − reference", 11.7, bold=True, align="left")
    text(14, 107, "pp = percentage points", 9.7, MUTED, align="left")
    for left, right, title, color in ((138, 524, "A    Same pruning batch", TEAL),
                                      (533, 726, "B    Historical deployment", RUST)):
        page.axhspan(56, 79, left / width, right / width, color=color, lw=0)
        text((left + right) / 2, 67.5, title, 12, "white", True)
    for x, comp in zip(centers, COMPARISONS):
        label = "P31 − historical model" if comp.historical else "P31 − P"
        budget = "2,400 vs. 20,000 steps" if comp.historical else f"{comp.steps:,} steps each"
        text(x, 92, label, 11.7, bold=True)
        text(x, 107, budget, 10.7, MUTED)

    def section(y, title, direction):
        page.axhspan(y - 11, y + 11, 14 / width, 726 / width, color="#edf2f5", lw=0)
        text(20, y, title, 11.5, bold=True, align="left")
        text(719, y, direction, 10.8, bold=True, align="right")

    section(131, "Benchmark scores", "Higher scores favor P31  →")
    section(286, "Structural error rates from AI review", "←  Lower error rates favor P31")
    page.hlines([208, 363], 14, 726, color=RULE, lw=0.65)
    for top, bottom in ((142, 275), (297, 430)):
        page.vlines(528.5, top, bottom, color=RULE, lw=1)

    # Each metric has one scale across the three columns. The zero mark
    # always retains its sign convention, including for error rates.
    def interval(x, y, estimate, metric, ticks, digits, color):
        delta, low, high, *_ = estimate.scaled(metric)
        if not ticks[0] <= low <= delta <= high <= ticks[-1]:
            raise ValueError(f"{metric} interval outside plotting range")
        label = f"[{signed(low, digits)}, {signed(high, digits)}]"
        split = x - (24 if metric == "hps" else 19)
        text(split - 3, y, signed(delta, digits), 11.5 if metric == "hps" else 12.4, color, True, "right")
        text(split + 3, y, label, 9.7 if metric == "hps" else 10.3, align="left")
        axis = fig.add_axes(((x - 76) / width, 0, 152 / width, 1), sharey=page)
        axis.set_axis_off()
        axis.set_xlim(ticks[0], ticks[-1])
        line = y + 16
        axis.hlines(line, *axis.get_xlim(), lw=0.8, color=RULE)
        for tick in ticks:
            extent = 5.5 if tick == 0 else 2.5
            axis.vlines(tick, line - extent, line + extent, lw=0.8,
                        color=MUTED if tick == 0 else RULE, clip_on=False)
            axis.text(tick, line + 12, signed(tick, 3 if metric == "hps" else 0),
                      fontsize=9, color=MUTED, ha="center", va="center")
        axis.hlines(line, low, high, lw=2, color=color)
        axis.vlines([low, high], line - 3.3, line + 3.3, lw=1.25, color=color)
        fill = "white" if estimate.direction == "includes_zero" else color
        axis.plot(delta, line, "o", ms=6.5, mfc=fill, mec=color, mew=1.5)
        if estimate.paired:
            detail = f"{sum(estimate.paired)}/{estimate.total_pairs}  ({estimate.coverage_pct:.1f}%)"
        else:
            detail = f"{estimate.candidate:.5f}  vs.  {estimate.reference:.5f}"
        text(x, y + 44, detail, 10.3, MUTED)

    for y, metric, label, ticks, digits in (
        (155, "geneval", "GenEval (pp)", (-2, 0, 2, 4, 6), 3),
        (221, "hps", "HPSv2.1 (raw)", (0, 0.005, 0.010), 5),
        (310, "overall", "Overall (pp)", (-25, -15, -5, 0, 5), 2),
        (376, "people", "People (pp)", (-25, -15, -5, 0, 5), 2),
    ):
        text(14, y, label, 11.9, bold=True, align="left")
        text(14, y + 17, f"{PROMPTS[metric]} prompts", 10.4, MUTED, align="left")
        detail = "Assessable pairs" if metric in ("people", "overall") else "Raw scores"
        text(14, y + 44, detail, 10.3, MUTED, align="left")
        for x, comp in zip(centers, COMPARISONS):
            interval(x, y, summary.estimates[comp][metric], metric, ticks, digits,
                     RUST if comp.historical else TEAL)

    page.hlines(434, 14, 726, color=INK, lw=0.9)
    notes = (
        ("Training", "P and P31 each had one recovery run after pruning (seed 681). Only distillation used two seeds, weighted equally."),
        ("Seeds", "Distillation used 681 and 682 at 800 steps, 683 and 684 at 2,400. Both P31 runs in B share one fixed historical reference."),
        ("AI review", "Each column uses its own round of ratings for both models. Both images must be assessable. Grades 2–3 are errors."),
        ("Intervals", "95% CIs reflect prompt sampling only (10,000 paired bootstrap draws). They exclude variation across training runs."),
        ("Scope", "These comparisons are exploratory. In B, the models also differ in their starting weights and training schedules."),
    )
    for i, (label, note) in enumerate(notes):
        text(14, 449 + 15 * i, label, 10.2, bold=True, align="left")
        text(78, 449 + 15 * i, note, 10.2, MUTED, align="left")
    return fig


def main():
    summary = load_summary()
    fig = plot(summary)
    import matplotlib

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "capacity.png", dpi=300)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(OUT / "capacity.pdf", metadata={"CreationDate": None})
    with (OUT / "capacity.csv").open("w", encoding="utf-8", newline="") as stream:
        write_csv(summary, stream)


if __name__ == "__main__":
    main()
