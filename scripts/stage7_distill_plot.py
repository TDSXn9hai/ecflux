"""Plot paired Stage 7 distillation contrasts from the saved CPU summaries.

CUDA_VISIBLE_DEVICES='' .venv-eval/bin/python -B scripts/stage7_distill_plot.py

The CSV keeps the original units. Only the figure rescales estimates and both
endpoints of their paired intervals. No bootstrap is run on summary statistics.
"""

import csv
from dataclasses import dataclass
from itertools import groupby
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "outputs/stage7_20261228"


@dataclass(frozen=True)
class Study:
    source: str
    steps: int
    seeds: tuple[int, int]
    samples: int
    primary: str | None
    pairs: tuple[str, ...]


STUDIES = (
    Study("factorial_800.json", 800, (681, 682), 2, "new-vel",
          ("new-vel", "new_mix-vel_mix", "n4-v4", "n4_mix-v4_mix")),
    Study("followup_ablation_800.json", 800, (681, 682), 2, None,
          ("h4_mix-v4_mix", "a4_mix-v4_mix")),
    Study("followup_long_2400.json", 2400, (683, 684), 4, "n4_mix-v4_mix",
          ("n4_mix-v4_mix",)),
)
SCALES = {"hid_sum": 1_000, "attn_sum": 1_000, "vel_mse": 100_000, "geneval": 100}


@dataclass(frozen=True)
class Estimate:
    reference: float
    candidate: float
    delta: float
    ci95: tuple[float, float]
    by_seed: tuple[float, float]

    def __post_init__(self):
        values = (self.reference, self.candidate, self.delta, *self.ci95, *self.by_seed)
        if not all(type(x) in (float, int) and math.isfinite(x) for x in values):
            raise ValueError("non-finite or missing estimate")
        if len(self.ci95) != 2 or self.ci95[0] > self.ci95[1]:
            raise ValueError("invalid paired 95% interval")
        if (len(self.by_seed) != 2
                or not math.isclose(self.delta, sum(self.by_seed) / 2, abs_tol=1e-12)
                or not math.isclose(self.delta, self.candidate - self.reference, abs_tol=1e-12)):
            raise ValueError("inconsistent paired difference")

    def scaled(self, metric):
        return tuple(x * SCALES[metric] for x in (self.delta, *self.ci95))


@dataclass(frozen=True)
class Row:
    study: Study
    pair: str
    teacher: int
    data: str
    added: str
    role: str
    alignment: str
    estimates: dict[str, Estimate]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_fields(record, **expected):
    for key, value in expected.items():
        if record[key] != value:
            raise ValueError(f"expected {key}={value!r}, got {record[key]!r}")


def geneval_estimate(study, pair, metric):
    left, right = pair.split("-")
    candidate, reference = (metric["arms"][name] for name in (left, right))
    contrast = metric["contrasts"][pair]
    check_fields(contrast, role="primary" if pair == study.primary else "exploratory")
    seeds = [str(s) for s in study.seeds]
    if set(contrast["by_seed"]) != set(seeds) or contrast["mean"] is None:
        raise ValueError("missing paired GenEval result")
    deltas = tuple(contrast["by_seed"][s]["macro"] for s in seeds)
    for seed, delta in zip(seeds, deltas):
        diff = candidate["by_seed"][seed]["macro"] - reference["by_seed"][seed]["macro"]
        if not math.isclose(delta, diff, abs_tol=1e-12):
            raise ValueError(f"inconsistent GenEval difference for seed {seed}")
    # The source bootstrap binds both seeds within each prompt. Use the paired
    # interval directly, since marginal arm intervals omit that dependence.
    mean = contrast["mean"]
    return Estimate(reference["mean"]["macro"], candidate["mean"]["macro"],
                    mean["macro"], tuple(mean["ci95"]), deltas)


def load_pair(root, study, pair, geneval):
    left, right = pair.split("-")
    # Both teacher folders contain cross-teacher diagnostics for the same pair.
    # Match the teacher used for velocity supervision, even on mixed 9B images.
    teacher = {"vel": 9, "v4": 4}[right.removesuffix("_mix")]
    added = {"new": "Joint", "n4": "Joint", "h4": "H4", "a4": "A4"}[left.removesuffix("_mix")]
    data = "Mixed" if right.endswith("_mix") else "Real"
    role = "Exploratory"
    if pair == study.primary:
        role = "Follow-up" if study.steps == 2400 else "Primary"
    suffix = f"{study.steps}_{study.seeds[0]}_{study.seeds[1]}"
    path = f"alignment/t{teacher}/{pair}_{suffix}.json"
    alignment = read_json(root / path)
    check_fields(alignment, teacher=teacher, pair=pair, seeds=list(study.seeds),
                 n=200, t=[0.2, 0.5, 0.8], draws=10_000)
    estimates = {}
    for key in SCALES:
        if key == "geneval":
            estimates[key] = geneval_estimate(study, pair, geneval)
        else:
            r = alignment["results"][key]
            estimates[key] = Estimate(r["reference"], r["candidate"], r["delta"],
                                      tuple(r["ci95"]), tuple(r["by_seed"]))
    return Row(study, pair, teacher, data, added, role, path, estimates)


def load_rows(root=ROOT):
    rows = []
    for study in STUDIES:
        source = study.source
        try:
            report = read_json(root / study.source)
            check_fields(report, steps=study.steps, seeds=list(study.seeds), samples=study.samples,
                         primary=study.primary, draws=10_000)
            coverage = report["coverage"]["geneval"]
            check_fields(coverage, prompts=553, samples=study.samples,
                         generation_seeds=list(range(42, 42 + study.samples)))
            if len(coverage["categories"]) != 6 or sum(coverage["categories"].values()) != 553:
                raise ValueError("invalid GenEval category coverage")
            for pair in study.pairs:
                source = f"{study.source} / {pair}"
                rows.append(load_pair(root, study, pair, report["metrics"]["geneval"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source}: {exc}") from exc
    return rows


def csv_records(rows):
    for row in rows:
        study = row.study
        candidate, reference = row.pair.split("-")
        for metric, est in row.estimates.items():
            score = metric == "geneval"
            yield dict(pair=row.pair, teacher_b=row.teacher, training_data=row.data,
                       added=row.added, role=row.role, steps=study.steps,
                       geneval_images_per_prompt=study.samples, metric=metric,
                       prompts=553 if score else 200, better="higher" if score else "lower",
                       reference_arm=reference, candidate_arm=candidate,
                       reference=est.reference, candidate=est.candidate,
                       delta=est.delta, ci95_low=est.ci95[0], ci95_high=est.ci95[1],
                       seed_1=study.seeds[0], delta_seed_1=est.by_seed[0],
                       seed_2=study.seeds[1], delta_seed_2=est.by_seed[1],
                       figure_multiplier=SCALES[metric], source=study.source if score else row.alignment)


def write_csv(rows, stream):
    records = list(csv_records(rows))
    writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


INK, MUTED, RULE = "#152c40", "#43596b", "#cfdae1"
TEAL, RUST = "#006c63", "#a8431f"


def number(value, digits, signed=False):
    # Keep two significant digits for tiny effects, including interval bounds
    # near zero in the single-loss ablations.
    if 0 < abs(value) < 0.1:
        digits = max(digits, 1 - math.floor(math.log10(abs(value))))
    sign = "+" if signed and value > 0 else ""
    return sign + f"{value:.{digits}f}".replace("-", "−")


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    # A shared row layout keeps each paired interval next to its diagnostics.
    # Text positions use printer's points. The forest has its own linear pp axis.
    width, height = 1000, 620
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
    FigureCanvasAgg(fig)
    page = fig.add_axes((0, 0, 1, 1))
    page.set(xlim=(0, width), ylim=(height, 0))
    page.set_axis_off()
    forest = fig.add_axes((738 / width, 0, 132 / width, 1), sharey=page)
    forest.set_axis_off()
    bounds = [0.0]
    for row in rows:
        bounds.extend(row.estimates["geneval"].scaled("geneval"))
    margin = max(0.1, (max(bounds) - min(bounds)) * 0.07)
    left, right = forest.set_xlim(min(bounds) - margin, max(bounds) + margin)
    ticks = [x for x in MaxNLocator(4, steps=[1, 2, 5, 10]).tick_values(left, right) if left <= x <= right]

    def text(x, y, label, size=13, color=INK, bold=False, align="center"):
        page.text(x, y, label, fontsize=size, ha=align, va="center", color=color,
                  fontfamily="DejaVu Sans", weight="bold" if bold else "normal")

    text(14, 23, "Multi-level distillation vs. velocity alone", 23, bold=True, align="left")
    text(15, 49, "Δ = model with auxiliary losses − velocity-only baseline (V). "
         "Pairs share the teacher, data, training budget and seeds.",
         14, MUTED, align="left")
    for x, label, color in ((588, "Favors added losses", TEAL), (757, "Favors V", RUST),
                            (854, "CI includes zero", INK)):
        page.plot(x, 24, "o", color=color, ms=8)
        text(x + 10, 24, label, 12.5, color, bold=True, align="left")

    for start, end, label, note in (
        (15, 206, "Training setup", ""),
        (220, 606, "A   Held-out error change", "↓ Lower is better"),
        (620, 985, "B   GenEval macro score", "↑ Higher is better"),
    ):
        text(start, 82, label, 16, bold=True, align="left")
        text(end, 82, note, 13, MUTED, align="right")
        page.hlines(97, start, end, color=INK, lw=1.15)

    columns = {"hid_sum": (279, "Hidden (10⁻³)"), "attn_sum": (408, "Attention (10⁻³)"),
               "vel_mse": (541, "Velocity MSE (10⁻⁵)"), "geneval": (932, "Δ (pp) [95% CI]")}
    headers = ((44, "Teacher"), (113, "Data"), (178, "Added"), *columns.values(),
               (676, "V → model (%)"), (804, "Change (pp)"))
    for x, label in headers:
        text(x, 114, label, 12, MUTED, bold=True)

    def estimate(x, y, key, est):
        delta, low, high = est.scaled(key)
        score = key == "geneval"
        digits = 3 if score else 2
        if low <= 0 <= high:
            color = INK
        else:
            color = TEAL if (delta > 0) == score else RUST
        text(x, y - 8, number(delta, digits, signed=True), 14, color, bold=True)
        text(x, y + 9, f"[{number(low, digits)}, {number(high, digits)}]", 11.6, MUTED)
        if score:
            text(676, y, f"{100*est.reference:.3f} → {100*est.candidate:.3f}", 12)
            forest.hlines(y, low, high, color=color, lw=2)
            forest.vlines([low, high], y - 3.2, y + 3.2, color=color, lw=1.35)
            forest.plot(delta, y, "o", ms=8, color=color, mec="white", mew=0.85)

    y = 131
    for role, group in groupby(rows, key=lambda r: r.role):
        block = list(group)
        study = block[0].study
        page.fill_between([14, 986], y, y + 26, color="#e7eef3", lw=0)
        text(24, y + 13, role, 13, bold=True, align="left")
        text(222, y + 13, f"{study.steps:,} training steps     ·     {study.samples} images per GenEval prompt"
             f"     ·     training seeds {study.seeds[0]} and {study.seeds[1]}", 12.5, align="left")
        y += 26
        bottom = y + 44 * len(block)
        forest.vlines(ticks, y, bottom, color=RULE, lw=0.65, zorder=0)
        forest.vlines(0, y, bottom, color="#718594", lw=1.2, zorder=0)
        for row in block:
            center = y + 22
            text(44, center, f"{row.teacher}B", bold=True)
            text(113, center, row.data)
            text(178, center, row.added, bold=True)
            for key, (x, _) in columns.items():
                estimate(x, center, key, row.estimates[key])
            y += 44
            page.hlines(y, 14, 986, color=RULE, lw=0.7)
        page.vlines([213, 613], y - 44 * len(block), y, color=RULE, lw=0.8)

    for tick in ticks:
        label = f"{tick:+g}".replace("-", "−") if tick else "0"
        forest.text(tick, y + 12, label, ha="center", va="center",
                    fontsize=11.5, color=MUTED)

    notes = (
        "H4 adds hidden relations, A4 adds spatial attention and Joint adds both. "
        "In mixed training, 9B-generated images occupy 20% of training slots.",
        "Errors average over 200 real image–text pairs and three noise levels. "
        "GenEval averages six categories over 553 prompts (pp = percentage points).",
        "95% CIs use 10,000 paired prompt bootstrap draws, stratified by category for GenEval. "
        "They exclude variation across training seeds.",
        "Exploratory intervals are unadjusted. The follow-up reuses prompts and some generation seeds. "
        "Compare errors within each teacher.",
    )
    for i, line in enumerate(notes):
        text(15, y + 34 + i * 17, line, 12.2, MUTED, align="left")
    return fig


def main():
    rows = load_rows()
    fig = plot(rows)
    import matplotlib

    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "distill.png", dpi=300)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out / "distill.pdf", metadata={"CreationDate": None})
    with (out / "distill.csv").open("w", encoding="utf-8", newline="") as stream:
        write_csv(rows, stream)


if __name__ == "__main__":
    main()
