"""Draw the Stage 7 AI review figure from the verified aggregate report.

CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg .venv-eval/bin/python -B scripts/stage7_bridge_plot.py

CSV suffixes _pct and _pp denote percentages and percentage points. Pair
counts include one pairing per training seed with the same fixed reference.
"""

import csv
import json
import math
from pathlib import Path
from typing import NamedTuple


ROOT = Path(__file__).resolve().parents[1] / "outputs/stage7_20261228"
REFERENCES = {"full": "Historical 20k", "base": "Original 4B"}
MIXES = ("n4_mix", "v4_mix", "rf_mix")
SEEDS = (683, 684)
SOURCES = {"ai_review": "Fixed references", "review_long": "Mixes", "overall": "Overall"}


class Summary(NamedTuple):
    groups: list[dict]
    pairs: list[dict]
    diagnostics: list[dict]


def composition(group, models):
    # The denominator includes every NA. The report's model rate is conditional.
    n = no_error = error = na = 0
    for model in models:
        counts = model["counts"]
        good = counts["0"] + counts["1"]
        bad = counts["2"] + counts["3"]
        if (model["n"] != 240 or good + bad != model["judged"]
                or good + bad + counts["NA"] != model["n"]):
            raise ValueError(f"invalid grade counts for {group}")
        n += model["n"]
        no_error += good
        error += bad
        na += counts["NA"]
    return dict(section="new_round", group=group, n=n,
                grade_0_1_n=no_error, grade_2_3_n=error, na_n=na,
                grade_0_1_pct=100 * no_error / n, grade_2_3_pct=100 * error / n,
                na_pct=100 * na / n)


def paired(group, reference, contrast):
    by_seed = contrast["by_seed"]
    if (contrast["target"] != group or contrast["source"] != reference
            or set(by_seed) != {str(s) for s in SEEDS}):
        raise ValueError(f"unexpected comparison for {group} vs {reference}")
    seeds = [by_seed[str(s)] for s in SEEDS]
    for seed, row in zip(SEEDS, seeds):
        excluded = row["source_na"] + row["target_na"] - row["both_na"]
        if (row["total"] != 240 or row["paired_n"] != 240 - excluded
                or not 0 < row["paired_n"] <= 240 or row["source"] != reference
                or row["target"] != f"{group}_s{seed}_2400"):
            raise ValueError(f"invalid paired coverage for {group} vs {reference}, {seed}")

    # Pool counts for coverage only. The stored mean CI comes from joint
    # prompt resampling across seeds and cannot be recovered from marginal CIs.
    mean = contrast["mean"]
    delta = mean["failure_rate_delta"]
    low, high = mean["ci95"]
    expected = sum((s["new_failures"] - s["repairs"]) / s["paired_n"] for s in seeds) / 2
    if not math.isclose(delta, expected, abs_tol=1e-12) or not -1 <= low <= high <= 1:
        raise ValueError(f"invalid equal-weight contrast for {group} vs {reference}")
    paired_n = sum(s["paired_n"] for s in seeds)
    total = sum(s["total"] for s in seeds)
    return dict(section="new_round_paired", group=group, reference=reference,
                paired_n_683=seeds[0]["paired_n"], paired_n_684=seeds[1]["paired_n"],
                paired_n=paired_n, total_pairs=total, coverage_pct=100 * paired_n / total,
                equal_seed_delta_pp=100 * delta, ci95_low_pp=100 * low, ci95_high_pp=100 * high,
                valid_prompt_draws=mean["valid_draws"])


def summarize(report):
    protocol, overall = report["protocol"], report["overall"]
    if (protocol["schema"] != "stage7-bridge-stats-v1" or protocol["human"] is not False
            or tuple(protocol["seeds"]) != SEEDS or protocol["steps"] != 2400
            or protocol["draws"] != 10_000 or overall["prompts"] != 120
            or set(protocol["arms"]) != set(MIXES) or set(protocol["references"]) != set(REFERENCES)):
        raise ValueError("unexpected AI review protocol")
    models = overall["models"]
    groups = [composition(ref, [models[ref]]) for ref in REFERENCES]
    for group in MIXES:
        groups.append(composition(group, [models[f"{group}_s{s}_2400"] for s in SEEDS]))
    pairs = [paired(group, ref, overall["contrasts"][f"{group}-{ref}"])
             for ref in REFERENCES for group in MIXES]

    reliability = report["reliability"]
    diagnostics = []
    for source, subset in (("ai_review", groups[:2]), ("review_long", groups[2:]), ("overall", groups)):
        # Overall kappa is computed on the combined matched images in the report.
        r = reliability["overall"] if source == "overall" else reliability["by_source"][source]
        if (r["n"] != sum(g["n"] for g in subset)
                or r["new_judged"] != sum(g["n"] - g["na_n"] for g in subset)):
            raise ValueError(f"inconsistent matched image counts for {source}")
        diagnostics.append(dict(
            section="cross_round_diagnostic", group=source, n=r["n"],
            old_judged_n=r["old_judged"], new_judged_n=r["new_judged"],
            old_judged_pct=100 * r["old_judged_rate"], new_judged_pct=100 * r["new_judged_rate"],
            judged_delta_pp=100 * r["judged_rate_delta"], both_judged=r["both_judged"], kappa=r["kappa"]))
    return Summary(groups, pairs, diagnostics)


def write_csv(summary, stream):
    rows = [row for section in summary for row in section]
    fields = dict.fromkeys(key for row in rows for key in row)
    writer = csv.DictWriter(stream, fieldnames=[*fields, "human_review"], lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(dict(row, human_review=False))


INK, MUTED, RULE = "#152c40", "#43596b", "#cfdae1"
BLUE, RUST, GREY = "#176783", "#ad4625", "#dce3e9"


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    # Page positions in points. Each quantitative panel has its own x scale.
    width, height = 560, 545
    fig = Figure(figsize=(width / 72, height / 72), facecolor="white")
    FigureCanvasAgg(fig)
    page = fig.add_axes((0, 0, 1, 1))
    page.set(xlim=(0, width), ylim=(height, 0))
    page.set_axis_off()

    def scale(left, right, limits):
        ax = fig.add_axes((left / width, 0, (right - left) / width, 1), sharey=page)
        ax.set_xlim(*limits)
        ax.set_axis_off()
        return ax

    def text(x, y, label, size=9.2, color=INK, bold=False, align="center"):
        page.text(x, y, label, fontsize=size, color=color, va="center", ha=align,
                  fontfamily="DejaVu Sans", weight="bold" if bold else "normal")

    def heading(y, letter, title):
        text(10, y, letter, 12, BLUE, True, "left")
        text(28, y, title, 11.6, bold=True, align="left")

    text(10, 16, "Structural errors in generated images", 15.5, bold=True, align="left")
    text(550, 17, "AI review only  ·  No human ratings", 9.1, MUTED, True, "right")
    page.hlines([31, 181, 418], 10, 550, color=INK, lw=0.85)

    heading(46, "A", "New round, all images")
    states = (("grade_0_1_pct", BLUE, 195, "0–1   Normal / mild"),
              ("grade_2_3_pct", RUST, 308, "2–3   Clear / severe"),
              ("na_pct", GREY, 450, "NA   Unassessable"))
    for _, color, x, label in states:
        page.plot(x, 46, "s", ms=8, color=color)
        text(x + 10, 46, label, align="left")
    bars = scale(128, 550, (0, 100))
    for y, row in zip((67, 86, 110, 129, 148), summary.groups, strict=True):
        group = row["group"]
        text(10, y, REFERENCES.get(group, group), bold=True, align="left")
        text(119, y, f"n={row['n']}", 8.6, MUTED, align="right")
        left = 0
        for field, color, _, _ in states:
            pct = row[field]
            bars.barh(y, pct, left=left, height=16, color=color)
            bars.text(left + pct / 2, y, f"{pct:.1f}%", ha="center", va="center",
                      fontsize=9.2, weight="bold", color=INK if color == GREY else "white")
            left += pct
    text(10, 168, "Each fixed reference has 240 images. Each mix pools 240 images per training seed "
         "(683 and 684) at 2,400 steps.", 8.8, MUTED, align="left")

    heading(197, "B", "Paired error-rate differences in the new round")
    text(550, 197, "pp = percentage points", 8.8, MUTED, align="right")
    for x, label in ((45, "Reference"), (108, "Mix"), (231, "Mix − reference (pp)"),
                     (348, "Δ (pp)"), (411, "95% CI"), (506, "Pair coverage")):
        text(x, 217, label, 8.9, MUTED, True)
    page.hlines([227, 290, 353], 10, 550, color=RULE, lw=0.7)
    forest = scale(140, 322, (-12, 47))
    for tick in range(-10, 41, 10):
        forest.vlines(tick, 227, 353, lw=1 if tick == 0 else 0.55, color=MUTED if tick == 0 else RULE)
        forest.text(tick, 362, str(tick).replace("-", "−"), color=MUTED, fontsize=8.5,
                    va="center", ha="center")
    for i, row in enumerate(summary.pairs):
        y = 238 + 20 * i + 3 * (i // 3)
        if i % 3 == 1:
            text(10, y, REFERENCES[row["reference"]], bold=True, align="left")
        text(108, y, row["group"])
        delta, lo, hi = row["equal_seed_delta_pp"], row["ci95_low_pp"], row["ci95_high_pp"]
        forest.hlines(y, lo, hi, lw=1.8, color=BLUE)
        forest.vlines([lo, hi], y - 3, y + 3, lw=1.1, color=BLUE)
        forest.plot(delta, y, "o", ms=6.5, mec="white", mew=0.7, color=BLUE)
        text(366, y, signed(delta), color=BLUE, bold=True, align="right")
        text(411, y, f"[{signed(lo)}, {signed(hi)}]", 8.8)
        text(506, y, f"{row['paired_n']}/{row['total_pairs']}  ({row['coverage_pct']:.1f}%)", 8.8)
    notes = (
        "Pairs match on prompt and generation seed. Only pairs with two assessable images contribute to the error rates.",
        "Both training seeds use the same 240 reference images. The two seed-specific differences receive equal weight.",
        "95% CIs use 10,000 prompt bootstrap draws within each category, keeping both generations and seeds together.",
    )
    for i, note in enumerate(notes):
        text(10, 378 + 13 * i, note, 8.8, MUTED, align="left")

    heading(434, "C", "Cross-round reliability on the same images")
    text(550, 434, "Earlier ratings are for diagnostics only", 8.8, MUTED, align="right")
    for x, label in ((48, "Image set"), (112, "Images"), (193, "Assessable (old → new)"),
                     (325, "Change (pp)"), (445, "In both (n)"), (525, "Cohen’s κ")):
        text(x, 455, label, 8.9, MUTED, True)
    page.hlines([465, 505], 10, 550, color=RULE, lw=0.7)
    changes = scale(262, 361, (-26, 10))
    changes.vlines(0, 465, 526, color=MUTED, lw=0.9)
    for y, row in zip((475, 495, 516), summary.diagnostics, strict=True):
        bold = row["group"] == "overall"
        text(10, y, SOURCES[row["group"]], bold=bold, align="left")
        text(112, y, f"{row['n']:,}", bold=bold)
        text(166, y, f"{row['old_judged_pct']:.2f}%", bold=bold)
        text(193, y, "→", color=MUTED)
        text(220, y, f"{row['new_judged_pct']:.2f}%", bold=bold)
        change = row["judged_delta_pp"]
        changes.barh(y, change, height=9, color=BLUE)
        text(399, y, signed(change), color=BLUE, bold=bold, align="right")
        text(445, y, f"{row['both_judged']:,}", bold=bold)
        kappa = row["kappa"]
        text(525, y, "—" if kappa is None else f"{kappa:.4f}", bold=bold)
    text(10, 534, "Change is new minus old. Cohen’s κ measures agreement on grades 0–1 vs. 2–3 "
         "for images assessable in both rounds.", 8.8, MUTED, align="left")
    return fig


def main():
    source = ROOT / "bridge_stats/bridge_stats.json"
    summary = summarize(json.loads(source.read_text(encoding="utf-8")))
    fig = plot(summary)
    import matplotlib

    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "bridge.png", dpi=300)
    with matplotlib.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out / "bridge.pdf", metadata={"CreationDate": None})
    with (out / "bridge.csv").open("w", encoding="utf-8", newline="") as stream:
        write_csv(summary, stream)


if __name__ == "__main__":
    main()
