"""Check the archived Stage 7 comparisons and render the figure in memory."""

import csv
from importlib.util import find_spec
import io
from itertools import combinations
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_capacity_plot as plot  # noqa: E402


SOURCES = (
    ("followup_capacity_800.json", "structure_capacity.json", "review_capacity"),
    ("followup_extension_2400.json", "structure_long_cap.json", "review_extension"),
    ("reference_extended.json", "deployment_stats.json", "review_deployment"),
)


class CapacityPlotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = plot.load_summary()
        cls.short, cls.long, cls.deployed = cls.summary.estimates.values()

    def test_two_references_and_pruning_receipts(self):
        self.assertEqual((self.summary.p31_params, self.summary.p_params), (3_120_446_464, 2_891_348_480))
        self.assertEqual(round(self.summary.extra_pct, 2), 7.92)
        self.assertEqual([(c.steps, c.seeds, c.reference) for c in self.summary.estimates], [
            (800, (681, 682), "capp_mix"), (2400, (683, 684), "capp_mix"), (2400, (683, 684), "full")])
        for metric, candidate, same_batch, historical in (("geneval", 0.63004, 0.60510, 0.62005),
                                                         ("hps", 0.26930, 0.26200, 0.26561)):
            self.assertAlmostEqual(self.long[metric].candidate, candidate, places=5)
            self.assertEqual(self.long[metric].candidate, self.deployed[metric].candidate)
            self.assertAlmostEqual(self.long[metric].reference, same_batch, places=5)
            self.assertAlmostEqual(self.deployed[metric].reference, historical, places=5)

    def test_paired_differences_and_intervals_in_figure_units(self):
        # Rounded values from the paired means, in column order.
        expected = {
            "geneval": (3, [(3.355, 1.941, 4.740), (2.495, 1.091, 3.854), (1.000, -0.876, 2.876)]),
            "hps": (5, [(0.00717, 0.00549, 0.00894), (0.00730, 0.00567, 0.00899),
                        (0.00369, 0.00187, 0.00548)]),
            "overall": (2, [(-5.82, -10.45, -1.43), (-4.38, -8.87, -0.25), (-0.83, -6.26, 4.74)]),
            "people": (2, [(-11.94, -22.28, -2.20), (-10.30, -20.34, -0.25), (-12.80, -23.75, -2.38)]),
        }
        for metric, (digits, triples) in expected.items():
            for group, triple in zip(self.summary.estimates.values(), triples, strict=True):
                with self.subTest(metric=metric, expected=triple):
                    values = group[metric].scaled(metric)[:3]
                    self.assertEqual(tuple(round(v, digits) for v in values), triple)
                    sign = "above_zero" if triple[1] > 0 else "below_zero" if triple[2] < 0 else "includes_zero"
                    self.assertEqual(group[metric].direction, sign)

    def test_counts_pool_only_for_coverage(self):
        for group, overall, people in ((self.short, (142, 150), (45, 47)),
                                       (self.long, (133, 146), (42, 46)),
                                       (self.deployed, (120, 124), (37, 32))):
            for subset, counts, total in (("overall", overall, 480), ("people", people, 160)):
                est = group[subset]
                self.assertEqual((est.paired, est.total_pairs), (counts, total))
                self.assertAlmostEqual(est.coverage_pct, 100 * sum(counts) / total)
        people = self.deployed["people"]
        self.assertAlmostEqual(people.delta, (-6 / 37 - 3 / 32) / 2)
        self.assertNotAlmostEqual(people.delta, -9 / 69)

    def test_csv_keeps_sources_units_seeds_and_denominators(self):
        stream = io.StringIO()
        plot.write_csv(self.summary, stream)
        stream.seek(0)
        rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        for i, (scores, structure, review) in enumerate(SOURCES):
            group = rows[4 * i:4 * i + 4]
            self.assertEqual([r["source"] for r in group], [scores, scores, structure, structure])
            self.assertEqual([r["ai_round"] for r in group], ["", "", review, review])
            self.assertEqual([r["metric"] for r in group],
                             ["geneval", "hps", "structure_error_overall", "structure_error_people"])
            self.assertEqual([r["delta_unit"] for r in group], ["pp", "raw_score", "pp", "pp"])
            self.assertEqual([r["prompts"] for r in group], ["553", "200", "120", "40"])
            self.assertEqual([r["better"] for r in group], ["higher", "higher", "lower", "lower"])
            for r in group:
                self.assertEqual(r["reference_arm"], "full" if i == 2 else "capp_mix")
                self.assertEqual(r["reference_steps"], ("800", "2400", "20000")[i])
                self.assertEqual(r["bootstrap_unit"], "prompt")
                self.assertAlmostEqual(float(r["delta"]), (float(r["delta_seed_1"]) + float(r["delta_seed_2"])) / 2)
        self.assertEqual((rows[-1]["paired_n"], rows[-1]["total_pairs"]), ("69", "160"))
        self.assertEqual(rows[-1]["extra_params_pct"], "")
        self.assertAlmostEqual(float(rows[-1]["coverage_pct"]), 43.125)
        self.assertAlmostEqual(float(rows[-2]["ci95_high"]), 4.737078095501216)

    def test_reject_mismatched_sources_or_pooled_results(self):
        files = {name: json.loads((plot.TABLES / name).read_text(encoding="utf-8"))
                 for pair in SOURCES for name in pair[:2]}
        long = files["followup_extension_2400.json"]
        historical = files["reference_extended.json"]["metrics"]["geneval"]["candidates"]["capp31_mix"]
        deployment = files["deployment_stats.json"]
        pair = deployment["people"]["contrasts"]["capp31_mix-full"]
        for record, change in (
            (long["pruning"]["capp_mix"], {"seed": 683}),
            (long["coverage"]["hps"], {"prompts": 3185}),
            (long, {"seeds": [681, 682]}),
            (historical, {"vs_full": historical["vs_base"]}),
            (historical["vs_full"], {"ci95": [0.03, -0.02]}),
            (deployment["protocol"], {"human": True}),
            (deployment["sources"][0], {"directory": "review_extension/report"}),
            (deployment["sources"][0], {"selected": ["full"]}),
            (pair, {"source": "capp_mix"}),
            (pair["by_seed"]["684"], {"paired_n": 33}),
            (pair["mean"], {"failure_rate_delta": -9 / 69}),
            (pair["mean"], {"ci95": [float("nan"), 0]}),
        ):
            with (self.subTest(change=change), patch.dict(record, change),
                  patch.object(Path, "read_text", autospec=True, side_effect=lambda path, **kw: json.dumps(files[path.name]))):
                with self.assertRaises(ValueError):
                    plot.load_summary()

    @unittest.skipUnless(find_spec("matplotlib"), "render in .venv-eval")
    def test_rendered_layout_and_zero_markers(self):
        fig = plot.plot(self.summary)
        fig.set_dpi(144)
        fig.canvas.draw()
        page, *axes = fig.axes
        self.assertEqual(len(axes), 12)
        markers = [ax.lines[0] for ax in axes]
        self.assertEqual([i for i, m in enumerate(markers) if m.get_markerfacecolor() == "white"], [2, 8])
        for i, metric in enumerate(("geneval", "hps", "overall", "people")):
            for j, group in enumerate(self.summary.estimates.values()):
                ax = axes[3 * i + j]
                delta, low, high, *_ = group[metric].scaled(metric)
                self.assertEqual(ax.get_xlim(), axes[3 * i].get_xlim())
                self.assertAlmostEqual(ax.lines[0].get_xdata()[0], delta)
                segment, = ax.collections[-2].get_segments()
                self.assertEqual(tuple(segment[:, 0]), (low, high))
        labels = " ".join(t.get_text() for t in page.texts)
        for label in ("Same pruning batch", "Historical deployment", "2,400 vs. 20,000 steps",
                      "3.120B", "2.891B", "7.92%", "percentage points", "200 prompts", "69/160",
                      "one recovery run", "Only distillation", "AI review", "prompt sampling"):
            self.assertIn(label, labels)
        texts = [t for ax in fig.axes for t in ax.texts]
        boxes = [t.get_window_extent() for t in texts]
        for t, box in zip(texts, boxes):
            self.assertTrue(all(fig.bbox.contains(*p) for p in box.get_points()), t.get_text())
        for i, j in combinations(range(len(boxes)), 2):
            self.assertFalse(boxes[i].overlaps(boxes[j]), (texts[i].get_text(), texts[j].get_text()))
        for fmt, magic in (("png", b"\x89PNG"), ("pdf", b"%PDF-")):
            stream = io.BytesIO()
            fig.savefig(stream, format=fmt)
            self.assertTrue(stream.getvalue().startswith(magic))


if __name__ == "__main__":
    unittest.main()
