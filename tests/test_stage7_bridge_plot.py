"""In-memory tests for the Stage 7 aggregate-only AI review figure."""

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
from scripts import stage7_bridge_plot as plot  # noqa: E402


def agreement(n, old, new, both, kappa):
    return dict(n=n, old_judged=old, new_judged=new, both_judged=both, kappa=kappa,
                old_judged_rate=old / n, new_judged_rate=new / n, judged_rate_delta=(new - old) / n)


def example():
    def model(*counts):
        grades = dict(zip(("0", "1", "2", "3", "NA"), counts, strict=True))
        return dict(n=240, counts=grades, judged=240 - grades["NA"])

    models = {"full": model(64, 16, 60, 20, 80), "base": model(88, 12, 57, 3, 80)}
    arms = ["v4_mix", "n4_mix", "rf_mix"]
    contrasts = {}
    for group in arms:
        a, b = f"{group}_s683_2400", f"{group}_s684_2400"
        models[a] = model(90, 5, 60, 5, 80)
        models[b] = model(70, 10, 80, 20, 60)
        for ref in ("base", "full"):
            historical = ref == "full"
            # Deliberately reverse the order and give the seeds unequal coverage.
            seeds = {
                "684": dict(source=ref, target=b, total=240, paired_n=150, source_na=80,
                            target_na=60, both_na=50, repairs=5, new_failures=23 if historical else 41,
                            ci95=[-0.3, 0.4]),
                "683": dict(source=ref, target=a, total=240, paired_n=100, source_na=80,
                            target_na=80, both_na=20, repairs=15, new_failures=5 if historical else 35,
                            ci95=[-0.1, 0.3]),
            }
            mean = dict(failure_rate_delta=0.01 if historical else 0.22,
                        ci95=[-0.043, 0.083] if historical else [0.14, 0.35], valid_draws=10000)
            contrasts[f"{group}-{ref}"] = dict(source=ref, target=group, by_seed=seeds, mean=mean)
    return dict(
        protocol=dict(schema="stage7-bridge-stats-v1", human=False, references=["full", "base"],
                      arms=arms, seeds=[683, 684], steps=2400, draws=10000),
        overall=dict(prompts=120, n=1920, models=models, contrasts=contrasts),
        reliability=dict(by_source=dict(ai_review=agreement(480, 408, 320, 300, 0.7),
                                        review_long=agreement(1440, 900, 1020, 800, 0.8)),
                         overall=agreement(1920, 1308, 1340, 1100, 0.7791)))


class BridgePlotTest(unittest.TestCase):
    def setUp(self):
        self.report = example()

    def test_composition_keeps_na_and_counts_references_once(self):
        groups = {r["group"]: r for r in plot.summarize(self.report).groups}
        self.assertEqual({g: r["n"] for g, r in groups.items()},
                         dict(base=240, full=240, n4_mix=480, v4_mix=480, rf_mix=480))
        self.assertAlmostEqual(groups["base"]["grade_2_3_pct"], 25)
        for arm in ("n4_mix", "v4_mix", "rf_mix"):
            for key, count in (("grade_0_1", 175), ("grade_2_3", 165), ("na", 140)):
                self.assertEqual(groups[arm][key + "_n"], count)
                self.assertAlmostEqual(groups[arm][key + "_pct"], 100 * count / 480)

    def test_equal_seed_contrasts_and_joint_prompt_intervals(self):
        rows = plot.summarize(self.report).pairs
        self.assertEqual(len(rows), 6)
        self.assertEqual({(r["group"], r["reference"]) for r in rows},
                         {(g, ref) for g in ("v4_mix", "n4_mix", "rf_mix") for ref in ("base", "full")})
        for r in rows:
            self.assertEqual((r["paired_n_683"], r["paired_n_684"]), (100, 150))
            self.assertEqual((r["paired_n"], r["total_pairs"]), (250, 480))
            self.assertAlmostEqual(r["coverage_pct"], 100 * 250 / 480)
            expected = (1, -4.3, 8.3) if r["reference"] == "full" else (22, 14, 35)
            for key, value in zip(("equal_seed_delta_pp", "ci95_low_pp", "ci95_high_pp"), expected):
                self.assertAlmostEqual(r[key], value)

    def test_diagnostics_do_not_affect_new_round_estimates(self):
        before = plot.summarize(self.report)
        self.report["reliability"]["overall"] = agreement(1920, 1320, 1340, 1120, None)
        after = plot.summarize(self.report)
        self.assertEqual(before.groups, after.groups)
        self.assertEqual(before.pairs, after.pairs)
        self.assertIsNone(after.diagnostics[-1]["kappa"])
        stream = io.StringIO()
        plot.write_csv(before, stream)
        rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual(len(rows), 14)
        self.assertTrue(all(r["human_review"] == "False" for r in rows))
        diag = {r["group"]: r for r in rows if r["section"] == "cross_round_diagnostic"}
        self.assertAlmostEqual(float(diag["ai_review"]["judged_delta_pp"]), -88 / 480 * 100)
        self.assertAlmostEqual(float(diag["review_long"]["judged_delta_pp"]), 120 / 1440 * 100)
        self.assertEqual(diag["overall"]["both_judged"], "1100")
        self.assertAlmostEqual(float(diag["overall"]["kappa"]), 0.7791)

    def test_reject_inconsistent_counts_and_pooled_difference(self):
        overall = self.report["overall"]
        pair = overall["contrasts"]["n4_mix-full"]
        for record, change in ((self.report["protocol"], {"human": True}),
                               (overall["models"]["base"]["counts"], {"NA": 0}),
                               (pair["by_seed"]["683"], {"paired_n": 80}),
                               (pair["mean"], {"failure_rate_delta": 8 / 250}),
                               (pair["mean"], {"ci95": [0.01, -0.1]}),
                               (self.report["reliability"]["overall"], {"new_judged": 1920})):
            with self.subTest(change=change), patch.dict(record, change):
                with self.assertRaises(ValueError):
                    plot.summarize(self.report)

    @unittest.skipUnless(find_spec("matplotlib"), "render in .venv-eval")
    def test_figure_scales_labels_and_layout(self):
        fig = plot.plot(plot.summarize(self.report))
        fig.set_dpi(144)
        fig.canvas.draw()
        page, bars, forest, changes = fig.axes
        self.assertEqual(len(bars.patches), 15)
        self.assertEqual([line.get_xdata()[0] for line in forest.lines], [1] * 3 + [22] * 3)
        self.assertAlmostEqual(changes.patches[0].get_width(), -88 / 480 * 100)
        labels = " ".join(t.get_text() for t in page.texts)
        for label in ("AI review only", "No human ratings", "diagnostics only", "Unassessable",
                      "683 and 684", "equal weight", "prompt bootstrap", "Cohen’s κ", "0.7791"):
            self.assertIn(label, labels)
        texts = [t for ax in fig.axes for t in ax.texts]
        boxes = [t.get_window_extent() for t in texts]
        for t, box in zip(texts, boxes):
            self.assertTrue(all(fig.bbox.contains(*p) for p in box.get_points()), t.get_text())
        for i, j in combinations(range(len(boxes)), 2):
            self.assertFalse(boxes[i].overlaps(boxes[j]), (texts[i].get_text(), texts[j].get_text()))
        for fmt, magic in (("pdf", b"%PDF-"), ("png", b"\x89PNG")):
            output = io.BytesIO()
            fig.savefig(output, format=fmt)
            self.assertTrue(output.getvalue().startswith(magic))

    @unittest.skipUnless(find_spec("matplotlib"), "render in .venv-eval")
    def test_main_reads_one_aggregate_and_targets_only_bridge_files(self):
        out = plot.ROOT / "figures"
        with (patch.object(Path, "read_text", autospec=True, return_value=json.dumps(self.report)) as read,
              patch.object(Path, "mkdir", autospec=True),
              patch.object(Path, "open", autospec=True) as opened,
              patch.object(plot, "plot") as render):
            plot.main()
        read.assert_called_once_with(plot.ROOT / "bridge_stats/bridge_stats.json", encoding="utf-8")
        opened.assert_called_once_with(out / "bridge.csv", "w", encoding="utf-8", newline="")
        self.assertEqual([call.args[0] for call in render.return_value.savefig.call_args_list],
                         [out / "bridge.png", out / "bridge.pdf"])


if __name__ == "__main__":
    unittest.main()
