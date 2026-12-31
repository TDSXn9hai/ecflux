"""Offline tests for the paired distillation plot. No files are written."""

import csv
from importlib.util import find_spec
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_distill_plot as plot  # noqa: E402


PAIRS = (
    ("new-vel", 9, "Real", "Joint", "Primary"),
    ("new_mix-vel_mix", 9, "Mixed", "Joint", "Exploratory"),
    ("n4-v4", 4, "Real", "Joint", "Exploratory"),
    ("n4_mix-v4_mix", 4, "Mixed", "Joint", "Exploratory"),
    ("h4_mix-v4_mix", 4, "Mixed", "H4", "Exploratory"),
    ("a4_mix-v4_mix", 4, "Mixed", "A4", "Exploratory"),
    ("n4_mix-v4_mix", 4, "Mixed", "Joint", "Follow-up"),
)


def summaries():
    """Use asymmetric paired intervals distinct from all arm and seed CIs."""
    files = {}
    for filename, group, primary in (
        ("factorial_800.json", PAIRS[:4], "new-vel"),
        ("followup_ablation_800.json", PAIRS[4:6], None),
        ("followup_long_2400.json", PAIRS[6:], "n4_mix-v4_mix"),
    ):
        long = filename.endswith("2400.json")
        steps, seeds, n = (2400, [683, 684], 4) if long else (800, [681, 682], 2)
        coverage = dict(samples=n, prompts=553, generation_seeds=list(range(42, 42 + n)),
                        categories=dict(a=100, b=94, c=80, d=100, e=80, f=99))
        arms, contrasts = {}, {}
        files[filename] = dict(steps=steps, seeds=seeds, samples=n, primary=primary, draws=10000,
                               coverage=dict(geneval=coverage),
                               metrics=dict(geneval=dict(arms=arms, contrasts=contrasts)))
        for pair, teacher, _, added, _ in group:
            left, right = pair.split("-")
            delta = -0.02 if long else 0.01
            for name, score in ((left, 0.6 + delta), (right, 0.6)):
                shift = 0.003 if name == left else 0
                arms[name] = dict(mean=dict(macro=score, ci95=[0.4, 0.7]),
                                  by_seed={str(seeds[0]): dict(macro=score - shift),
                                           str(seeds[1]): dict(macro=score + shift)})
            contrasts[pair] = dict(
                role="primary" if pair == primary else "exploratory",
                mean=dict(macro=delta, ci95=[delta - 0.015, delta + 0.007]),
                by_seed={str(seeds[1]): dict(macro=delta + 0.003, ci95=[-0.1, 0.1]),
                         str(seeds[0]): dict(macro=delta - 0.003, ci95=[-0.1, 0.1])})
            results = {}
            for key, diff in (("vel_mse", 0.0001), ("hid_sum", -0.002),
                              ("attn_sum", 0.000003 if added == "H4" else -0.001)):
                results[key] = dict(candidate=0.03 + diff, reference=0.03, delta=diff,
                                    ci95=[diff - abs(diff) * 0.9, diff + abs(diff) * 0.4],
                                    by_seed=[diff, diff])
            name = f"alignment/t{teacher}/{pair}_{steps}_{seeds[0]}_{seeds[1]}.json"
            files[name] = dict(teacher=teacher, seeds=seeds, pair=pair, t=[0.2, 0.5, 0.8],
                               n=200, draws=10000, results=results)
    return files


class DistillPlotTest(unittest.TestCase):
    def setUp(self):
        self.files = summaries()

    def load(self):
        with patch.object(plot, "read_json", side_effect=lambda path: self.files[str(path)]):
            return plot.load_rows(Path("."))

    def test_sources_and_teacher_specific_alignment(self):
        rows = self.load()
        self.assertEqual(tuple((r.pair, r.teacher, r.data, r.added, r.role) for r in rows), PAIRS)
        self.assertEqual([r.study.source for r in rows], ["factorial_800.json"] * 4 +
                         ["followup_ablation_800.json"] * 2 + ["followup_long_2400.json"])
        self.assertEqual(rows[0].alignment, "alignment/t9/new-vel_800_681_682.json")
        self.assertEqual(rows[3].alignment, "alignment/t4/n4_mix-v4_mix_800_681_682.json")
        self.assertEqual(rows[-1].alignment, "alignment/t4/n4_mix-v4_mix_2400_683_684.json")
        self.assertEqual(rows[3].estimates["geneval"].delta, 0.01)
        self.assertEqual(rows[-1].estimates["geneval"].delta, -0.02)

    def test_paired_interval_units_and_seed_order(self):
        estimates = self.load()[0].estimates
        for key, expected in (("geneval", (1, -0.5, 1.7)), ("vel_mse", (10, 1, 14)),
                              ("hid_sum", (-2, -3.8, -1.2)), ("attn_sum", (-1, -1.9, -0.6))):
            for actual, value in zip(estimates[key].scaled(key), expected, strict=True):
                self.assertAlmostEqual(actual, value)
        self.assertAlmostEqual(estimates["geneval"].by_seed[0], 0.007)
        self.assertAlmostEqual(estimates["geneval"].by_seed[1], 0.013)
        self.assertEqual(plot.number(0.00025496, 2), "0.00025")
        self.assertEqual(plot.number(-0.031162, 2), "−0.031")

    def test_csv_preserves_raw_contrasts_and_provenance(self):
        table = io.StringIO()
        plot.write_csv(self.load(), table)
        table.seek(0)
        rows = list(csv.DictReader(table))
        indexed = {(r["pair"], r["steps"], r["metric"]): r for r in rows}
        self.assertEqual(len(indexed), 28)
        self.assertEqual(len(rows), 28)
        g = indexed["n4_mix-v4_mix", "2400", "geneval"]
        self.assertEqual([g[k] for k in ("better", "seed_1", "seed_2", "prompts", "geneval_images_per_prompt",
                                         "source", "candidate_arm", "reference_arm")],
                         ["higher", "683", "684", "553", "4", "followup_long_2400.json", "n4_mix", "v4_mix"])
        self.assertAlmostEqual(float(g["ci95_low"]), -0.035)
        self.assertAlmostEqual(float(g["delta"]), -0.02)
        h = indexed["new-vel", "800", "hid_sum"]
        self.assertEqual((h["better"], h["prompts"], h["teacher_b"]), ("lower", "200", "9"))
        self.assertAlmostEqual(float(h["ci95_high"]), -0.0012)
        self.assertAlmostEqual(float(h["delta"]), -0.002)

    def test_reject_wrong_pair_teacher_seed_or_protocol(self):
        alignment = self.files["alignment/t9/new-vel_800_681_682.json"]
        report = self.files["followup_long_2400.json"]
        for record, key, value in ((alignment, "teacher", 4), (alignment, "seeds", [681]),
                                   (alignment, "pair", "vel-new"), (alignment, "n", 199),
                                   (alignment, "t", [0.2]), (report, "steps", 800),
                                   (report, "samples", 2), (report, "seeds", [681, 682]),
                                   (report["coverage"]["geneval"], "generation_seeds", [42, 43])):
            with self.subTest(key=key), patch.dict(record, {key: value}):
                with self.assertRaisesRegex(ValueError, key):
                    self.load()

    def test_reject_missing_or_inconsistent_paired_data(self):
        contrast = self.files["factorial_800.json"]["metrics"]["geneval"]["contrasts"]["new-vel"]
        hidden = self.files["alignment/t9/new-vel_800_681_682.json"]["results"]["hid_sum"]
        reversed_seeds = {"681": contrast["by_seed"]["682"], "682": contrast["by_seed"]["681"]}
        for record, change in ((contrast, {"mean": None}), (contrast, {"by_seed": {}}),
                               (contrast, {"by_seed": reversed_seeds}),
                               (contrast, {"role": "exploratory"}), (hidden, {"delta": 0.002}),
                               (hidden, {"by_seed": [-0.002]}), (hidden, {"ci95": [1, -1]}),
                               (hidden, {"ci95": [float("nan"), 0]})):
            with self.subTest(change=change), patch.dict(record, change):
                with self.assertRaisesRegex(ValueError, "new-vel"):
                    self.load()

    @unittest.skipUnless(find_spec("matplotlib"), "render in .venv-eval")
    def test_render_in_memory(self):
        fig = plot.plot(self.load())
        page, forest = fig.axes
        self.assertEqual([round(line.get_xdata()[0], 3) for line in forest.lines], [1] * 6 + [-2])
        self.assertLess(forest.get_xlim()[0], -3.5)
        self.assertGreater(forest.get_xlim()[1], 1.7)
        labels = " ".join(t.get_text() for t in page.texts)
        for label in ("Exploratory", "Follow-up", "800 training steps", "2,400 training steps",
                      "2 images per GenEval prompt", "4 images per GenEval prompt", "95% CI",
                      "Lower is better", "Higher is better", "paired prompt bootstrap"):
            self.assertIn(label, labels)
        for fmt, prefix in (("pdf", b"%PDF-"), ("png", b"\x89PNG")):
            output = io.BytesIO()
            fig.savefig(output, format=fmt)
            self.assertTrue(output.getvalue().startswith(prefix))


if __name__ == "__main__":
    unittest.main()
