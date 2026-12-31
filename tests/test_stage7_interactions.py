"""CPU checks for the two loss interactions and the two same-data teacher contrasts."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_interactions as interactions  # noqa: E402


LOSS9 = "(new-va)-(vh-vel)"
LOSS4 = "(n4_mix-a4_mix)-(h4_mix-v4_mix)"
REAL = "(n4-v4)-(new-vel)"
MIX = "(n4_mix-v4_mix)-(new_mix-vel_mix)"


class InteractionsTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, folder, run, rows):
        path = self.root / folder / run / ("aux.jsonl" if folder == "holdout" else "results.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def holdout(self, arm, seed, scores):
        rows = [dict(prompt_id=f"holdout-{i:03}", prompt=f"text {i}", seed=42, batch_index=i % 4,
                     hps=0.25 - x / 1024, clip=20 + x) for i, x in enumerate(scores)]
        self.write("holdout", f"{arm}_s{seed}_800", rows if arm.startswith("v") else reversed(rows))

    def test_conditional_effects_and_same_data_teacher_differences(self):
        levels = dict(vel=2, vh=5, va=9, new=17, v4_mix=4, h4_mix=10, a4_mix=13,
                      n4_mix=15, v4=8, n4=10, vel_mix=7, new_mix=6)
        for arm, value in levels.items():
            for seed, scale in [(681, 1), (682, 3)]:
                self.holdout(arm, seed, [scale * value + i % 11 for i in range(200)])
        report = interactions.build_report(self.root, draws=64)
        expected = {
            "vh-vel": 3, "new-va": 8, "va-vel": 7, "new-vh": 12, LOSS9: 5,
            "h4_mix-v4_mix": 6, "n4_mix-a4_mix": 2, "a4_mix-v4_mix": 9, "n4_mix-h4_mix": 5, LOSS4: -4,
            "new-vel": 15, "n4-v4": 2, REAL: -13, "new_mix-vel_mix": -1, "n4_mix-v4_mix": 11, MIX: 12,
        }
        self.assertEqual(set(interactions.ARMS), set(levels))
        self.assertEqual(report["coverage"]["hps"]["available"], 24)
        self.assertEqual(report["coverage"]["clip"]["missing"], [])
        self.assertEqual(report["original_primary"], "new-vel")
        self.assertIsNone(report["primary"])
        for metric, factor in (("clip", 1), ("hps", -1 / 1024)):
            rows = report["metrics"][metric]["contrasts"]
            self.assertEqual(set(rows), set(expected))
            for name, diff in expected.items():
                with self.subTest(metric=metric, name=name):
                    row = rows[name]
                    self.assertEqual(row["role"], "exploratory")
                    for scale, result in enumerate((row["by_seed"]["681"], row["mean"], row["by_seed"]["682"]), 1):
                        value = scale * diff * factor
                        self.assertEqual(result["macro"], value)
                        self.assertEqual(result["ci95"], [value, value])

    def test_geneval_binds_images_arms_teachers_and_training_seeds(self):
        # Opposite winners in a two-prompt category. The first image has the
        # same gain in vh and new. Only the second image contributes to the interaction.
        for seed, winner in ((681, 0), (682, 1)):
            for arm in ("vel", "vh", "va", "new", "v4", "n4"):
                rows = []
                for i in range(553):
                    for j in range(2):
                        shared = arm in ("vh", "new", "n4") and (i, j) == (0, 0)
                        gain = arm in ("new", "n4") and (i, j) == (winner, 1)
                        rows.append(dict(tag="small" if i < 2 else f"t{i % 5}", prompt=f"text {i}",
                                         filename=f"{i:05}/samples/{j:04}.png", correct=shared or gain))
                self.write("geneval_2", f"{arm}_s{seed}_800", reversed(rows) if arm == "new" else rows)
        report = interactions.build_report(self.root, draws=1024)
        rows = report["metrics"]["geneval"]["contrasts"]
        self.assertEqual(report["coverage"]["geneval"]["generation_seeds"], [42, 43])
        for seed in ("681", "682"):
            self.assertAlmostEqual(rows[LOSS9]["by_seed"][seed]["macro"], 1 / 24)
            np.testing.assert_allclose(rows[LOSS9]["by_seed"][seed]["ci95"], [0, 1 / 12])
        self.assertAlmostEqual(rows[LOSS9]["mean"]["macro"], 1 / 24)
        np.testing.assert_allclose(rows[LOSS9]["mean"]["ci95"], [1 / 24] * 2)
        # The joint gains vary by prompt, yet their paired teacher difference is exactly zero.
        lo, hi = rows["new-vel"]["mean"]["ci95"]
        self.assertLess(lo, hi)
        self.assertEqual(rows[REAL]["mean"]["ci95"], [0, 0])
        self.assertIsNone(rows[MIX]["mean"])
        self.assertEqual(len(report["summary"]), 2)
        self.assertIn("9B 真实", report["summary"][0])
        self.assertIn("超加性迹象", report["summary"][0])
        self.assertIn("教师间差异未定", report["summary"][1])

    def test_mixed_teacher_interval_from_shared_prompt_draws(self):
        effects = []
        for seed, sign in ((681, 1), (682, -1)):
            i = np.arange(200)
            baseline = i % 17
            common = (i % 7) * sign
            effect = (i % 5) + sign * (i % 13)
            effects.append(effect)
            for arm, scores in (("vel_mix", baseline), ("new_mix", baseline + common),
                                ("v4_mix", 2 * baseline), ("n4_mix", 2 * baseline + common + effect)):
                self.holdout(arm, seed, scores.tolist())
        draws = 1027
        report = interactions.build_report(self.root, draws=draws)
        row = report["metrics"]["clip"]["contrasts"][MIX]
        idx = np.random.default_rng(7241).integers(0, 200, (draws, 200))
        for result, values in zip((row["by_seed"]["681"], row["by_seed"]["682"], row["mean"]),
                                  (*effects, np.mean(effects, axis=0))):
            self.assertAlmostEqual(result["macro"], values.mean())
            np.testing.assert_allclose(result["ci95"], np.quantile(values[idx].mean(axis=1), [0.025, 0.975]))

    def test_mismatched_prompts_across_teachers_are_rejected(self):
        for arm in ("vel", "new", "n4", "v4"):
            self.holdout(arm, 681, [0] * 200)
        for arm in ("v4", "n4"):
            path = self.root / "holdout" / f"{arm}_s681_800" / "aux.jsonl"
            path.write_text(path.read_text().replace('"text 0"', '"other"'))
        with self.assertRaisesRegex(ValueError, "unpaired"):
            interactions.build_report(self.root, draws=16)

    def test_partial_cli_keeps_context_and_never_fills_in_missing_seed(self):
        for arm in ("v4_mix", "h4_mix", "a4_mix", "n4_mix"):
            self.holdout(arm, 681, [0] * 200)
            if arm != "a4_mix":
                self.holdout(arm, 682, [0] * 200)
        for folder, run in (("holdout", "a4_mix_s682_2400"), ("holdout", "a4_mix_s685_800"),
                            ("geneval_4", "a4_mix_s682_800")):
            self.write(folder, run, [])
        args = ["--root", str(self.root), "--draws", "32"]
        with redirect_stdout(io.StringIO()):
            interactions.main(args)
        out = self.root / "interactions"
        report = json.loads((out / "interactions.json").read_text())
        self.assertEqual((report["steps"], report["seeds"], report["samples"]), (800, [681, 682], 2))
        row = report["metrics"]["hps"]["contrasts"][LOSS4]
        self.assertEqual(list(row["by_seed"]), ["681"])
        self.assertIsNone(row["mean"])
        self.assertEqual(report["summary"], [])
        text = (out / "interactions.md").read_text()
        for label in (LOSS9, LOSS4, REAL, MIX, "9B 真实", "4B 混合", "事后", "多重比较", "复用",
                      "固定训练种子", "不做因果推断", "不能证明", "配对不全", "a4_mix_s682_800"):
            self.assertIn(label, text)
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                interactions.main(args)
            with self.assertRaises(SystemExit):
                interactions.main(args + ["--out", str(self.root / "holdout" / "out")])
        self.assertEqual((out / "interactions.md").read_text(), text)

    def test_interval_decisions_use_unrounded_direct_contrast(self):
        near = dict(macro=-0.00048, ci95=[-0.00102, -0.00000337])
        self.assertIn("-0.00000337", interactions._cell(near, "hps"))
        self.assertEqual(interactions._reading(near, "loss"), "次加性迹象")
        self.assertIn("不足", interactions._reading(dict(ci95=[-0.1, 0.0]), "loss"))
        self.assertIn("未定", interactions._reading(dict(ci95=[-0.1, 0.2]), "teacher"))


if __name__ == "__main__":
    unittest.main()
