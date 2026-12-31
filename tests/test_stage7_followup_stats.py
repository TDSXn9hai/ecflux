"""CPU-only follow-up protocol, pairing and output checks."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_factorial as factorial, stage7_followup_stats as followup  # noqa: E402


def geneval(run, samples=4):
    return [dict(filename=f"geneval_{samples}/{run}/{i:05}/samples/{j:04}.png",
                 tag="small" if i < 2 else f"t{i % 5}", prompt=f"prompt {i}",
                 correct=False, seed=42 + j, batch_index=i % 4)
            for i in range(553) for j in range(samples)]


def holdout(run, score):
    return [dict(prompt_id=f"holdout-{i:03}", prompt=f"caption {i}", seed=42, batch_index=i % 4,
                 image_path=f"holdout/{run}/{i:05}/samples/0000.png", clip=score, hps=0.25 - score / 512)
            for i in range(200)]


class FollowupTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, run, rows, samples=None):
        folder, file = (f"geneval_{samples}", "results.jsonl") if samples else ("holdout", "aux.jsonl")
        path = self.root / folder / run / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_fixed_plans_and_default_protocol_are_independent(self):
        mix = ["v4_mix", "n4_mix", "rf_mix"]
        for name, steps, seeds, samples, arms in (
            ("long", 2400, [683, 684], 4, mix),
            ("ablation", 800, [681, 682], 2, mix + ["h4_mix", "a4_mix", "rv4_mix", "rn4_mix"]),
            ("capacity", 800, [681, 682], 4, ["capp_mix", "capd_mix", "capf_mix", "capp31_mix"]),
            ("extension", 2400, [683, 684], 4, mix + ["rv4_mix", "rn4_mix", "capp_mix", "capp31_mix"]),
        ):
            with self.subTest(plan=name):
                report = followup.build_report(name, self.root)
                self.assertEqual((report["steps"], report["seeds"], report["samples"]), (steps, seeds, samples))
                self.assertEqual((report["draws"], report["bootstrap_seed"]), (10000, 7241))
                primary = "n4_mix-v4_mix" if name == "long" else None
                self.assertEqual(report["primary"], primary)
                self.assertEqual(len(report["missing"]), 4 * len(arms))
                for metric, data in report["metrics"].items():
                    self.assertEqual(list(data["arms"]), arms)
                    self.assertEqual(report["coverage"][metric]["expected"], len(arms) * 2)
                    for pair, row in data["contrasts"].items():
                        self.assertEqual(row["role"], "primary" if pair == primary else "exploratory")
                        self.assertEqual(row["by_seed"], {})
                        self.assertIsNone(row["mean"])
                text = followup.markdown(report)
                self.assertEqual("主对照" in text, primary is not None)
                self.assertNotIn("new-vel", text)
                self.assertNotIn("差分之差", text)
        original = factorial.build_report(self.root)
        self.assertEqual(original["primary"], "new-vel")
        self.assertEqual(original["coverage"]["geneval"]["expected"], 26)
        self.assertIn("差分之差", factorial.markdown(original))

    def test_long_paired_bootstrap_binds_generations_and_training_seeds(self):
        for seed, winner in ((683, 0), (684, 1)):
            base, new = f"v4_mix_s{seed}_2400", f"n4_mix_s{seed}_2400"
            self.write(base, geneval(base), 4)
            rows = geneval(new)
            # The small stratum has complementary winners. Only generation 45 succeeds in t0.
            for k, row in enumerate(rows):
                row["correct"] = k // 4 == winner or (row["tag"] == "t0" and row["seed"] == 45)
            self.write(new, reversed(rows), 4)
        report = followup.build_report("long", self.root, draws=512)
        self.assertEqual(report["coverage"]["geneval"]["generation_seeds"], [42, 43, 44, 45])
        result = report["metrics"]["geneval"]["contrasts"]["n4_mix-v4_mix"]
        for seed in ("683", "684"):
            self.assertAlmostEqual(result["by_seed"][seed]["macro"], 0.75 / 6)
            np.testing.assert_allclose(result["by_seed"][seed]["ci95"], [0.25 / 6, 1.25 / 6])
        self.assertEqual(result["mean"]["categories"]["small"], 0.5)
        np.testing.assert_allclose(result["mean"]["ci95"], [0.75 / 6] * 2)
        self.assertIn("主对照 `n4_mix-v4_mix`", followup.markdown(report))

    def test_partial_long_cannot_borrow_other_seeds_steps_samples_or_metrics(self):
        for run in ("v4_mix_s683_2400", "n4_mix_s683_2400", "n4_mix_s684_2400"):
            self.write(run, geneval(run), 4)
        for run, samples in (("v4_mix_s684_2400", 2), ("v4_mix_s684_800", 4), ("v4_mix_s681_2400", 4)):
            self.write(run, [], samples)
        for run in ("v4_mix_s684_2400", "n4_mix_s683_2400"):
            self.write(run, holdout(run, 5))
        report = followup.build_report("long", self.root, draws=16)
        self.assertIn("geneval_4/v4_mix_s684_2400/results.jsonl", report["missing"])
        for metric, data in report["metrics"].items():
            pair = data["contrasts"]["n4_mix-v4_mix"]
            self.assertEqual(list(pair["by_seed"]), ["683"] if metric == "geneval" else [])
            self.assertIsNone(pair["mean"])
            self.assertIsNone(data["arms"]["v4_mix"]["mean"])
        text = followup.markdown(report)
        self.assertIn("| `GenEval` | +0.00000 [0.00000, 0.00000] | 缺 | 缺 |", text)
        self.assertNotIn("对应的 HPS 降幅", text)

    def test_extension_reuses_long_scores_and_has_only_six_exploratory_contrasts(self):
        levels = dict(v4=1, n4=6, rf=9, rv4=5, rn4=8, capp=2, capp31=6)
        for arm, level in levels.items():
            for seed, scale in ((683, 1), (684, 2)):
                run = f"{arm}_mix_s{seed}_2400"
                self.write(run, reversed(holdout(run, level * scale)))
        long = followup.build_report("long", self.root, draws=32)
        report = followup.build_report("extension", self.root, draws=32)
        expected = {"rn4_mix-rv4_mix": 3, "rn4_mix-n4_mix": 2, "rv4_mix-v4_mix": 4,
                    "rn4_mix-rf_mix": -1, "rv4_mix-rf_mix": -4, "capp31_mix-capp_mix": 4}
        for metric, data in report["metrics"].items():
            self.assertEqual(list(data["contrasts"]), list(expected))
            for arm, row in long["metrics"][metric]["arms"].items():
                self.assertEqual(data["arms"][arm], row)
        for pair, delta in expected.items():
            with self.subTest(pair=pair):
                clip = report["metrics"]["clip"]["contrasts"][pair]
                self.assertEqual(clip["role"], "exploratory")
                self.assertEqual(clip["by_seed"]["683"]["macro"], delta)
                self.assertEqual(clip["by_seed"]["684"]["macro"], delta * 2)
                self.assertEqual(clip["mean"]["ci95"], [delta * 1.5] * 2)
                hps = report["metrics"]["hps"]["contrasts"][pair]
                self.assertEqual(hps["mean"]["macro"], -delta * 1.5 / 512)

    def test_extension_does_not_fill_missing_pairs_from_other_runs(self):
        for run in ("rn4_mix_s683_2400", "rv4_mix_s683_2400", "rv4_mix_s684_2400",
                    "capp_mix_s683_2400", "capp31_mix_s684_2400"):
            self.write(run, geneval(run), 4)
        self.write("rn4_mix_s684_2400", [], 2)
        self.write("rn4_mix_s684_800", [], 4)
        self.write("rn4_mix_s681_2400", [], 4)
        report = followup.build_report("extension", self.root, draws=16)
        self.assertEqual(report["coverage"]["geneval"]["available"], 5)
        self.assertIn("geneval_4/rn4_mix_s684_2400/results.jsonl", report["missing"])
        pairs = report["metrics"]["geneval"]["contrasts"]
        self.assertEqual(list(pairs["rn4_mix-rv4_mix"]["by_seed"]), ["683"])
        self.assertIsNone(pairs["rn4_mix-rv4_mix"]["mean"])
        self.assertEqual(pairs["capp31_mix-capp_mix"]["by_seed"], {})
        self.assertIsNone(pairs["capp31_mix-capp_mix"]["mean"])

    def test_published_file_requires_the_full_paired_grid(self):
        base, new = "v4_mix_s681_800", "h4_mix_s681_800"
        self.write(base, geneval(base, 2), 2)
        rows = geneval(new, 2)
        for bad in (rows[:-1], rows[1:] + [rows[1]], [dict(rows[0], prompt="changed"), *rows[1:]],
                    [dict(rows[0], seed=43), *rows[1:]], [dict(rows[0], batch_index=1), *rows[1:]],
                    geneval("h4_mix_s682_800", 2), geneval("a4_mix_s681_800", 2)):
            self.write(new, bad, 2)
            with self.assertRaisesRegex(ValueError, new):
                followup.build_report("ablation", self.root, draws=4)
        self.write(new, geneval(new, 2), 2)
        self.write(base, holdout(base, 1))
        self.write(new, holdout(base, 2))
        with self.assertRaisesRegex(ValueError, "wrong image path"):
            followup.build_report("ablation", self.root, draws=4)

    def test_exploratory_holdout_contrasts_are_left_minus_right(self):
        levels = dict(v4=1, n4=6, rf=3, h4=2, a4=4, rv4=5, rn4=8, capp=2, capd=3, capf=1, capp31=6)
        for arm, level in levels.items():
            for seed, scale in ((681, 1), (682, 2)):
                run = f"{arm}_mix_s{seed}_800"
                self.write(run, reversed(holdout(run, level * scale)))
        expected = {
            "ablation": {"h4_mix-v4_mix": 1, "a4_mix-v4_mix": 3, "n4_mix-h4_mix": 4, "n4_mix-a4_mix": 2,
                         "rn4_mix-rv4_mix": 3, "rv4_mix-v4_mix": 4, "rn4_mix-n4_mix": 2,
                         "rv4_mix-rf_mix": 2, "rn4_mix-rf_mix": 5, "n4_mix-v4_mix": 5},
            "capacity": {"capd_mix-capp_mix": 1, "capf_mix-capp_mix": -1,
                         "capd_mix-capf_mix": 2, "capp31_mix-capp_mix": 4},
        }
        for plan, pairs in expected.items():
            report = followup.build_report(plan, self.root, draws=32)
            self.assertFalse(report["coverage"]["hps"]["missing"])
            for pair, delta in pairs.items():
                with self.subTest(pair=pair):
                    clip = report["metrics"]["clip"]["contrasts"][pair]
                    self.assertEqual(clip["by_seed"]["681"]["macro"], delta)
                    self.assertEqual(clip["by_seed"]["682"]["macro"], delta * 2)
                    self.assertEqual(clip["mean"]["ci95"], [delta * 1.5] * 2)
                    hps = report["metrics"]["hps"]["contrasts"][pair]
                    self.assertEqual(hps["mean"]["macro"], -delta * 1.5 / 512)

    def test_capacity_reports_recovery_budget_separately(self):
        path = self.root / "pruning/full/s681_m4/D/complete.json"
        path.parent.mkdir(parents=True)
        receipt = dict(arm="D", seed=681, smoke=False, params_final=1010, target_params=1000, tolerance=0.005,
                       target_met=False, attempted_steps=12000, rejected_rounds=1, trained_steps=10000)
        path.write_text(json.dumps(receipt))
        report = followup.build_report("capacity", self.root, draws=16)
        self.assertIsNone(report["pruning"]["capp_mix"])
        self.assertEqual(report["pruning"]["capd_mix"], receipt)
        self.assertIn("| `capd_mix` | 1,010 | 1,000 | 否 | 1 | 10000 / 12000 |", followup.markdown(report))
        self.assertIsNone(report["metrics"]["geneval"]["arms"]["capd_mix"]["mean"])
        for bad in (dict(seed=682), dict(arm="P"), dict(trained_steps=12000), dict(target_met=True)):
            path.write_text(json.dumps(receipt | bad))
            with self.assertRaisesRegex(ValueError, "D/complete.json"):
                followup.build_report("capacity", self.root, draws=4)
        # The extension must not read the unrelated, invalid D receipt.
        extension = followup.build_report("extension", self.root, draws=4)
        self.assertEqual(extension["pruning"], {"capp_mix": None, "capp31_mix": None})

    def test_extension_cli_is_opt_in_and_coexists_with_all(self):
        args = ["--root", str(self.root), "--draws", "8"]
        stem = self.root / "followup_extension_2400"
        with redirect_stdout(io.StringIO()):
            followup.main([*args, "--plan", "extension"])
            self.assertEqual(set(self.root.iterdir()), {stem.with_suffix(".md"), stem.with_suffix(".json")})
            report = json.loads(stem.with_suffix(".json").read_text())
            self.assertEqual(report["plan"], "extension")
            self.assertEqual(stem.with_suffix(".md").read_text(), followup.markdown(report))
            followup.main([*args, "--plan", "all"])
        self.assertEqual(len(list(self.root.iterdir())), 8)
        self.assertEqual(json.loads(stem.with_suffix(".json").read_text()), report)

    def test_cli_writes_distinct_files_and_never_overwrites_existing_results(self):
        original = self.root / "factorial_800.json"
        original.write_text("untouched")
        args = ["--root", str(self.root), "--draws", "8"]
        with redirect_stdout(io.StringIO()):
            followup.main(args)
        self.assertEqual(original.read_text(), "untouched")
        self.assertFalse(list(self.root.glob("followup_extension_*")))
        for name, steps in (("long", 2400), ("ablation", 800), ("capacity", 800)):
            stem = self.root / f"followup_{name}_{steps}"
            report = json.loads(stem.with_suffix(".json").read_text())
            self.assertEqual(report["plan"], name)
            self.assertEqual(stem.with_suffix(".md").read_text(), followup.markdown(report))
        out = self.root / "draft"
        out.mkdir()
        previous = out / "followup_capacity_800.json"
        previous.write_text("previous")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            followup.main([*args, "--out", str(out)])
        self.assertEqual(list(out.iterdir()), [previous])
        self.assertEqual(previous.read_text(), "previous")
        with redirect_stdout(io.StringIO()):
            followup.main([*args, "--plan", "long", "--out", str(out)])
        self.assertTrue((out / "followup_long_2400.md").exists())
        self.assertFalse((out / "followup_ablation_800.md").exists())


if __name__ == "__main__":
    unittest.main()
