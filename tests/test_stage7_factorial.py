"""Synthetic CPU checks for the paired Stage 7 paper tables."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_factorial as factorial  # noqa: E402


def geneval(samples=2):
    return [dict(tag="small" if i < 2 else f"t{i % 5}", prompt=f"text {i}",
                 filename=f"{i:05}/samples/{j:04}.png", correct=False)
            for i in range(553) for j in range(samples)]


def holdout(hps=0.25, clip=20):
    return [dict(prompt_id=f"holdout-{i:03}", prompt=f"text {i}", hps=hps, clip=clip) for i in range(200)]


class FactorialTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, rows, samples=None):
        folder, file = (f"geneval_{samples}", "results.jsonl") if samples else ("holdout", "aux.jsonl")
        path = self.root / folder / name / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_stratified_prompt_ci_binds_both_kinds_of_seeds(self):
        for s, winner in [(681, 0), (682, 1)]:
            rows = geneval()
            self.write(f"vel_s{s}_800", rows, 2)
            # A two-prompt stratum has opposite winners across training seeds.
            # In t0 only the first generation succeeds, for every prompt.
            for k, row in enumerate(rows):
                row["correct"] = k // 2 == winner or (row["tag"] == "t0" and k % 2 == 0)
            self.write(f"new_s{s}_800", reversed(rows), 2)
        report = factorial.build_report(self.root, draws=512)
        result = report["metrics"]["geneval"]["contrasts"]["new-vel"]
        self.assertEqual(report["coverage"]["geneval"]["categories"]["small"], 2)
        for seed in ("681", "682"):
            self.assertAlmostEqual(result["by_seed"][seed]["macro"], 1 / 6)
            np.testing.assert_allclose(result["by_seed"][seed]["ci95"], [0.5 / 6, 1.5 / 6])
        self.assertAlmostEqual(result["mean"]["macro"], 1 / 6)
        np.testing.assert_allclose(result["mean"]["ci95"], [1 / 6, 1 / 6])
        self.assertIsNone(report["metrics"]["hps"]["contrasts"]["new-vel"]["mean"])

    def test_holdout_plan_and_interactions(self):
        levels = dict(rf=1, vel=2, new=4, legacy=3, vh=5, va=6, v4=7, n4=9,
                      rf_mix=4, vel_mix=6, new_mix=11, v4_mix=9, n4_mix=10)
        for arm, level in levels.items():
            for seed, scale in [(681, 1), (682, 2)]:
                self.write(f"{arm}_s{seed}_800", holdout(0.25 - level * scale / 512, 20 + level * scale))
        report = factorial.build_report(self.root, draws=32)
        self.assertEqual(report["coverage"]["clip"]["missing"], [])
        self.assertEqual(report["coverage"]["hps"]["available"], 26)
        hps = report["metrics"]["hps"]["contrasts"]
        self.assertEqual([k for k, v in hps.items() if v["role"] == "primary"], ["new-vel"])
        clip = report["metrics"]["clip"]["contrasts"]
        for name, diff in {"new-vel": 2, "new-legacy": 1, "new-vh": -1, "new-va": -2, "n4-new": 5,
                           "v4-vel": 5, "v4_mix-vel_mix": 3, "n4_mix-new_mix": -1, "n4_mix-n4": 1,
                           "rf_mix-rf": 3, "new_mix-rf_mix": 7, "(new_mix-vel_mix)-(new-vel)": 3,
                           "(n4_mix-v4_mix)-(n4-v4)": -1}.items():
            with self.subTest(name=name):
                self.assertEqual(clip[name]["by_seed"]["681"]["macro"], diff)
                self.assertEqual(clip[name]["by_seed"]["682"]["macro"], diff * 2)
                self.assertEqual(clip[name]["mean"]["ci95"], [diff * 1.5] * 2)
                self.assertEqual(hps[name]["mean"]["macro"], -diff * 1.5 / 512)
        self.assertIn("HPS 降幅超过 0.003", factorial.markdown(report))

    def test_partial_cli_isolates_steps_samples_and_training_seeds(self):
        self.write("vel_s71_1600", geneval(4), 4)
        self.write("new_s71_1600", geneval(4), 4)
        self.write("new_s72_1600", geneval(4), 4)
        self.write("vel_s72_800", [], 4)
        self.write("vel_s72_1600", [], 2)
        self.write("new_s71_1600", holdout())
        self.write("vel_s72_1600", holdout())
        out = self.root / "tables" / "draft.md"
        with redirect_stdout(io.StringIO()):
            factorial.main(["--root", str(self.root), "--steps", "1600", "--seeds", "71", "72",
                            "--samples", "4", "--draws", "32", "--out", str(out)])
        report = json.loads(out.with_suffix(".json").read_text())
        self.assertIn("geneval_4/vel_s72_1600/results.jsonl", report["missing"])
        self.assertEqual(report["coverage"]["geneval"]["generation_seeds"], [42, 43, 44, 45])
        result = report["metrics"]["geneval"]["contrasts"]["new-vel"]
        self.assertEqual(list(result["by_seed"]), ["71"])
        self.assertIsNone(result["mean"])
        self.assertEqual(report["metrics"]["clip"]["contrasts"]["new-vel"]["by_seed"], {})
        text = out.read_text()
        for label in ("主对照 `new-vel`", "探索性对比", "不推断训练方差", "缺失文件", "vel_s72_1600"):
            self.assertIn(label, text)

    def test_explicit_batch_positions_and_hps_boundary(self):
        for arm, score in [("vel", 0.25), ("new", 0.247)]:
            name = f"{arm}_s681_800"
            rows = holdout(score)
            for i, row in enumerate(rows):
                row.update(seed=42, batch_index=i % 4, image_path=f"holdout/{name}/{i:05}/samples/0000.png")
            self.write(name, reversed(rows))
        report = factorial.build_report(self.root, draws=16)
        self.assertIn("HPS 降幅未超过 0.003", factorial.markdown(report))
        for edit in (dict(batch_index=2), dict(image_path="holdout/new_s682_800/00000/samples/0000.png"),
                     dict(image_path="holdout/new_s681_800/00001/samples/0000.png")):
            self.write(name, [dict(rows[0], **edit), *rows[1:]])
            with self.assertRaisesRegex(ValueError, "new_s681_800"):
                factorial.build_report(self.root, draws=4)
        del rows[1]["batch_index"]
        self.write(name, rows)
        with self.assertRaisesRegex(ValueError, "metadata"):
            factorial.build_report(self.root, draws=4)

    def test_geneval_rejects_bad_grid_and_identity(self):
        rows = geneval()
        for bad in (rows[:-1], rows[1:] + [rows[1]], [dict(rows[0], prompt="changed"), *rows[1:]],
                    [dict(rows[0], filename="vel_s682_800/00000/samples/0000.png"), *rows[1:]],
                    [dict(rows[0], filename="geneval_4/vel_s681_800/00000/samples/0000.png"), *rows[1:]],
                    [dict(rows[0], filename="00000/samples/0002.png"), *rows[1:]],
                    [dict(rows[0], filename="00553/samples/0000.png"), *rows[1:]],
                    [dict(rows[0], correct=0.5), *rows[1:]], [dict(r, tag="one") for r in rows]):
            self.write("vel_s681_800", bad, 2)
            with self.assertRaisesRegex(ValueError, "vel_s681_800"):
                factorial.build_report(self.root, draws=4)

    def test_mismatches_across_seeds_or_arms(self):
        self.write("new_s681_800", geneval(), 2)
        rows = geneval()
        rows[0]["tag"] = rows[1]["tag"] = "t0"
        self.write("new_s682_800", rows, 2)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            factorial.build_report(self.root, draws=4)
        self.write("new_s682_800", geneval(), 2)
        self.write("vel_s681_800", holdout())
        rows = holdout()
        rows[0]["prompt"] = "wrong"
        self.write("new_s681_800", rows)
        with self.assertRaisesRegex(ValueError, "unpaired"):
            factorial.build_report(self.root, draws=4)

    def test_incomplete_or_invalid_holdout_is_not_missing(self):
        rows = holdout()
        for bad in ([], rows[:-1], rows[1:] + [rows[1]], [dict(rows[0], prompt_id="other"), *rows[1:]],
                    [dict(rows[0], seed=43), *rows[1:]], [dict(rows[0], clip=float("nan")), *rows[1:]],
                    [dict(rows[0], hps=float("inf")), *rows[1:]], [dict(rows[0], prompt=""), *rows[1:]],
                    [{k: v for k, v in row.items() if k != "clip"} for row in rows]):
            self.write("new_s681_800", bad)
            with self.assertRaisesRegex(ValueError, "new_s681_800"):
                factorial.build_report(self.root, draws=4)

    def test_options(self):
        for options in (dict(seeds=[7]), dict(seeds=[7, 7]), dict(seeds=[1, 2, 3]),
                        dict(steps=0), dict(draws=0), dict(samples=3)):
            with self.assertRaises(ValueError):
                factorial.build_report(self.root, **options)


if __name__ == "__main__":
    unittest.main()
