"""Synthetic CPU checks for the Stage 7 attention replication."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_attention_stats as attention  # noqa: E402


def geneval(run, samples=4):
    return [dict(filename=f"geneval_{samples}/{run}/{i:05}/samples/{j:04}.png",
                 tag="small" if i < 2 else f"t{i % 5}", prompt=f"prompt {i}",
                 seed=42 + j, batch_index=i % 4, correct=False)
            for i in range(553) for j in range(samples)]


def holdout(run, level):
    return [dict(prompt_id=f"holdout-{i:03}", prompt=f"caption {i}", seed=42, batch_index=i % 4,
                 image_path=f"holdout/{run}/{i:05}/samples/0000.png",
                 hps=0.25 - level / 512, clip=20 + level) for i in range(200)]


class AttentionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, run, rows, samples=None):
        folder, filename = (f"geneval_{samples}", "results.jsonl") if samples else ("holdout", "aux.jsonl")
        path = self.root / folder / run / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_splits_bind_generations_and_training_seeds_before_resampling(self):
        for seed, winner in ((685, 0), (686, 1)):
            for arm in ("v4_mix", "a4_mix"):
                run = f"{arm}_s{seed}_800"
                rows = geneval(run)
                for k, row in enumerate(rows):
                    # Opposite effects in the two halves cancel within each prompt.
                    # The two training seeds select complementary prompts in "small".
                    if k // 4 == winner:
                        row["correct"] = (row["seed"] < 44) == (arm == "a4_mix")
                    if row["tag"] == "t0" and arm == "a4_mix" and row["seed"] == 43:
                        row["correct"] = True
                    del row["seed"]  # Real GenEval files encode generation in the filename.
                self.write(run, reversed(rows) if arm == "a4_mix" else rows, 4)
                self.write(run, [], 2)  # Never use a separate two-image evaluation for these seeds.
        report = attention.build_report(self.root, draws=512)
        self.assertEqual((report["steps"], report["seeds"], report["samples"]), (800, [685, 686], 4))
        self.assertEqual(report["primary"], "a4_mix-v4_mix")
        for key, seeds, delta, bounds in (
            ("geneval", [42, 43, 44, 45], 0.25, [0.25, 0.25]),
            ("geneval_42_43", [42, 43], 1, [0.5, 1.5]),
            ("geneval_44_45", [44, 45], -0.5, [-1, 0]),
        ):
            with self.subTest(key=key):
                coverage = report["coverage"][key]
                self.assertEqual(coverage["source"], "geneval_4")
                self.assertEqual(coverage["generation_seeds"], seeds)
                self.assertEqual(coverage["available"], 4)
                row = report["metrics"][key]["contrasts"]["a4_mix-v4_mix"]
                self.assertEqual(row["role"], "primary" if key == "geneval" else "exploratory")
                for seed in ("685", "686"):
                    self.assertAlmostEqual(row["by_seed"][seed]["macro"], delta / 6)
                    np.testing.assert_allclose(row["by_seed"][seed]["ci95"], np.array(bounds) / 6)
                self.assertAlmostEqual(row["mean"]["macro"], delta / 6)
                np.testing.assert_allclose(row["mean"]["ci95"], [delta / 6] * 2)

    def test_historical_and_partial_new_runs_stay_separate(self):
        for seed in (681, 682):
            for arm in ("a4_mix", "v4_mix"):
                run = f"{arm}_s{seed}_800"
                rows = geneval(run, 2)
                for row in rows:
                    row["correct"] = arm == "v4_mix"
                self.write(run, rows, 2)
                self.write(run, holdout(run, 1 if arm == "a4_mix" else 4))
        for run in ("v4_mix_s685_800", "a4_mix_s685_800", "a4_mix_s686_800"):
            self.write(run, geneval(run), 4)
        self.write("v4_mix_s686_2400", [], 4)
        self.write("v4_mix_s686_800", [], 2)
        for run in ("v4_mix_s686_800", "a4_mix_s685_800"):
            self.write(run, holdout(run, 2))
        report = attention.build_report(self.root, draws=16)
        old = report["historical"]
        self.assertEqual((old["seeds"], old["samples"]), ([681, 682], 2))
        self.assertEqual(old["metrics"]["geneval"]["contrasts"][attention.PRIMARY]["mean"]["macro"], -1)
        self.assertEqual(old["metrics"]["clip"]["contrasts"][attention.PRIMARY]["mean"]["macro"], -3)
        self.assertEqual(report["missing"].count("geneval_4/v4_mix_s686_800/results.jsonl"), 1)
        for key, data in report["metrics"].items():
            pair = data["contrasts"][attention.PRIMARY]
            self.assertEqual(list(pair["by_seed"]), ["685"] if key.startswith("geneval") else [])
            self.assertIsNone(pair["mean"])
            self.assertIsNone(data["arms"]["v4_mix"]["mean"])

    def test_optional_n4_and_holdout_are_paired_with_the_new_seeds(self):
        for seed, scale in ((685, 1), (686, 2)):
            for arm, level in (("v4_mix", 1), ("a4_mix", 5), ("n4_mix", 3)):
                run = f"{arm}_s{seed}_800"
                self.write(run, reversed(holdout(run, level * scale)))
                rows = geneval(run)
                for row in rows:
                    row["correct"] = arm == "n4_mix" and row["seed"] == 45
                self.write(run, rows, 4)
        default = attention.build_report(self.root, draws=16)
        report = attention.build_report(self.root, include_n4=True, draws=16)
        for key, data in report["metrics"].items():
            self.assertEqual(list(default["metrics"][key]["contrasts"]), [attention.PRIMARY])
            self.assertEqual(data["contrasts"][attention.PRIMARY],
                             default["metrics"][key]["contrasts"][attention.PRIMARY])
        for pair, delta in (("a4_mix-v4_mix", 4), ("n4_mix-a4_mix", -2), ("n4_mix-v4_mix", 2)):
            clip = report["metrics"]["clip"]["contrasts"][pair]
            self.assertEqual(clip["by_seed"]["685"]["macro"], delta)
            self.assertEqual(clip["by_seed"]["686"]["macro"], 2 * delta)
            self.assertEqual(clip["mean"]["ci95"], [1.5 * delta] * 2)
            hps = report["metrics"]["hps"]["contrasts"][pair]
            self.assertEqual(hps["mean"]["macro"], -1.5 * delta / 512)
        for key, value in (("geneval", 0.25), ("geneval_42_43", 0), ("geneval_44_45", 0.5)):
            pair = report["metrics"][key]["contrasts"]["n4_mix-a4_mix"]
            self.assertEqual(pair["role"], "exploratory")
            self.assertEqual(pair["mean"]["macro"], value)
        self.assertEqual(report["coverage"]["hps"]["prompts"], 200)
        self.assertEqual(report["coverage"]["clip"]["available"], 6)

    def test_incomplete_or_mismatched_four_image_input_is_rejected_before_splitting(self):
        base, run = "v4_mix_s685_800", "a4_mix_s685_800"
        self.write(base, geneval(base), 4)
        rows = geneval(run)
        for bad in ([r for r in rows if r["seed"] < 44], rows[:-1], rows[:-1] + [rows[-2]],
                    rows[:-1] + [dict(rows[-1], seed=42)], rows[:-1] + [dict(rows[-1], batch_index=3)],
                    [dict(r, prompt="wrong") if r["prompt"] == "prompt 1" else r for r in rows],
                    geneval("a4_mix_s686_800")):
            self.write(run, bad, 4)
            with self.assertRaisesRegex(ValueError, run):
                attention.build_report(self.root, draws=4)
        self.write(run, rows, 4)
        self.write(run, holdout(run, 1)[:-1])
        with self.assertRaisesRegex(ValueError, "aux.jsonl"):
            attention.build_report(self.root, draws=4)

    def test_cli_round_trip_and_read_only_sources(self):
        run = "a4_mix_s685_800"
        source = self.write(run, geneval(run), 4)
        before = source.read_bytes(), source.stat().st_mtime_ns
        out = self.root / "tables"
        args = ["--root", str(self.root), "--draws", "8", "--include-n4", "--out"]
        with redirect_stdout(io.StringIO()):
            attention.main([*args, str(out)])
        report = json.loads((out / "attention_800.json").read_text())
        text = (out / "attention_800.md").read_text()
        self.assertEqual(attention.markdown(report), text)
        for label in ("a4_mix-v4_mix", "n4_mix-a4_mix", "GenEval 42、43", "GenEval 44、45",
                      "685 [95% CI]", "681 [95% CI]", "双种子均值", "缺失文件"):
            self.assertIn(label, text)
        for dest in (out, source.parent):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                attention.main([*args, str(dest)])
        self.assertEqual((source.read_bytes(), source.stat().st_mtime_ns), before)
        self.assertEqual(list(source.parent.iterdir()), [source])
        self.assertFalse((self.root / "geneval_2").exists())


if __name__ == "__main__":
    unittest.main()
