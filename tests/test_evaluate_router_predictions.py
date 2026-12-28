"""CPU-only evaluation using synthetic test targets."""

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import evaluate_router_predictions as cli  # noqa: E402
from scripts import train_router  # noqa: E402


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def scores(objective, seed, values):
    return [dict(prompt_id=f"p{i}", split="test", objective=objective, features="struct", train_seed=seed, score=s)
            for i, s in enumerate(values)]


class EvaluateRouterPredictionsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out = root / "out"
        self.labels = root / "labels.jsonl"
        self.pred = root / "predictions.jsonl"
        self.targets = [dict(prompt_id=f"p{i}", split="test", gap=g, label=int(g > 0))
                        for i, g in enumerate([-1, 0, 0.2, 1])]
        self.rows = scores("bce", 42, [0.1, 0.2, 0.5, 0.9])
        write_jsonl(self.labels, reversed(self.targets))
        write_jsonl(self.pred, self.rows)

    def run_cli(self):
        cli.main(["--predictions", str(self.pred), "--labels", str(self.labels), "--out", str(self.out)])
        return json.loads((self.out / "metrics.json").read_text())

    def test_frozen_training_output_feeds_test_cli(self):
        root = self.out.parent
        test = [dict(r, category="c", prompt=f"test {i}") for i, r in enumerate(self.targets)]
        dev = [dict(prompt_id=f"d{i}", category="c", prompt=f"sample {i}", split=split,
                    gap=(-1) ** i * 0.2, label=int(i % 2 == 0))
               for i, split in enumerate(("train", "train", "dev", "dev", "calib"))]
        prompts = [{k: row[k] for k in ("prompt_id", "category", "prompt", "split")} for row in test + dev]
        write_jsonl(root / "prompts.jsonl", prompts)
        write_jsonl(root / "development.jsonl", dev)
        run = root / "training"
        embeddings = torch.arange(len(prompts) * 3, dtype=torch.float32).view(-1, 3)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with mock.patch.object(train_router, "pooled_embeddings", return_value=embeddings) as encode, \
                mock.patch("ecflux.router.train.logger.info"):
            train_router.main(["--config", str(ROOT / "configs/router.yaml"), "--out", str(run),
                               "--prompts", str(root / "prompts.jsonl"), "--labels", str(root / "development.jsonl"),
                               "--set", "device=cpu", "router.epochs=1", "router.hidden=4",
                               f"paths.student_pipeline={root}/fake"])
            encode.assert_called_once()
        self.pred = run / "predictions.jsonl"
        report = self.run_cli()
        manifest = json.loads((run / "manifest.json").read_text())
        self.assertEqual(report["predictions_sha256"], manifest["predictions_sha256"])
        self.assertEqual(len(report["models"]), 19)
        self.assertTrue(all(row["n_prompts"] == 4 for row in report["models"]))
        self.assertEqual(len(report["seed_summary"]), 6)
        self.assertTrue(all(row["train_seeds"] == [42, 43, 44] for row in report["seed_summary"]))

    def test_alignment_thresholds_rank_correlation_and_seed_aggregation(self):
        rows = [
            *self.rows,
            dict(self.rows[0], split="calib", prompt_id="other", score=0.8),
            *scores("bce", 43, [0.9, 0.6, 0.2, 0.1]),
            *scores("bce", 44, [0.5] * 4),
            *scores("regression", 42, [-2, -0.1, 0.0, 3]),
            *scores("rule", 0, [0.25, 0.25, 0.75, 0.75]),
        ]
        write_jsonl(self.pred, rows[::2] + rows[1::2])
        report = self.run_cli()
        self.assertEqual(report["n_prompts"], 4)
        self.assertEqual(report["n_positive"], 2)
        best, worst, tied, regression, rule = report["models"]
        self.assertEqual(best["threshold"], 0.5)
        self.assertEqual(regression["threshold"], 0.0)
        for key in cli.METRICS:
            self.assertEqual(best[key], 1)
            self.assertEqual(regression[key], 1)
        self.assertEqual(worst["accuracy"], 0)
        self.assertEqual(worst["spearman"], -1)
        self.assertEqual(tied["auroc"], 0.5)
        self.assertEqual(tied["precision"], 0.5)
        self.assertAlmostEqual(tied["f1"], 2 / 3)
        self.assertIsNone(tied["spearman"])
        self.assertAlmostEqual(rule["spearman"], 2 / math.sqrt(5))
        self.assertIn("heuristic", rule["note"])
        self.assertEqual(rule["threshold"], 0.5)
        bce, reg = report["seed_summary"]
        self.assertEqual(bce["train_seeds"], [42, 43, 44])
        self.assertEqual(bce["accuracy_mean"], 0.5)
        self.assertEqual(bce["accuracy_std"], 0.5)
        self.assertEqual(bce["spearman_n"], 2)
        self.assertAlmostEqual(bce["spearman_std"], math.sqrt(2))
        self.assertIsNone(reg["accuracy_std"])
        with (self.out / "metrics.csv").open() as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 5)
        self.assertEqual(records[2]["spearman"], "")
        self.assertEqual(records[-1]["note"], rule["note"])
        with (self.out / "seed_summary.csv").open() as stream:
            summary = list(csv.DictReader(stream))
        self.assertEqual(len(summary), 2)
        self.assertEqual(float(summary[0]["accuracy_std"]), bce["accuracy_std"])

    def test_single_class_constant_gap_and_rule_only(self):
        write_jsonl(self.labels, [dict(r, label=0, gap=0) for r in self.targets])
        write_jsonl(self.pred, scores("rule", 0, [0.1, 0.2, 0.3, 0.4]))
        report = self.run_cli()
        self.assertIsNone(report["models"][0]["auroc"])
        self.assertIsNone(report["models"][0]["spearman"])
        self.assertEqual(report["seed_summary"], [])
        self.assertNotIn("NaN", (self.out / "metrics.json").read_text())

    def test_reject_invalid_labels(self):
        first, *rest = self.targets
        cases = [
            ("test-only", [dict(first, split="dev"), *rest]),
            ("duplicate", [first, *self.targets]),
            ("binary", [dict(first, label=2), *rest]),
            ("finite", [dict(first, gap=float("inf")), *rest]),
            ("no test labels", []),
        ]
        for error, labels in cases:
            write_jsonl(self.labels, labels)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                cli.evaluate(self.pred, self.labels)

    def test_reject_invalid_or_incomplete_predictions_per_model(self):
        first, *rest = self.rows
        cases = [
            ("duplicate", [first, *self.rows]),
            ("unexpected", [dict(first, prompt_id="extra"), *rest]),
            ("missing", [*self.rows, dict(first, train_seed=43)]),
            ("split mismatch", [dict(first, split="train"), *rest]),
            ("outside", [dict(first, score=-0.2), *rest]),
            ("finite", [dict(first, score=float("nan")), *rest]),
            ("objective", [dict(first, objective="rule"), *rest]),
        ]
        for error, rows in cases:
            write_jsonl(self.pred, rows)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                cli.evaluate(self.pred, self.labels)


if __name__ == "__main__":
    unittest.main()
