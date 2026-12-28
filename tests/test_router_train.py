"""CPU tests for the frozen router CLI, embedding cache and legacy training."""

import hashlib
import json
import math
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.collab import EdgeCloudSystem  # noqa: E402
from ecflux.router.features import rule_score  # noqa: E402
from ecflux.router.model import ComplexityRouter  # noqa: E402
from ecflux.router.train import dev_metrics, roc_auc, train_router  # noqa: E402
from scripts import train_router as cli  # noqa: E402


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class FakeEncoder:
    def __init__(self):
        self.calls = []
        self.offloaded = False

    def encode(self, prompts, return_mask):
        assert len(prompts) == 1 and return_mask and not self.offloaded
        self.calls.append(prompts[0])
        n = len(prompts[0])
        return torch.tensor([[[n, 1.0, 0], [1, 0, 2], [999, 999, 999]]]), torch.tensor([[1, 1, 0]])

    def offload(self):
        self.offloaded = True


class RouterTrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "shared" / "emb.pt"
        self.prompts = self.root / "prompts.jsonl"
        self.labels = self.root / "labels.jsonl"
        self.pipeline = self.root / "pipeline"
        (self.pipeline / "tokenizer").mkdir(parents=True)
        (self.pipeline / "tokenizer/vocab.json").write_text("{}")
        splits = ["dev", "test", "train", "train", "calib", "train", "dev", "train"]
        prompts = ["red cup", 'a sign saying "OPEN"', "blue table", "two red cubes left of a box",
                   "cloud", "a small chair", "three cups and a ball", "a lamp"]
        self.rows = [dict(prompt_id=f"p{i}", prompt=p, split=s, category="test-category")
                     for i, (s, p) in enumerate(zip(splits, prompts))]
        gaps = [-0.2, None, -0.9, 0.4, 0.1, -0.4, 0.7, 0.0]
        self.targets = [dict(row, gap=g, label=int(g > 0)) for row, g in zip(self.rows, gaps) if g is not None]
        write_jsonl(self.prompts, self.rows)
        write_jsonl(self.labels, reversed(self.targets))

    def run_cli(self, name, *options):
        out = self.root / name
        args = ["--config", str(ROOT / "configs/router.yaml"), "--out", str(out), "--prompts", str(self.prompts),
                "--emb-cache", str(self.cache), *options]
        if "--cache-only" not in options:
            args += ["--labels", str(self.labels)]
        with mock.patch("sys.stdout"), mock.patch("ecflux.router.train.logger.info"):
            cli.main(args + ["--set", "device=cpu", "router.hidden=8", "router.epochs=3", "router.batch_size=2",
                             f"paths.student_pipeline={self.pipeline}"])
        return out

    def test_all_variants_match_single_request_and_share_cache(self):
        encoder = FakeEncoder()
        with mock.patch("ecflux.flux_utils.TextEncoder", return_value=encoder) as factory:
            cached = self.run_cli("cache", "--cache-only")
            factory.assert_called_once()
        self.assertEqual(encoder.calls, [r["prompt"] for r in self.rows])
        self.assertTrue(encoder.offloaded)
        self.assertFalse((cached / "predictions.jsonl").exists())
        with mock.patch.object(cli, "pooled_embeddings", side_effect=AssertionError), \
                mock.patch.object(cli, "calibrate_threshold", side_effect=AssertionError):
            out = self.run_cli("all")
        manifest = json.loads((out / "manifest.json").read_text())
        self.assertEqual(manifest["embedding_cache"], json.loads((cached / "embedding_cache.json").read_text()))
        self.assertEqual(manifest["split_counts"], {"train": 4, "dev": 2, "calib": 1, "test": 1})
        self.assertEqual(len(manifest["models"]), 18)
        systems = {}
        for metrics in manifest["models"]:
            ckpt = out / metrics["checkpoint"]
            self.assertEqual(metrics["sha256"], hashlib.sha256(ckpt.read_bytes()).hexdigest())
            self.assertEqual(metrics, json.loads(ckpt.with_name("metrics.json").read_text()))
            model = ComplexityRouter.load(ckpt)
            objective = metrics["objective"]
            self.assertEqual(model.extra["objective"], objective)
            self.assertNotIn("tau", model.extra)
            self.assertEqual(model.extra["selection"], metrics["selection"])
            self.assertEqual(metrics["selection"]["split"], "dev")
            self.assertEqual(metrics["selection"]["metric"], "auroc" if objective == "bce" else "mse")
            self.assertIn("f1" if objective == "bce" else "spearman", metrics["dev"])
            key = (objective, metrics["features"], metrics["train_seed"])
            encoder = FakeEncoder() if "emb" in model.features else None
            systems[key] = EdgeCloudSystem(None, None, model, encoder)
        expected = set(product(("bce", "regression"), ("emb", "struct", "emb+struct"), (42, 43, 44)))
        self.assertEqual(set(systems), expected)
        systems["rule", "struct", 0] = EdgeCloudSystem(None, None, rule=True)
        predictions = out / "predictions.jsonl"
        self.assertEqual(manifest["predictions_sha256"], hashlib.sha256(predictions.read_bytes()).hexdigest())
        rows = {r["prompt_id"]: r for r in self.rows}
        seen = set()
        for line in predictions.read_text().splitlines():
            r = json.loads(line)
            self.assertEqual(set(r), {"prompt_id", "split", "objective", "features", "train_seed", "score"})
            row = rows[r["prompt_id"]]
            self.assertEqual(r["split"], row["split"])
            key = (r["objective"], r["features"], r["train_seed"])
            self.assertNotIn((key, r["prompt_id"]), seen)
            seen.add((key, r["prompt_id"]))
            score, _ = systems[key].complexity(row["prompt"])
            self.assertEqual(r["score"], score)
            if key[0] == "bce":
                self.assertTrue(0 <= score <= 1)
            if key[0] == "rule":
                self.assertEqual(score, rule_score(row["prompt"]))
        self.assertEqual(seen, set(product(systems, rows)))

    def test_struct_reproducible_when_calib_labels_and_label_order_change(self):
        with mock.patch.object(cli, "embedding_cache", side_effect=AssertionError):
            first = self.run_cli("first", "--features", "struct")
            for label in self.targets:
                if label["split"] == "calib":
                    label.update(label=0, gap=-99)
            write_jsonl(self.labels, self.targets)
            second = self.run_cli("second", "--features", "struct")
        self.assertFalse(self.cache.exists())
        self.assertEqual((first / "predictions.jsonl").read_bytes(), (second / "predictions.jsonl").read_bytes())
        models = json.loads((first / "manifest.json").read_text())["models"]
        self.assertEqual(len(models), 6)
        self.assertEqual(models, json.loads((second / "manifest.json").read_text())["models"])

    def test_cache_rejects_wrong_inventory_encoder_and_corruption(self):
        with mock.patch.object(cli, "pooled_embeddings", return_value=torch.ones(len(self.rows), 3)):
            self.run_cli("cache", "--cache-only")
        with mock.patch.object(cli, "pooled_embeddings", side_effect=AssertionError):
            write_jsonl(self.prompts, reversed(self.rows))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                self.run_cli("reordered")
            write_jsonl(self.prompts, self.rows)
            vocab = self.pipeline / "tokenizer/vocab.json"
            vocab.write_text("[]")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                self.run_cli("encoder")
            vocab.write_text("{}")
            data = torch.load(self.cache, weights_only=True)
            data["embeddings"][0, 0] = 2
            torch.save(data, self.cache)
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.run_cli("corrupt")
            torch.save(data["embeddings"], self.cache)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                self.run_cli("unverified")

    def test_invalid_frozen_labels_rejected_before_encoding(self):
        first, *others = self.targets
        cases = [
            ("missing labels", others),
            ("duplicate", [first, *self.targets]),
            ("test label", [*self.targets, dict(self.rows[1], label=1, gap=1)]),
            ("split mismatch", [dict(first, split="train"), *others]),
            ("category mismatch", [dict(first, category="other"), *others]),
            ("prompt mismatch", [dict(first, prompt="wrong"), *others]),
            ("invalid gap", [dict(first, gap=float("nan")), *others]),
            ("binary label", [dict(first, label=2), *others]),
        ]
        for error, targets in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                write_jsonl(self.labels, targets)
                self.run_cli("invalid", "--features", "struct")
        write_jsonl(self.prompts, [r for r in self.rows if r["split"] != "test"])
        with self.assertRaisesRegex(ValueError, "missing split"):
            self.run_cli("invalid")

    def test_single_class_ties_and_raw_regression(self):
        y = np.array([0, 1, 0, 1])
        self.assertEqual(roc_auc(y, np.ones(4)), 0.5)
        self.assertEqual(roc_auc(y, np.array([0, 0, -1, 1])), 0.875)
        self.assertTrue(math.isnan(roc_auc(np.zeros(4), y)))
        self.assertIsNone(dev_metrics("bce", np.zeros(4), y)["auroc"])
        self.assertIsNone(dev_metrics("regression", np.zeros(4), y)["spearman"])
        model = ComplexityRouter(2, hidden=4)
        x = torch.ones(4, 2)
        train_router(model, x, torch.tensor(y), x, torch.zeros(4), {"lr": 0, "epochs": 3})
        self.assertEqual(model.extra["selection"]["metric"], "bce")
        self.assertEqual(model.extra["selection"]["epoch"], 1)
        with torch.no_grad():
            model.mlp[-1].weight.zero_()
            model.mlp[-1].bias.fill_(-2.0)
        train_router(model, x, -torch.ones(4), x, -torch.ones(4), {"lr": 0, "epochs": 2}, objective="regression")
        self.assertEqual(model.score(x).tolist(), [-2.0] * 4)
        self.assertEqual(model.extra["selection"]["value"], 1.0)
        self.assertGreater(rule_score("two red cubes above a box"), rule_score("a box"))

    def test_legacy_random_split_calibration_and_tensor_cache(self):
        cache = self.root / "legacy.pt"
        torch.save(torch.ones(len(self.targets), 3), cache)
        out = self.root / "legacy"
        with mock.patch("sys.stdout"):
            cli.main(["--config", str(ROOT / "configs/router.yaml"), "--labels", str(self.labels),
                      "--out", str(out), "--emb_cache", str(cache), "--set", "device=cpu", "router.hidden=4",
                      "router.val_ratio=0.5", "router.epochs=1", "calibration.cloud_budget=0"])
        model = ComplexityRouter.load(out / "router.pt")
        self.assertGreater(model.extra["tau"], 1)
        self.assertTrue((out / "tradeoff_curve.csv").exists())
        self.assertTrue((out / "report.json").exists())
        x = torch.ones(1, model.norm.normalized_shape[0])
        self.assertEqual(model.score(x).item(), model.prob(x).item())


if __name__ == "__main__":
    unittest.main()
