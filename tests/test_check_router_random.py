"""CPU checks using only synthetic, category-imbalanced replay data."""

import csv
import itertools
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_router_random as audit  # noqa: E402
from scripts import replay_router, summarize_router  # noqa: E402


class RandomCheckTest(unittest.TestCase):
    def test_every_global_subset_with_unequal_category_sizes(self):
        edge = np.array([0.1, 0.2, 0.8, 0.6, 0.3])
        cloud = np.array([0.7, 0.3, 0.0, 0.7, 0.5])

        def macro(x):
            return (x[:1].mean() + x[1:].mean()) / 2

        gains = (cloud - edge) * [0.5, 0.125, 0.125, 0.125, 0.125]
        for k in range(6):
            scores = []
            for selected in itertools.combinations(range(5), k):
                values = edge.copy()
                values[list(selected)] = cloud[list(selected)]
                scores.append(macro(values))
            expected, sd, se = audit.exact_moments(macro(edge), gains, k)
            self.assertAlmostEqual(expected, np.mean(scores))
            self.assertAlmostEqual(sd, np.std(scores))
            self.assertAlmostEqual(se, np.std(scores) / math.sqrt(20))

    def test_singleton_and_invalid_counts(self):
        self.assertEqual(audit.exact_moments(1, [-1], 1), (0, 0, 0))
        self.assertEqual(audit.exact_moments(0, [0.1] * 3, 2)[1:], (0, 0))
        for args in ((0, [], 0), (0, [1], -1), (0, [1], 2), (0, [math.nan], 0)):
            with self.assertRaises(ValueError):
                audit.exact_moments(*args)

    def replay(self, repeats=20):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        predictions = root / "pred.jsonl"
        pairs = root / "pairs.jsonl"
        with predictions.open("w") as pred, pairs.open("w") as pair:
            for split in ("calib", "test"):
                for i in range(5):
                    pid = f"{split}-{i}"
                    score = i / 5 if split == "calib" else (i + 1) / 5
                    for objective, features, seed, value in (("bce", "emb+struct", 42, score),
                                                              ("rule", "struct", 0, 0.0)):
                        pred.write(json.dumps(dict(prompt_id=pid, split=split, objective=objective,
                                                   features=features, train_seed=seed, score=value)) + "\n")
                    for j in range(4):
                        pair.write(json.dumps(dict(prompt_id=pid, prompt=pid, split=split, seed=701 + j,
                                                   category="a" if i < 3 else "b", group_id=f"{split}-{i % 3}",
                                                   score_edge=0.2, score_cloud=(i + j) / 8, hps_edge=j / 10,
                                                   hps_cloud=0.3, clip_edge=10, clip_cloud=12)) + "\n")
        replay_router.calibrate(predictions, pairs, root / "replay", budgets=[0.3, 0.5])
        replay_router.replay(predictions, pairs, root / "replay", random_repeats=repeats)
        return root

    def test_cli_and_original_summary_agree(self):
        root = self.replay()
        reference = summarize_router.compute(root / "replay", draws=30)
        methods = {row["policy_id"]: row for row in reference["methods"]}
        results = root / "results"
        results.mkdir()
        original = json.dumps(reference)
        (results / "summary.json").write_text(original)
        subprocess.run([sys.executable, str(ROOT / "scripts/check_router_random.py"), "--out", str(root)],
                       check=True, capture_output=True, cwd=root, timeout=30)
        self.assertEqual((results / "summary.json").read_text(), original)
        report = json.loads((results / "random_check.json").read_text())
        with (results / "random_check.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 6)
        self.assertEqual({r["matched_k"] for r in report["by_k"]},
                         {r["matched_k"] for r in methods.values() if r["strategy"] == "random"})
        for row in report["methods"]:
            k = row["matched_k"]
            rand = methods[f"random-{k}"]
            observed = methods[row["policy_id"]]["t2i"]
            self.assertAlmostEqual(row["random_mean"], rand["t2i"])
            self.assertAlmostEqual(row["random_std"], rand["t2i_std"])
            self.assertAlmostEqual(row["delta_random"], observed - rand["t2i"])
            expected = 0.2 + k / 20 * (methods["cloud"]["t2i"] - 0.2)
            self.assertAlmostEqual(row["exact_mean"], expected)
            self.assertAlmostEqual(row["delta_exact"], observed - expected)
            if not row["primary"]:
                self.assertIsNone(row["ci_low"])
            if k == 0:
                self.assertIsNone(row["mean_error_in_se"])
        self.assertEqual({r["strategy"] for r in report["primary"]}, {"direct", "cascade"})

    def test_fixed_k_bootstrap_preserves_shared_groups_and_seeds(self):
        root = self.replay()
        report = audit.compute(root / "replay")
        self.assertEqual(report["metadata"]["cross_category_groups"], 2)
        for row in report["primary"]:
            self.assertTrue(row["fixed_observed_k"])
            if row["strategy"] == "direct":
                self.assertEqual(row["matched_k"], 8)
            logs = [r for r in replay_router.iter_routes(root / "replay", include_random=False)
                    if r["policy_id"] == row["policy_id"]]
            rate = row["matched_k"] / 20
            baseline = np.array([0.2 * (1 - rate) + (i + j) / 8 * rate for i in range(5) for j in range(4)])
            d = (np.array([r["score"] for r in logs]) - baseline).reshape(5, 4).mean(axis=1)
            # Shared groups (0, 3) and (1, 4) are drawn twice. Group 2 is a singleton stratum.
            possible = [(d[[a, b, 2]].mean() + d[[a + 3, b + 3]].mean()) / 2
                        for a, b in itertools.product(range(2), repeat=2)]
            self.assertAlmostEqual(row["ci_low"], min(possible))
            self.assertAlmostEqual(row["ci_high"], max(possible))

    def test_incomplete_repeats_do_not_publish(self):
        root = self.replay(repeats=19)
        with self.assertRaisesRegex(ValueError, "20 random masks"):
            audit.check(root)
        self.assertFalse((root / "results").exists())


if __name__ == "__main__":
    unittest.main()
