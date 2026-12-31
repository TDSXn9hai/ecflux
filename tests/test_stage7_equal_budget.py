"""Small CPU fixtures. No model, network, output directory or real test data needed."""

import itertools
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stage7_equal_budget as equal  # noqa: E402


def requests(prompts):
    return [equal.Request(str(i), seed, label, group)
            for i, (label, group) in enumerate(prompts) for seed in equal.SEEDS]


class AllocationTest(unittest.TestCase):
    def setUp(self):
        self.keys = requests([("a", "x"), ("b", "y"), ("b", "z")])

    def test_text_descending_complete_prompts_and_tie(self):
        equal.validate_requests(self.keys)
        a = equal.select_text(self.keys, np.repeat([-0.3, 0.4, 0.4], 4), 4)
        np.testing.assert_array_equal(np.flatnonzero(a.cloud), [4, 5, 6, 7])
        self.assertEqual(a.edge.sum(), 8)
        self.assertFalse(a.checked.any())

    def test_incomplete_duplicate_or_inconsistent_requests(self):
        for keys in (self.keys[:-1], self.keys + [self.keys[-1]],
                     [self.keys[0]._replace(group_id="changed"), *self.keys[1:]]):
            with self.assertRaises(ValueError):
                equal.validate_requests(keys)
        for k, scores in [(5, [0] * 12), (4, [1] + [0] * 11), (4, [np.nan] * 12)]:
            with self.assertRaises(ValueError):
                equal.select_text(self.keys, scores, k)

    def test_frozen_regions_then_lowest_ambiguous_hps(self):
        regions = ["cloud", "edge"] + ["cascade"] * 10
        hps = [1, 0, 0.4, 0.2, 0.2, 0.1] + [0.9] * 6
        a = equal.select_hps(self.keys, hps, 3, regions)
        np.testing.assert_array_equal(np.flatnonzero(a.cloud), [0, 3, 5])
        self.assertEqual((a.checked.sum(), a.edge.sum(), (a.cloud & a.edge).sum()), (10, 11, 2))
        b = equal.select_hps(self.keys, hps, 3)
        np.testing.assert_array_equal(np.flatnonzero(b.cloud), [1, 3, 5])
        self.assertTrue(b.checked.all() and b.edge.all())

    def test_never_relax_frozen_regions(self):
        regions = ["cloud", "edge"] + ["cascade"] * 10
        for k in (0, 12):
            with self.assertRaises(ValueError):
                equal.select_hps(self.keys, [0] * 12, k, regions)
        with self.assertRaises(ValueError):
            equal.select_hps(self.keys, [np.nan] * 12, 3, regions)

    def test_replay_uses_prediction_and_first_action_only(self):
        policy = dict(policy_id=equal.CASCADE, tau=0.5, band=0.2)
        prompts = requests([("a", "x"), ("b", "y"), ("c", "z")])
        records = [dict(r._asdict(), policy_id=name, split="test", status="ok",
                        router_score=[0.1, 0.5, 0.9][i // 4],
                        decision=["edge", "cascade", "cloud"][i // 4])
                   for name in [*equal.DIRECT, equal.CASCADE] for i, r in enumerate(prompts)]
        # No final routes, evaluation scores or cloud-side signals are available.
        with patch.object(equal, "iter_routes", return_value=records), \
                patch.object(Path, "read_text", return_value=json.dumps({"policies": [policy]})), \
                patch.object(equal, "CATEGORIES", ("a", "b", "c")), patch.object(equal, "N", 12):
            keys, scores, regions = equal.load_replay(Path("synthetic"))
        self.assertEqual(regions, ["edge"] * 4 + ["cascade"] * 4 + ["cloud"] * 4)
        for prediction in scores.values():
            a = equal.select_text(keys, prediction, 4)
            np.testing.assert_array_equal(np.flatnonzero(a.cloud), [8, 9, 10, 11])


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.keys = requests([("a", "x"), ("b", "y"), ("b", "z")])
        cls.edge = np.array([0, 0.1, 0.2, 0.3, 1, 0, 0.5, 0.2, 0.1, 0, 0.6, 1])
        cls.cloud = np.array([1, 0.4, 0.1, 0.5, 0, 0, 0.7, 0.4, 0.1, 0.9, 0.1, 1])
        cls.allocations = {name: equal.select_text(cls.keys, np.repeat(order, 4), 4)
                           for name, order in zip(equal.DIRECT.values(), np.tile(np.eye(3), (2, 1)))}
        hps = [0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1]
        cls.allocations["hps_only"] = equal.select_hps(cls.keys, hps, 4)
        cls.allocations["cascade"] = equal.select_hps(cls.keys, hps, 4, ["cloud", "edge"] + ["cascade"] * 10)
        cls.report = equal.evaluate(cls.keys, cls.allocations, cls.edge, cls.cloud, 4, draws=512)
        cls.rows = {r["method"]: r for r in cls.report["methods"]}
        cls.pairs = {(r["method"], r["reference"]): r for r in cls.report["comparisons"]
                     if r["category"] == "macro"}

    def test_random_expectations_by_exhaustive_subsets(self):
        all_scores, quota_scores = [], []
        for selected in itertools.combinations(range(12), 4):
            sample = self.edge.copy()
            sample[list(selected)] = self.cloud[list(selected)]
            macro = (sample[:4].mean() + sample[4:].mean()) / 2
            all_scores.append(macro)
            if sum(i < 4 for i in selected) == 1:
                quota_scores.append(macro)
        self.assertAlmostEqual(self.rows["global_random"]["t2i"], np.mean(all_scores))
        self.assertAlmostEqual(self.rows["quota_hps_only"]["t2i"], np.mean(quota_scores))
        self.assertAlmostEqual(self.pairs["hps_only", "global_random"]["delta"],
                               self.pairs["hps_only", "quota_hps_only"]["delta"]
                               + self.pairs["quota_hps_only", "global_random"]["delta"])

    def test_costs_and_score_failures(self):
        for name, hps, edge, both in [("bce_42", 0, 8, 0), ("global_random", 0, 8, 0),
                                      ("cascade", 10, 11, 3), ("hps_only", 12, 12, 4)]:
            row = self.rows[name]
            self.assertEqual((row["hps_calls"], row["edge_calls"], row["extra_edge_calls"]), (hps, edge, both))
        r = self.rows["cascade"]
        self.assertEqual((r["improved"], r["worsened"], r["tied"]), (2, 1, 1))
        self.assertEqual((r["zero_to_positive"], r["positive_to_zero"], r["final_zero"]), (1, 1, 3))

    def test_seed_average_and_paired_identical_actions(self):
        self.assertAlmostEqual(self.rows["bce_mean"]["t2i"],
                               np.mean([self.rows[f"bce_{s}"]["t2i"] for s in equal.TRAIN_SEEDS]))
        pair = self.pairs["cascade", "hps_only"]
        self.assertEqual((pair["delta"], pair["ci_low"], pair["ci_high"]), (0, 0, 0))

    def test_paired_ci_keeps_groups_seeds_and_fixed_quota_rates(self):
        # Only category b varies. Two groups drawn twice give three possible macro differences.
        diffs = (self.allocations["hps_only"].cloud - np.repeat([0.25, 0.375], [4, 8])) * (self.cloud - self.edge)
        possible = [(diffs[:4].mean() + diffs[4:].reshape(2, 4)[[i, j]].mean()) / 2
                    for i, j in itertools.product(range(2), repeat=2)]
        r = self.pairs["hps_only", "quota_hps_only"]
        self.assertAlmostEqual(r["ci_low"], min(possible))
        self.assertAlmostEqual(r["ci_high"], max(possible))
        self.assertEqual(self.report["metadata"]["groups"], 3)

    def test_near_duplicates_move_together_with_original_request_weights(self):
        keys = requests([("a", "x"), ("a", "x"), ("a", "y"), ("b", "z")])
        first = equal.select_text(keys, np.repeat([1, 0, 0, 0], 4), 4)
        report = equal.evaluate(keys, dict.fromkeys(equal.DIRECT.values(), first),
                                np.zeros(16), np.ones(16), 4, draws=512)
        pair = next(r for r in report["comparisons"] if r["category"] == "macro" and
                    r["method"] == "bce_42" and r["reference"] == "global_random")
        # Sampling group x twice can only select half of category a. Group z is always retained.
        self.assertAlmostEqual(pair["t2i"], 1 / 6)
        self.assertAlmostEqual(pair["ci_low"], -0.25)
        self.assertAlmostEqual(pair["ci_high"], 0)
        self.assertEqual(report["metadata"]["groups"], 3)


if __name__ == "__main__":
    unittest.main()
