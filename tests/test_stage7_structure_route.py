"""CPU-only tests of the independent structure routing probe."""

import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stage7_structure_route as probe


class RoutingTest(unittest.TestCase):
    def setUp(self):
        self.policies = dict(
            bce=dict(objective="bce", tau=.5, band=0, hps_gate=None),
            cascade=dict(objective="bce", tau=.5, band=.125, hps_gate=.25),
            regression=dict(objective="regression", tau=.1, band=0, hps_gate=None),
        )
        self.scores = dict(a=dict(bce=.5, regression=-.2), b=dict(bce=.375, regression=.1))
        self.hps = {("a", 812): .249, ("a", 813): .25, ("b", 812): .1, ("b", 813): .2}

    def routes(self, quota=2):
        return probe.make_routes(reversed(self.hps), self.scores, self.hps, self.policies, quota)

    def test_boundaries_and_seed_specific_cascade(self):
        a, b, c, d = [r["routes"] for r in self.routes()]
        self.assertEqual([a["bce"], b["bce"], c["bce"], d["bce"]], ["cloud"] * 2 + ["edge"] * 2)
        self.assertEqual([a["cascade"], b["cascade"], c["cascade"]], ["cascade_cloud", "cascade_edge", "edge"])
        self.assertEqual([a["regression"], c["regression"]], ["edge", "cloud"])

    def test_offline_exact_ties_and_hps_direction(self):
        first = self.routes(1)
        for name, winner in zip(probe.QUOTA, [2, 0, 2]):
            self.assertEqual([i for i, r in enumerate(first) if r["routes"][name] == "cloud"], [winner])
        with self.assertRaises(ValueError):
            self.routes(5)

    def test_random_matches_each_realized_count_including_extremes(self):
        rows = self.routes(0)
        for r in rows:
            r["routes"]["bce"] = "cloud"
        masks = probe.allocations(rows)
        for k in (0, 1, 2, 4):
            np.testing.assert_array_equal(masks[f"random_{k}"].sum(1), np.full(20, k))
        self.assertEqual(probe.random_indices(masks), probe.random_indices(probe.allocations(rows)))

    def test_only_prompt_features_and_full_hps_reach_decisions(self):
        sides = {"full": {key: dict(hps=hps, focus="ignored", clip=999) for key, hps in self.hps.items()},
                 "cloud": None}
        with patch.object(probe, "predict", return_value={"bce": [.5, .375], "regression": [-.2, .1]}) as predict:
            with patch.object(probe, "make_routes") as make:
                probe.routing_records({"a": "first", "b": "second"}, sides, {}, self.policies, None)
            predict.assert_called_once_with({}, ["first", "second"], None)
            self.assertEqual(make.call_args.args[1:], (self.scores, self.hps, self.policies))

    def test_device_guard_runs_before_cuda(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"), self.assertRaisesRegex(ValueError, "DEVICES"):
            probe.encode([], {})

    def test_exact_manifest_bytes(self):
        raw = b'{"embedding_cache":{"path":"models/pooled_emb.pt"}}'
        sha = hashlib.sha256(raw).hexdigest()
        self.assertEqual(probe.frozen_manifest(raw, sha), json.loads(raw))
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            probe.frozen_manifest(raw + b" ", sha)

    def test_only_known_manifest_path_change_is_allowed(self):
        name = "models/manifest.json"
        raw = (probe.OLD / name).read_bytes()
        history = json.loads((probe.OLD / "run_manifest.json").read_bytes())["files"][name]["sha256"]
        origin = json.loads((probe.OUT / "routing.json").read_bytes())["origin"]
        self.assertEqual(history, origin["frozen_manifest_sha256"])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), origin["sha256"][name])
        self.assertNotEqual(hashlib.sha256(raw).hexdigest(), history)
        manifest = json.loads(raw)
        self.assertEqual(manifest["embedding_cache"]["path"], "models/pooled_emb.pt")
        self.assertEqual(probe.frozen_manifest(raw, history), manifest)
        altered = raw.replace(b"models/pooled_emb.pt", b"models/other.pt")
        extra = json.dumps(dict(manifest, extra=True), ensure_ascii=False, indent=2).encode()
        for payload, expected in ((raw, "0" * 64), (altered, history), (extra, history),
                                  (raw + b" ", history)):
            with self.subTest(digest=hashlib.sha256(payload).hexdigest(), expected=expected):
                with self.assertRaisesRegex(ValueError, "manifest mismatch"):
                    probe.frozen_manifest(payload, expected)


class StatisticsTest(unittest.TestCase):
    def test_observations_join_by_side_and_key_only_after_routing(self):
        keys = [("a", 812), ("a", 813)]
        sides = {s: {k: dict(prompt="a", image_sha256=f"{s}{k}", image_path=s, category="people")
                     for k in keys} for s in ("full", "cloud")}
        rows = [dict(sides[s][k], model=s, prompt_id=k[0], seed=k[1], human=False, ai_severity=value)
                for s, values in (("full", ("NA", "2")), ("cloud", ("1", "3")))
                for k, value in zip(keys, values)]
        edge, cloud = probe.outcomes(reversed(rows), sides, keys)
        np.testing.assert_array_equal(edge, [-1, 1])
        np.testing.assert_array_equal(cloud, [0, 1])
        for bad in (dict(human=True), dict(ai_severity="4"), dict(image_sha256="changed")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                probe.outcomes([dict(rows[0], **bad), *rows[1:]], sides, keys)
        for records in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                probe.outcomes(records, sides, keys)

    def test_missing_candidates_and_retained_failures(self):
        edge = np.array([1, 0, -1, 1, 1, 0])
        cloud = np.array([0, 1, 1, -1, 0, -1])
        masks = dict(full=np.zeros((1, 6), bool), route=np.array([[1, 1, 1, 1, 0, 0]], bool))
        result = probe.summarize(edge, cloud, masks, np.ones((3, 3)), {})["route"]
        self.assertEqual((result["severe"], result["judged"], result["paired_with_full"]), (3, 5, 4))
        self.assertEqual((result["both_judged"], result["switched_both_judged"]), (3, 2))
        self.assertEqual((result["fixed"], result["added"]), (1, 1))
        self.assertEqual(result["delta_vs_full_both"]["ci95"], [0, 0])
        self.assertEqual(result["rate"]["value"], .6)
        self.assertAlmostEqual(result["cloud_rate"], 4/6)

    def test_strata_and_prompt_pairing(self):
        cats = np.array(["people", "scenes", "objects", "objects", "people", "scenes"])
        weights = probe.bootstrap_weights(cats, 100)
        np.testing.assert_array_equal(weights[0], np.ones(6))
        for cat in probe.CATEGORIES:
            np.testing.assert_array_equal(weights[:, cats == cat].sum(1), np.full(101, 2))
        self.assertTrue((weights > 1).any())
        edge = np.tile([1, 0], 6)
        masks = dict(full=np.zeros((1, 12), bool), cloud=np.ones((1, 12), bool))
        result = probe.summarize(edge, 1 - edge, masks, weights, {"cloud": "full"})
        self.assertEqual(result["full"]["rate"]["ci95"], [.5, .5])
        self.assertEqual(result["cloud"]["delta_vs_random"]["ci95"], [0., 0.])

    def test_mean_of_random_rates_and_fixed_paired_denominator(self):
        edge = np.array([1, 1, 0, 0])
        cloud = np.array([-1, 0, 1, 1])
        masks = dict(full=np.zeros((1, 4), bool), random=np.array([[1, 0, 0, 0], [0, 0, 1, 0]], bool))
        result = probe.summarize(edge, cloud, masks, np.ones((2, 2)), {"full": "random"})
        self.assertAlmostEqual(result["random"]["rate"]["value"], (1/3 + 3/4)/2)
        self.assertEqual(result["random"]["judged"], 3.5)
        self.assertAlmostEqual(result["full"]["delta_vs_random_both"]["value"], -1/6)

    def test_no_judgments_do_not_become_successes(self):
        na = np.array([-1, -1])
        masks = {"full": np.zeros((1, 2), bool)}
        result = probe.summarize(na, na, masks, np.ones((2, 1)), {})["full"]
        self.assertIsNone(result["rate"]["value"])
        self.assertIsNone(result["delta_vs_full_both"]["ci95"])
        self.assertEqual(result["rate"]["valid_replicates"], 0)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
