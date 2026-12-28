"""CPU-only policy, calibration, replay and live routing checks."""

import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.policies import (  # noqa: E402
    budget_limit, cascade_grid, decide, direct_threshold, random_mask, resolve,
)
from scripts import replay_router as replay  # noqa: E402


class PolicyTest(unittest.TestCase):
    def test_strict_band_and_gate_and_zero_tau(self):
        self.assertEqual(decide(0, 0), "cloud")
        self.assertEqual(decide(-1, 0), "edge")
        self.assertEqual(decide(0, 0, 0.125), "cascade")
        self.assertEqual(decide(-0.125, 0, 0.125), "edge")
        self.assertEqual(decide(0.125, 0, 0.125), "cloud")
        self.assertEqual(resolve("cascade", 0.249, 0.25), "cascade_cloud")
        self.assertEqual(resolve("cascade", 0.25, 0.25), "cascade_edge")
        for action in ("edge", "cloud"):
            self.assertEqual(resolve(action, None, None), action)

    def test_invalid_decisions(self):
        for fn, args in [(decide, (math.nan, 0)), (decide, (1, math.inf)), (decide, (1, 0, -0.1)),
                         (decide, (True, 0)), (resolve, ("cascade", None, 0)),
                         (resolve, ("cascade", 1, math.nan)), (resolve, ("unknown", 0, 0))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                fn(*args)

    def test_exact_random_mask(self):
        state = random.getstate()
        for n, k in ((0, 0), (11, 0), (11, 7), (11, 11)):
            mask = random_mask(n, k, 0)
            self.assertEqual(mask, random_mask(n, k, 0))
            self.assertTrue(all(type(b) is bool for b in mask))
            self.assertEqual((len(mask), sum(mask)), (n, k))
        self.assertEqual(random.getstate(), state)
        self.assertNotEqual(random_mask(20, 7, 0), random_mask(20, 7, 1))
        for args in ((-1, 0, 0), (2, -1, 0), (2, 3, 0), (4, 2.5, 0), (4, 2, False)):
            with self.assertRaises(ValueError):
                random_mask(*args)

    def test_direct_budget_ties_and_regression(self):
        scores = [-2, 0, 0, 1, 1]
        for b, k in ((0, 0), (0.2, 0), (0.4, 2), (0.6, 2), (0.8, 4), (1, 5)):
            tau = direct_threshold(scores, b)
            self.assertEqual(sum(decide(s, tau) == "cloud" for s in scores), k)
        self.assertEqual(direct_threshold(scores, 0.8), 0)
        self.assertGreater(direct_threshold([1, 1], 0.5), 1)
        self.assertEqual(budget_limit(100, 0.29), 29)
        for bad in (-0.1, 1.1, math.nan):
            with self.assertRaises(ValueError):
                direct_threshold(scores, bad)

    def test_cascade_counts_both_cloud_paths(self):
        scores = [0.1, 0.5, 0.5, 0.9]
        pairs = [dict(split="calib", category="a", score_edge=1 - good, score_cloud=good, hps_edge=hps)
                 for good, hps in [(0, 0.1), (1, 0.2), (0, 0.3), (1, 0.4)]]
        grid = cascade_grid(scores, pairs, [0, 0.5, 1])
        for b, (tau, band, gate) in grid.items():
            routes = [resolve(decide(s, tau, band), p["hps_edge"], gate) for s, p in zip(scores, pairs)]
            self.assertLessEqual(sum(r.endswith("cloud") for r in routes), b * len(pairs))
            if b == 0.5:
                self.assertEqual(routes, ["edge", "cascade_cloud", "cascade_edge", "cloud"])
        pairs[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "calib"):
            cascade_grid(scores, pairs, [0.5])


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class ReplayTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.pred = self.root / "predictions.jsonl"
        self.pairs = self.root / "pairs.jsonl"
        self.thresholds = self.out / "thresholds.json"
        self.scores, self.requests = [], []
        for split in ("calib", "test"):
            for i in range(10):
                pid = f"{split}-{i}"
                prob = i / 10 if split == "calib" else min(1, (i + 2) / 10)
                for objective, features, seed, score in (
                        (*replay.PRIMARY, prob), ("regression", "emb", 43, i - 5),
                        ("bce", "struct", 44, 1 - prob), ("rule", "struct", 0, 0.5)):
                    self.scores.append(dict(prompt_id=pid, split=split, objective=objective,
                                            features=features, train_seed=seed, score=score))
                for seed in (5, 7):
                    self.requests.append(dict(prompt_id=pid, prompt=f"prompt {pid}", split=split, seed=seed,
                                              category="color" if i % 2 else "shape", group_id=f"g-{pid}",
                                              score_edge=0.5, score_cloud=1 if seed == 5 else 0.25,
                                              hps_edge=0.2 if seed == 5 else 0.3, hps_cloud=0.4,
                                              clip_edge=25, clip_cloud=27))
        write_jsonl(self.pred, self.scores)
        write_jsonl(self.pairs, self.requests)

    def fit(self, budgets=replay.DEFAULT_BUDGETS):
        return replay.calibrate(self.pred, self.pairs, self.out, budgets)

    def run_replay(self, repeats=2):
        return replay.replay(self.pred, self.pairs, self.out, random_repeats=repeats)

    def test_cli_budgets_and_drift(self):
        args = ["--predictions", str(self.pred), "--pairs", str(self.pairs), "--out", str(self.out)]
        for action in ("calibrate", "replay"):
            subprocess.run([sys.executable, str(ROOT / "scripts/replay_router.py"), action, *args],
                           cwd=self.root, check=True, capture_output=True, timeout=30)
        frozen = json.loads(self.thresholds.read_text(encoding="utf-8"))
        self.assertEqual(frozen["budgets"], [0.1, 0.2, 0.3, 0.5])
        self.assertEqual(len(frozen["policies"]), 20)
        for p in frozen["policies"]:
            self.assertEqual(p["calib_n"], 20)
            self.assertEqual(p["calib_cloud_limit"], 20 * p["budget"])
            self.assertLessEqual(p["calib_cloud_calls"], p["calib_cloud_limit"])
            self.assertEqual(p["calib_cloud_calls"], p["calib_direct_cloud_calls"] + p["calib_cascade_cloud_calls"])
            if p["strategy"] == "cascade":
                self.assertEqual((p["objective"], p["features"], p["train_seed"]), replay.PRIMARY)
        results = read_jsonl(self.out / "policies.jsonl")
        primary = next(p for p in results if p["strategy"] == "direct" and p["train_seed"] == 42
                       and p["budget"] == 0.3)
        self.assertEqual(primary["tau"], 0.7)
        self.assertEqual((primary["calib_cloud_calls"], primary["cloud_calls"]), (6, 10))
        self.assertAlmostEqual(primary["budget_drift"], 0.2)
        actual = {p["cloud_calls"] for p in results if p["strategy"] in ("direct", "cascade")}
        masks = read_jsonl(self.out / "random_masks.jsonl")
        self.assertEqual(len(masks), 20 * len(actual))
        self.assertEqual({(p["cloud_calls"], p["random_seed"]) for p in masks},
                         {(k, seed) for k in actual for seed in range(20)})

    def test_request_logs_random_and_repeatability(self):
        self.fit()
        results = self.run_replay()
        requests = {(r["prompt_id"], r["seed"]): r for r in self.requests if r["split"] == "test"}
        logs = defaultdict(list)
        for row in replay.iter_routes(self.out):
            logs[row["policy_id"]].append(row)
            pair = requests[row["prompt_id"], row["seed"]]
            side = "cloud" if row["cloud_called"] else "edge"
            for metric in ("score", "hps", "clip"):
                self.assertEqual(row[metric], pair[f"{metric}_{side}"])
            self.assertEqual(row["edge_called"], row["route"] != "cloud")
            self.assertEqual(row["hps_called"], row["decision"] == "cascade")
        self.assertEqual(set(logs), {p["policy_id"] for p in results})
        for p in results:
            rows = logs[p["policy_id"]]
            self.assertEqual([(r["prompt_id"], r["seed"]) for r in rows], sorted(requests))
            self.assertEqual(sum(r["cloud_called"] for r in rows), p["cloud_calls"])
            self.assertEqual(sum(r["edge_called"] for r in rows), p["edge_calls"])
            self.assertEqual(sum(r["hps_called"] for r in rows), p["cascade_calls"])
            if p["strategy"] == "random":
                self.assertEqual([r["cloud_called"] for r in rows],
                                 random_mask(len(rows), p["cloud_calls"], p["random_seed"]))
        self.assertFalse(any(r["strategy"] == "random" for r in replay.iter_routes(self.out, False)))
        before = {path.name: path.read_bytes() for path in self.out.iterdir()}
        write_jsonl(self.pred, reversed(self.scores))
        write_jsonl(self.pairs, reversed(self.requests))
        self.fit()
        self.run_replay()
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.out.iterdir()})

    def test_calibration_and_replay_are_isolated(self):
        self.fit()
        original = self.thresholds.read_bytes()
        write_jsonl(self.pairs, [dict(r, hps_edge=None, score_cloud=math.nan) if r["split"] == "test" else r
                                for r in self.requests])
        write_jsonl(self.pred, [r for r in self.scores if r["split"] == "calib"])
        self.fit()
        self.assertEqual(self.thresholds.read_bytes(), original)
        test_pairs = [r for r in self.requests if r["split"] == "test"]
        write_jsonl(self.pairs, test_pairs)
        write_jsonl(self.pred, [r for r in self.scores if r["split"] == "test"])
        other = self.root / "test_only"
        with patch.object(replay, "cascade_grid", side_effect=AssertionError), \
                patch.object(replay, "direct_threshold", side_effect=AssertionError):
            first = self.run_replay()
            write_jsonl(self.pairs, [dict(r, score_edge=0, score_cloud=0, hps_cloud=0) for r in test_pairs])
            second = replay.replay(self.pred, self.pairs, other, thresholds=self.thresholds, random_repeats=2)
        self.assertEqual(first, second)
        self.assertEqual(original, self.thresholds.read_bytes())
        self.assertFalse((other / "thresholds.json").exists())
        self.assertEqual([r["route"] for r in replay.iter_routes(self.out)],
                         [r["route"] for r in replay.iter_routes(other)])

    def test_replay_matches_live_actions_and_billing(self):
        from ecflux.router.collab import EdgeCloudSystem

        self.fit([0.3])
        self.run_replay()
        routes = set()
        for row in replay.iter_routes(self.out):
            calls = []

            def generate(side):
                def run(prompt, seed, emb):
                    calls.append(side)
                    return side
                return run

            system = EdgeCloudSystem(generate("edge"), generate("cloud"), tau=row["tau"], band=row["band"],
                                     mode=row["strategy"], hps_scorer=lambda *_: [row["hps_edge"]],
                                     hps_gate=row["hps_gate"])
            system.complexity = lambda *_: (row["router_score"], None)
            result = system(row["prompt"], row["seed"], random_cloud=row["cloud_called"])
            self.assertEqual(result.status, "ok")
            for key in ("route", "decision", "edge_called", "cloud_called", "hps_called", "hps_edge"):
                self.assertEqual(getattr(result, key), row[key])
            self.assertEqual(calls, [s for s in ("edge", "cloud") if row[f"{s}_called"]])
            routes.add(result.route)
        self.assertEqual(routes, {"edge", "cloud", "cascade_edge", "cascade_cloud"})

    def test_request_failures_and_coverage(self):
        cases = [
            (self.requests + self.requests[:1], self.scores, "duplicate pair"),
            (self.requests, self.scores + self.scores[:1], "duplicate prediction"),
            (self.requests, self.scores[1:], "coverage"),
            (self.requests[1:], self.scores, "generation seeds"),
            (self.requests, [dict(self.scores[0], score=math.inf)] + self.scores[1:], "finite"),
            (self.requests, [dict(self.scores[0], score=2)] + self.scores[1:], "probability"),
            (self.requests, [dict(self.scores[0], train_seed=0)] + self.scores[1:], "train_seed"),
        ]
        for changes, message in [({"status": "failed"}, "failed"), ({"clip_cloud": None}, "finite"),
                                 ({"hps_edge": math.nan}, "finite"), ({"prompt": "mismatch"}, "identity")]:
            cases.append(([dict(self.requests[0], **changes)] + self.requests[1:], self.scores, message))
        for pairs, scores, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                write_jsonl(self.pairs, pairs)
                write_jsonl(self.pred, scores)
                self.fit()
        self.assertFalse(self.thresholds.exists())

    def test_replay_requires_frozen_policies_and_disjoint_groups(self):
        with self.assertRaises(FileNotFoundError):
            self.run_replay()
        frozen = self.fit()
        write_jsonl(self.pairs, [dict(r, group_id="g-calib-0") if r["prompt_id"] == "test-0" else r
                                 for r in self.requests])
        with self.assertRaisesRegex(ValueError, "overlap in group_id"):
            self.run_replay()
        write_jsonl(self.pairs, self.requests)
        for changes, message in [({"tau": None}, "tau"), ({"calib_cloud_calls": 99}, "budget"),
                                 ({"band": 0.2}, "direct thresholds")]:
            bad = [dict(frozen["policies"][0], **changes)] + frozen["policies"][1:]
            self.thresholds.write_text(json.dumps(dict(frozen, policies=bad)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                self.run_replay()
        self.assertFalse((self.out / "policies.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
