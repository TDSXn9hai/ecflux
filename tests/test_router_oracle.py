"""CPU-only checks against exhaustive allocations of synthetic paired scores."""

import csv
import itertools
import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import router_oracle as oracle  # noqa: E402


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def policies(budget, direct, cascade):
    return [
        dict(policy_id=f"{strategy}-{budget}", strategy=strategy, objective="bce", features="emb+struct",
             train_seed=42, budget=budget, n=12, cloud_calls=k, cloud_rate=k / 12, calib_cloud_calls=0)
        for strategy, k in (("direct", direct), ("cascade", cascade))
    ]


def macro(requests, selected):
    scores = defaultdict(list)
    for i, row in enumerate(requests):
        scores[row["category"]].append(row["score_cloud" if i in selected else "score_edge"])
    return mean(mean(values) for values in scores.values())


class RouterOracleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.labels = self.out / "test/labels/requests.jsonl"
        self.replay = self.out / "replay/policies.jsonl"
        self.results = self.out / "results"
        self.labels.parent.mkdir(parents=True)
        self.replay.parent.mkdir()
        # B beats A by raw mean gain, but A contributes more to the macro score.
        prompts = [
            ("A", "rare", 0.5, [0.95, 0.7, 0.6, 0.45]),
            ("B", "common", 0.25, [0.95, 0.65, 0.45, 0.05]),
            ("C", "common", 0.5, [0.5, 0.0, 0.0, 0.25]),
        ]
        self.requests = [
            dict(prompt_id=pid, category=category, split="test", seed=701 + j, score_edge=edge, score_cloud=cloud[j])
            for j in range(4) for pid, category, edge, cloud in prompts
        ]
        write_jsonl(self.labels, self.requests)
        write_jsonl(self.replay, policies(0.3, 4, 5))

    def test_exhaustive_global_and_whole_prompt_subsets(self):
        n = len(self.requests)
        write_jsonl(self.replay, [p for k in range(n + 1) for p in policies(k / n, k, n - k)])
        report = oracle.compute(self.out)
        self.assertEqual(report["metadata"]["requests_by_category"], {"rare": 4, "common": 8})
        self.assertEqual(len(report["methods"]), 2 * (n + 1))
        for k in range(n + 1):
            scores = [macro(self.requests, chosen) for chosen in itertools.combinations(range(n), k)]
            rows = [r for r in report["methods"] if r["matched_k"] == k]
            self.assertEqual({r["strategy"] for r in rows}, {"direct", "cascade"})
            for row in rows:
                with self.subTest(k=k, strategy=row["strategy"]):
                    self.assertAlmostEqual(row["edge_t2i"], macro(self.requests, ()))
                    self.assertAlmostEqual(row["cloud_t2i"], macro(self.requests, range(n)))
                    self.assertAlmostEqual(row["random_exact_t2i"], mean(scores))
                    self.assertAlmostEqual(row["request_oracle_t2i"], max(scores))
                    if k % 4 or row["strategy"] == "cascade":
                        self.assertIsNone(row["prompt_oracle_t2i"])
                        continue
                    whole = []
                    for group in itertools.combinations("ABC", k // 4):
                        chosen = {i for i, r in enumerate(self.requests) if r["prompt_id"] in group}
                        whole.append(macro(self.requests, chosen))
                    self.assertAlmostEqual(row["prompt_oracle_t2i"], max(whole))

    def test_all_negative_ties_still_fill_k(self):
        write_jsonl(self.labels, [dict(r, score_edge=1, score_cloud=0) for r in self.requests])
        direct, cascade = oracle.compute(self.out)["methods"]
        # The eight common requests have the smallest loss per cloud call.
        self.assertEqual(direct["request_oracle_t2i"], 1 - 4 / 16)
        self.assertEqual(direct["prompt_oracle_t2i"], 1 - 4 / 16)
        self.assertEqual(cascade["request_oracle_t2i"], 1 - 5 / 16)
        self.assertAlmostEqual(cascade["random_exact_t2i"], 1 - 5 / 12)

    def test_cli_only_primary_observed_counts_and_three_reports(self):
        rows = policies(0.1, 0, 1) + policies(0.2, 4, 4) + policies(0.3, 4, 5) + policies(0.5, 8, 9)
        extras = [dict(rows[0], policy_id=name, **fields) for name, fields in (
            ("other-seed", dict(train_seed=43)), ("feature", dict(features="struct")),
            ("objective", dict(objective="regression")), ("random", dict(strategy="random")),
        )]
        write_jsonl(self.replay, extras + rows[::-1])
        self.results.mkdir()
        summary = self.results / "summary.json"
        summary.write_text("{}")
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/router_oracle.py"), "--out", str(self.out)],
                       cwd=self.out, check=True, capture_output=True, timeout=10)
        self.assertEqual(summary.read_text(), "{}")
        self.assertEqual({p.name for p in self.results.iterdir()},
                         {"summary.json", "oracle.csv", "oracle.md", "oracle.json"})
        report = json.loads((self.results / "oracle.json").read_text(encoding="utf-8"))
        self.assertTrue(report["metadata"]["uses_test_ground_truth"])
        with (self.results / "oracle.csv").open(encoding="utf-8", newline="") as stream:
            table = list(csv.DictReader(stream))
        self.assertEqual(len(table), len(rows))
        self.assertEqual(len(report["methods"]), len(rows))
        for p, result, record in zip(rows, report["methods"], table):
            self.assertEqual(result["policy_id"], p["policy_id"])
            self.assertEqual(result["matched_k"], p["cloud_calls"])
            self.assertEqual(result["cloud_rate"], p["cloud_rate"])
            self.assertEqual(record, {k: "" if v is None else str(v) for k, v in result.items()})
            self.assertIn("测试真值", record["notice"])
        text = (self.results / "oracle.md").read_text(encoding="utf-8")
        for label in ("测试真值", "禁止用于调参", "同 K 随机期望", "全端", "全云", "不适用",
                      "| direct | 30.00% | 4 |", "| cascade | 30.00% | 5 |"):
            self.assertIn(label, text)

    def test_missing_files_do_not_publish(self):
        self.replay.unlink()
        with self.assertRaises(FileNotFoundError):
            oracle.analyze(self.out)
        self.labels.unlink()
        with self.assertRaises(FileNotFoundError):
            oracle.analyze(self.out)
        self.assertFalse(self.results.exists())

    def test_missing_duplicate_or_invalid_requests(self):
        first, *rest = self.requests
        cases = [
            ([], "no test requests"), (rest, "four generation seeds"),
            ([first, *self.requests], "duplicate request"),
            ([dict(first, seed=900), *rest], "four generation seeds"),
            ([dict(first, category="other"), *rest], "inconsistent category"),
            ([dict(first, split="calib"), *rest], "test request"),
            ([dict(first, failed=True), *rest], "test request"),
            ([dict(first, score_edge=math.nan), *rest], "score_edge"),
            ([{k: v for k, v in first.items() if k != "score_cloud"}, *rest], "score_cloud"),
        ]
        for requests, expected in cases:
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                write_jsonl(self.labels, requests)
                oracle.analyze(self.out)
        self.assertFalse(self.results.exists())

    def test_missing_duplicate_or_inconsistent_policies(self):
        direct, cascade = policies(0.3, 4, 5)
        cases = [
            ([], "missing primary"), ([cascade], "missing primary direct"),
            ([direct, dict(cascade, train_seed=43)], "missing primary cascade"),
            ([direct, cascade, dict(direct, policy_id="extra")], "duplicate primary"),
            ([direct, dict(cascade, n=8)], "count mismatch"),
            ([direct, dict(cascade, cloud_rate=0)], "cloud_rate"),
            ([direct, dict(cascade, budget=1.1)], "budget"),
        ]
        for k in (None, True, -1, 13, 2.5):
            cases.append(([direct, dict(cascade, cloud_calls=k)], "cloud_calls"))
        for rows, expected in cases:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, expected):
                write_jsonl(self.replay, rows)
                oracle.analyze(self.out)
        self.assertFalse(self.results.exists())


if __name__ == "__main__":
    unittest.main()
