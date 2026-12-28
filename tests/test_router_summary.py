"""CPU-only replay summary checks, including an independent small-log reference."""

import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import replay_router, summarize_router as summary  # noqa: E402


def fixture(root):
    predictions, pairs = root / "pred.jsonl", root / "pairs.jsonl"
    out = root / "replay"
    with predictions.open("w") as pred, pairs.open("w") as pair:
        for split in ("calib", "test"):
            for i in range(10):
                pid = f"{split}-{i}"
                prob = i / 10 if split == "calib" else min(1, (i + 1) / 10)
                for objective, features, seed, score in [("bce", "emb+struct", 42, prob),
                                                         ("rule", "struct", 0, 0)]:
                    pred.write(json.dumps(dict(prompt_id=pid, split=split, objective=objective,
                                               features=features, train_seed=seed, score=score)) + "\n")
                for j in range(4):
                    pair.write(json.dumps(dict(
                        prompt_id=pid, prompt=pid, seed=701 + j, split=split, category="a" if i < 7 else "b",
                        group_id=f"{split}-{i % 7}", score_edge=float(i < 7), score_cloud=(i + j) / 13,
                        hps_edge=j / 10, hps_cloud=0.3, clip_edge=10 + i, clip_cloud=12 + j)) + "\n")
    replay_router.calibrate(predictions, pairs, out)
    replay_router.replay(predictions, pairs, out)
    return out


class BootstrapTest(unittest.TestCase):
    def test_cross_category_groups_and_all_four_seeds_stay_together(self):
        groups = ["x"] * 4 + ["y"] * 4
        categories = {"a": np.arange(8), "b": np.arange(8, 16)}
        first = np.array([[1, 5], [2, -5], [3, 6], [4, -6]] + [[0, 0]] * 4)
        diff = np.vstack([first, -first])
        bounds, info = summary.paired_bootstrap(diff, categories, groups * 2, 1000, 42)
        self.assertEqual(info["cross_category_groups"], 2)
        # Per-category means vary. The shared resampling weights cancel in the macro.
        np.testing.assert_array_equal(bounds[None], np.zeros((2, 2)))
        np.testing.assert_array_equal(bounds["a"], [[0, 0], [2.5, 0]])
        np.testing.assert_array_equal(bounds["b"], [[-2.5, 0], [0, 0]])

    def test_group_size_weights_and_fixed_seed(self):
        diff = np.array([[1.0], [1.0], [0.0], [5.0]])
        args = diff, {"a": np.arange(3), "b": np.array([3])}, ["g", "g", "h", "z"], 50, 310
        bounds, info = summary.paired_bootstrap(*args)
        counts = np.random.default_rng(310).multinomial(2, [0.5, 0.5], size=50)
        expected = 2 * counts[:, 0] / (2 * counts[:, 0] + counts[:, 1])
        self.assertEqual(info["groups"], 3)
        np.testing.assert_allclose(bounds[None][:, 0], np.percentile((expected + 5) / 2, [2.5, 97.5]))
        np.testing.assert_array_equal(bounds[None], summary.paired_bootstrap(*args)[0][None])


class SummaryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.replay = fixture(self.root)

    def test_masks_macro_counts_and_standard_deviation(self):
        with patch.object(summary, "iter_routes", wraps=replay_router.iter_routes) as stream:
            report = summary.compute(self.replay, draws=120)
            stream.assert_called_once_with(self.replay, include_random=False)
        self.assertEqual(report["metadata"]["cross_category_groups"], 3)
        self.assertEqual(report["metadata"]["generation_seeds"], [701, 702, 703, 704])
        lookup = {(p["policy_id"], p["category"]): p for p in report["methods"] + report["by_category"]}
        self.assertEqual(lookup["edge", None]["t2i"], 0.5)
        self.assertEqual(lookup["edge", "a"]["edge_calls"], 28)
        self.assertEqual(lookup["cloud", "b"]["cloud_calls"], 12)
        self.assertEqual(lookup["random-0", None]["t2i_std"], 0)
        by_run = defaultdict(list)
        for row in replay_router.iter_routes(self.replay):
            by_run[row["policy_id"]].append(row)
        references = defaultdict(list)
        for name, rows in by_run.items():
            if rows[0]["strategy"] == "random":
                name = f"random-{sum(r['cloud_called'] for r in rows)}"
            for c in (None, "a", "b"):
                block = [r for r in rows if c is None or r["category"] == c]
                metrics = [np.mean([np.mean([r[m] for r in block if r["category"] == label])
                                    for label in sorted({r["category"] for r in block})])
                           for m in ("score", "hps", "clip")]
                calls = sum(r["cloud_called"] for r in block)
                references[name, c].append([*metrics, calls, calls / len(block),
                                            sum(r["edge_called"] for r in block),
                                            sum(r["decision"] == "cascade" for r in block)])
        self.assertEqual(set(lookup), set(references))
        for key, values in references.items():
            row = lookup[key]
            np.testing.assert_allclose([row[s] for s in summary.STATS], np.mean(values, axis=0))
            if len(values) > 1:
                self.assertEqual(row["repeats"], 20)
                np.testing.assert_allclose([row[f"{s}_std"] for s in summary.STATS],
                                           np.std(values, axis=0, ddof=1), atol=1e-14)

    def test_comparisons_and_actual_k(self):
        report = summary.compute(self.replay, draws=100)
        rows = report["comparisons"]
        self.assertEqual(len(rows), 8 * 3 * 3 * 3)
        self.assertEqual({r["reference"] for r in rows}, {"random", "edge", "cloud"})
        for row in rows:
            self.assertAlmostEqual(row["delta"], row["estimate"] - row["reference_mean"])
            self.assertLessEqual(row["ci_low"], row["ci_high"])
        main = next(r for r in rows if r["strategy"] == "direct" and r["budget"] == 0.3
                    and r["reference"] == "random" and r["metric"] == "t2i" and r["category"] is None)
        self.assertEqual(main["matched_k"], 16)
        self.assertEqual(main["reference_id"], "random-16")
        random = [r["t2i"] for r in report["random_runs"] if r["cloud_calls"] == 16]
        self.assertAlmostEqual(main["reference_mean"], np.mean(random))

    def test_invalid_random_masks_fail(self):
        path = self.replay / "random_masks.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
        with self.assertRaisesRegex(ValueError, "missing random"):
            summary.compute(self.replay)
        rows[-1]["cloud_indices"][0] = rows[-1]["cloud_indices"][1]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "duplicate random"):
            summary.compute(self.replay)

    def test_cli_report(self):
        out = self.root / "summary"
        python = sys.executable
        if importlib.util.find_spec("matplotlib") is None:
            python = str(ROOT / ".venv-eval/bin/python")
            self.assertTrue(Path(python).is_file(), f"Matplotlib unavailable and missing eval interpreter {python}")
        subprocess.run([python, str(ROOT / "scripts/summarize_router.py"),
                        "--replay", str(self.replay), "--out", str(out), "--draws", "10000", "--seed", "20261225"],
                       check=True, cwd=self.root, capture_output=True, timeout=60)
        data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(data["metadata"]["draws"], 10000)
        self.assertEqual(data["metadata"]["seed"], 20261225)
        for key in ("methods", "random_runs", "by_category", "comparisons"):
            with (out / f"{key}.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), len(data[key]))
        md = (out / "summary.md").read_text(encoding="utf-8")
        for text in ("30%", "直接路由", "HPS 级联", "跨类别同组", "10,000", "95%"):
            self.assertIn(text, md)
        for name in ("quality_vs_cloud.png", "paired_deltas.png"):
            self.assertTrue((out / name).read_bytes().startswith(b"\x89PNG"))


if __name__ == "__main__":
    unittest.main()
