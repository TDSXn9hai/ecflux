"""CPU-only tests for router label construction and scoring."""

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.labels import METRICS, make_labels  # noqa: E402
from scripts import build_router_labels as builder  # noqa: E402


class BuildRouterLabelsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"

    def arguments(self, **inputs):
        args = ["--config", str(ROOT / "configs/router.yaml"), "--out", str(self.out)]
        for name, rows in inputs.items():
            path = self.root / f"{name}.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            args.extend([f"--{name}", str(path)])
        return args + ["--set", "labels.norm=none"]

    def read_output(self):
        return [json.loads(line) for line in (self.out / "labels.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_legacy_prompt_only_and_geneval(self):
        args = self.arguments(
            edge=[dict(prompt="cup", clip=1, hps=0.25)], cloud=[dict(prompt="cup", clip=3, hps=0.5)],
            geneval_edge=[dict(prompt="cup", correct=True), dict(prompt="cup", correct=False)],
            geneval_cloud=[dict(prompt="cup", correct=True)],
        )
        with contextlib.redirect_stdout(io.StringIO()):
            builder.main(args)
        self.assertEqual(self.read_output(), [dict(prompt="cup", clip_edge=1, clip_cloud=3, hps_edge=0.25,
                                                  hps_cloud=0.5, geneval_edge=0.5, geneval_cloud=1,
                                                  gap=2.75, label=1)])
        manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["inputs"]["geneval_edge"]["rows"], 2)

    def test_t2i_cli_identity_manifest_and_skips(self):
        first = dict(prompt="same prompt", prompt_id="a", category="color", split="train")
        second = dict(first, prompt_id="b", category="shape", split="dev")
        args = self.arguments(
            t2icompbench_edge=[dict(first, score=0.25, metric="t2icompbench", model_id="edge", n_images=2),
                              dict(second, score=0.75), dict(first, prompt_id="edge-only", score=0.25)],
            t2icompbench_cloud=[dict(second, t2icompbench=0.5), dict(first, score=0.75),
                               dict(first, prompt_id="cloud-only", score=0.25)],
        )
        result = subprocess.run([sys.executable, str(ROOT / "scripts/build_router_labels.py"), *args],
                                cwd=self.root, capture_output=True, text=True, timeout=30, check=True)
        self.assertIn("2 prompts, skipped_edge_only=1, skipped_cloud_only=1", result.stdout)
        self.assertEqual(self.read_output(), [dict(first, t2icompbench_edge=0.25, t2icompbench_cloud=0.75,
                                                  gap=0.5, label=1),
                                              dict(second, t2icompbench_edge=0.75, t2icompbench_cloud=0.5,
                                                   gap=-0.25, label=0)])
        manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["inputs"], {
            name: {"path": str(self.root / f"{name}.jsonl"), "rows": 3}
            for name in ("t2icompbench_edge", "t2icompbench_cloud")
        })
        self.assertEqual(manifest["output_rows"], 2)
        self.assertEqual(manifest["metrics"], ["t2icompbench"])
        self.assertEqual(manifest["skipped_edge_only"], 1)
        self.assertEqual(manifest["skipped_cloud_only"], 1)
        self.assertEqual(manifest["labels"], dict(weights=dict.fromkeys(METRICS, 1.0), norm="none",
                                                  threshold=0.0, threshold_mode="value"))

    def test_mixed_metric_subsets_only_emit_paired_values(self):
        first, second, third = ({"prompt": prompt} for prompt in ("a", "b", "c"))
        args = self.arguments(
            edge=[dict(first, clip=1, hps=9), dict(second, hps=1)],
            cloud=[dict(first, clip=3), dict(second, hps=4)],
            t2icompbench_edge=[dict(second, score=1), dict(third, score=4)],
            t2icompbench_cloud=[dict(second, score=5), dict(third, score=2)],
        )
        with contextlib.redirect_stdout(io.StringIO()):
            builder.main(args)
        rows = self.read_output()
        self.assertEqual([row["gap"] for row in rows], [2.0, 7.0, -2.0])
        self.assertNotIn("hps_edge", rows[0])
        self.assertNotIn("clip_edge", rows[1])
        self.assertNotIn("clip_cloud", rows[2])

    def test_duplicate_keys(self):
        for field in ("prompt", "prompt_id"):
            with self.subTest(field=field):
                first = dict(prompt="a", score=1)
                second = dict(first)
                if field == "prompt_id":
                    first["prompt_id"] = second["prompt_id"] = "id"
                    second["prompt"] = "b"
                args = self.arguments(t2icompbench_edge=[first, second], t2icompbench_cloud=[first])
                with self.assertRaisesRegex(ValueError, f"duplicate key .*{field}"):
                    builder.main(args)

    def test_identity_fields_disagree(self):
        row = dict(prompt="cup", prompt_id="id", category="color", split="train", score=1)
        for field in ("prompt", "category", "split"):
            with self.subTest(field=field):
                args = self.arguments(t2icompbench_edge=[row], t2icompbench_cloud=[dict(row, **{field: "other"})])
                with self.assertRaisesRegex(ValueError, f"identity mismatch .*{field}"):
                    builder.main(args)

    def test_non_finite_scores_are_rejected_even_for_unmatched_keys(self):
        for score in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(score=score):
                args = self.arguments(t2icompbench_edge=[dict(prompt="a", score=score)],
                                      t2icompbench_cloud=[dict(prompt="b", score=0.5)])
                with self.assertRaisesRegex(ValueError, "finite numeric score"):
                    builder.main(args)

    def test_no_common_records(self):
        args = self.arguments(edge=[dict(prompt="a", prompt_id="edge", clip=1)],
                              cloud=[dict(prompt="a", prompt_id="cloud", clip=2)])
        with self.assertRaisesRegex(ValueError, "no common records: 0 prompts, skipped_edge_only=1, skipped_cloud_only=1"):
            builder.main(args)

    def test_no_paired_metrics(self):
        args = self.arguments(edge=[dict(prompt="a", clip=1)], cloud=[dict(prompt="a", hps=2)])
        with self.assertRaisesRegex(ValueError, "no paired quality metrics"):
            builder.main(args)


class PairedLabelsTest(unittest.TestCase):
    seeds = [704, 701, 702, 703]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.prompts = [
            dict(prompt_id="z", prompt="same", category="color", split="train", group_id="group-z"),
            dict(prompt_id="a", prompt="same", category="shape", split="train", group_id="group-z"),
            dict(prompt_id="t", prompt="test", category="color", split="test", group_id=0),
            dict(prompt_id="d", prompt="dev", category="shape", split="dev", group_id="group-d"),
            dict(prompt_id="c", prompt="calib", category="color", split="calib", group_id="group-c"),
        ]
        self.manifest = self.root / "prompts.jsonl"
        self.write(self.manifest, self.prompts)
        self.args = ["--prompts", str(self.manifest), "--out", str(self.out)]
        for source in ("pairs", "bench", "aux"):
            self.args.extend([f"--{source}", str(self.root / source)])
        self.args.extend(["--seeds", *map(str, self.seeds)])
        # The two training prompts have the same text. One gains on only one seed, the other ties.
        cloud = {"z": [1, 0.25, 0.5, 0.5], "a": [0.75, 0.25, 1, 0],
                 "d": [0.25] * 4, "c": [0.625] * 4, "t": [0.875] * 4}
        for side in ("edge", "cloud"):
            pairs, aux = [], []
            bench = {"color": [], "shape": []}
            for prompt in self.prompts:
                pid = prompt["prompt_id"]
                for i, seed in enumerate(self.seeds):
                    key = dict(prompt_id=pid, seed=seed, model_id=side,
                               image_sha256=f"{side}-{pid}-{seed}")
                    pairs.append(dict(key, prompt=prompt["prompt"], category=prompt["category"],
                                      split=prompt["split"], status="ok", model_fingerprint=side))
                    value = cloud[pid][i] if side == "cloud" else 0.5
                    bench[prompt["category"]].append(dict(key, score=value))
                    aux.append(dict(key, hps=0.1 if side == "cloud" else 0.9, clip=seed + (10 if side == "edge" else 0)))
            for shard in range(2):
                self.write(self.root / "pairs" / side / f"shard-{shard}" / "index.jsonl", pairs[shard::2])
            for category, rows in bench.items():
                self.write(self.root / "bench" / side / category / "per_image.jsonl", reversed(rows))
            self.write(self.root / "aux" / side / "per_image.jsonl", aux[4:] + aux[:4])

    def write(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def build(self, *splits):
        with contextlib.redirect_stdout(io.StringIO()):
            builder.main([*self.args, "--splits", *splits])
        return builder.read_jsonl(self.out / "labels.jsonl"), builder.read_jsonl(self.out / "requests.jsonl")

    def test_raw_paired_gain_and_request_schema(self):
        self.args.extend(["--set", "labels.threshold=10", "labels.norm=zscore"])
        labels, requests = self.build("train", "dev", "calib")
        self.assertEqual([(r["prompt_id"], r["gap"], r["label"]) for r in labels],
                         [("z", 0.0625, 1), ("a", 0, 0), ("d", -0.25, 0), ("c", 0.125, 1)])
        self.assertEqual(labels[0], dict(prompt_id="z", prompt="same", category="color", split="train",
                                         gap=0.0625, label=1))
        self.assertEqual([(r["prompt_id"], r["seed"]) for r in requests],
                         [(pid, seed) for pid in ("z", "a", "d", "c") for seed in self.seeds])
        self.assertEqual(requests[1], dict(self.prompts[0], seed=701, score_edge=0.5, score_cloud=0.25,
                                           hps_edge=0.9, hps_cloud=0.1, clip_edge=711, clip_cloud=701))
        self.assertEqual(requests[4]["group_id"], "group-z")
        self.assertEqual((labels, requests), self.build("train", "dev", "calib"))

    def test_test_split_cli_uses_full_manifest(self):
        subprocess.run([sys.executable, str(ROOT / "scripts/build_router_labels.py"), *self.args, "--splits", "test"],
                       cwd=self.root, capture_output=True, text=True, timeout=30, check=True)
        self.assertEqual(builder.read_jsonl(self.out / "labels.jsonl"),
                         [dict(prompt_id="t", prompt="test", category="color", split="test", gap=0.375, label=1)])
        requests = builder.read_jsonl(self.out / "requests.jsonl")
        self.assertEqual([r["seed"] for r in requests], self.seeds)
        self.assertEqual([r["group_id"] for r in requests], [0] * len(self.seeds))

    def test_all_sources_require_exact_coverage(self):
        for name in ("pairs/edge/shard-1/index.jsonl", "bench/cloud/color/per_image.jsonl",
                     "aux/edge/per_image.jsonl"):
            path = self.root / name
            rows = builder.read_jsonl(path)
            row = rows[0]
            for changed, error in ((rows[1:], "missing"), (rows + [row], "duplicate"),
                                   (rows + [dict(row, seed=999)], "unexpected seed"),
                                   (rows + [dict(row, prompt_id="unknown")], "unknown prompt_id"),
                                   ([dict(row, model_id="other"), *rows[1:]], "model_id mismatch"),
                                   ([dict(row, seed=True), *rows[1:]], "invalid pair key"),
                                   ([dict(row, image_sha256="wrong"), *rows[1:]], "image_sha256 mismatch")):
                with self.subTest(name=name, error=error):
                    self.write(path, changed)
                    with self.assertRaisesRegex(ValueError, error):
                        self.build("train", "dev", "calib")
                    self.assertFalse(self.out.exists())
            self.write(path, rows)

    def test_reject_incompatible_metadata_and_scores(self):
        for name, changes, error in (
            ("pairs/cloud/shard-0/index.jsonl", {"split": "test"}, "split mismatch"),
            ("pairs/cloud/shard-0/index.jsonl", {"status": "failed"}, "status"),
            ("aux/cloud/per_image.jsonl", {"error": "failed to decode"}, "status"),
            ("pairs/cloud/shard-0/index.jsonl", {"model_fingerprint": "different"}, "model_fingerprint"),
            ("bench/edge/shape/per_image.jsonl", {"image_sha256": None}, "image_sha256 mismatch"),
            ("bench/edge/shape/per_image.jsonl", {"prompt": "other"}, "prompt mismatch"),
            ("bench/edge/shape/per_image.jsonl", {"metric": "clip"}, "t2icompbench"),
            ("bench/edge/shape/per_image.jsonl", {"score": float("nan")}, "finite numeric score"),
            ("aux/cloud/per_image.jsonl", {"category": "other"}, "category mismatch"),
            ("aux/cloud/per_image.jsonl", {"group_id": "other"}, "group_id mismatch"),
            ("aux/cloud/per_image.jsonl", {"hps": float("inf")}, "finite numeric score"),
            ("aux/cloud/per_image.jsonl", {"clip": False}, "finite numeric score"),
            ("aux/cloud/per_image.jsonl", {"clip": None}, "finite numeric score"),
        ):
            with self.subTest(name=name, changes=changes):
                path = self.root / name
                rows = builder.read_jsonl(path)
                self.write(path, [dict(rows[0], **changes), *rows[1:]])
                with self.assertRaisesRegex(ValueError, error):
                    self.build("train", "dev", "calib")
                self.assertFalse(self.out.exists())
                self.write(path, rows)

    def test_manifest_and_selection_validation(self):
        with self.assertRaisesRegex(ValueError, "separately"):
            self.build("train", "test")
        with self.assertRaisesRegex(ValueError, "duplicate splits"):
            self.build("train", "train")
        self.write(self.manifest, [*self.prompts, self.prompts[0]])
        with self.assertRaisesRegex(ValueError, "duplicate prompt_id"):
            self.build("train")
        self.write(self.manifest, [dict(self.prompts[0], group_id=""), *self.prompts[1:]])
        with self.assertRaisesRegex(ValueError, "group_id"):
            self.build("train")
        self.write(self.manifest, self.prompts)
        self.args.append("701")
        with self.assertRaisesRegex(ValueError, "seeds"):
            self.build("train")

    def test_reject_mixed_or_incomplete_cli(self):
        for args in (self.args, [*self.args, "--splits", "train", "--edge", "legacy.jsonl"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                builder.main(args)
        self.assertFalse(self.out.exists())


class MakeLabelsTest(unittest.TestCase):
    def test_cloud_minus_edge_and_zscore_direction(self):
        self.assertEqual(METRICS[:3], ("clip", "hps", "geneval"))
        for metrics in (METRICS[:3], ("t2icompbench",)):
            with self.subTest(metrics=metrics):
                rows = [{f"{metric}_{side}": value for metric in metrics
                         for side, value in (("edge", 3), ("cloud", cloud))} for cloud in (1, 3, 5)]
                labels, gap = make_labels(rows, norm="none")
                np.testing.assert_array_equal(gap, np.array([-2, 0, 2]) * len(metrics))
                np.testing.assert_array_equal(labels, [0, 0, 1])
                labels, gap = make_labels(rows)
                np.testing.assert_allclose(gap, np.array([-2, 0, 2]) * len(metrics) / (np.sqrt(8 / 3) + 1e-8))
                np.testing.assert_array_equal(labels, [0, 0, 1])

    def test_partial_zscore_and_legacy_default(self):
        rows = [dict(clip_edge=1, clip_cloud=3), dict(hps_edge=3, hps_cloud=4),
                dict(clip_edge=2, clip_cloud=8)]
        _, gap = make_labels(rows, allow_partial=True)
        np.testing.assert_allclose(gap, np.array([-2, 0, 2]) / (2 + 1e-8))
        _, legacy_gap = make_labels(rows)
        np.testing.assert_array_equal(legacy_gap, [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
