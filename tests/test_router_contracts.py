"""Minimal contract tests for the router experiment interfaces.

These tests stay CPU-only and use synthetic records or tiny callables.  They
are intentionally independent from the larger smoke tests.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from ecflux.router.collab import EdgeCloudSystem, RouteResult, summarize  # noqa: E402
from ecflux.router.pairs import PairJob, run_pair_shard, validate_pair_index  # noqa: E402
from ecflux.router.train import calibrate_threshold, roc_auc, train_router  # noqa: E402
from scripts import build_router_labels as labels_builder  # noqa: E402
from scripts import merge_router_scores as score_merger  # noqa: E402
from scripts import replay_router  # noqa: E402
from scripts import score_router_pairs as score_bridge  # noqa: E402
import collab_infer as collab_cli  # noqa: E402


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tiny_image(prompt: str, seed: int) -> Image.Image:
    value = (len(prompt) + seed) % 256
    return Image.new("RGB", (2, 2), (value, 0, 0))


class PairJobResumeContractTest(unittest.TestCase):
    def test_missing_index_record_is_regenerated_once_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "pairs"
            jobs = [
                PairJob("p0", 11, "color", "a red cup", "train"),
                PairJob("p1", 11, "shape", "a round ball", "train"),
            ]
            kwargs = dict(
                out=out,
                model_id="edge",
                model_fingerprint="f" * 64,
                generation_config={"steps": 2, "dtype": "fp32"},
            )
            self.assertEqual(run_pair_shard(jobs, tiny_image, **kwargs), (2, 0))
            index = out / "edge" / "shard-00000-of-00001" / "index.jsonl"
            records = read_jsonl(index)
            index.write_text(json.dumps(records[1]) + "\n", encoding="utf-8")

            calls: list[tuple[str, int]] = []

            def tracking(prompt: str, seed: int) -> Image.Image:
                calls.append((prompt, seed))
                return tiny_image(prompt, seed)

            self.assertEqual(run_pair_shard(jobs, tracking, **kwargs), (1, 1))
            self.assertEqual(calls, [(jobs[0].prompt, jobs[0].seed)])
            self.assertEqual(validate_pair_index(jobs, **kwargs), 2)


class T2ICompBenchAttachMergeContractTest(unittest.TestCase):
    def test_attach_aggregates_by_prompt_then_merge_preserves_categories(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mapping = root / "mapping.jsonl"
            scores = root / "scores.json"
            attached = root / "attached"
            rows = [
                {
                    "question_id": 0,
                    "prompt_id": "p1",
                    "seed": 3,
                    "category": "color",
                    "prompt": "a red cup",
                    "split": "test",
                    "model_id": "cloud",
                    "image_path": "p1-3.png",
                    "image_sha256": "a" * 64,
                    "sample_path": "samples/0.png",
                },
                {
                    "question_id": 1,
                    "prompt_id": "p1",
                    "seed": 5,
                    "category": "color",
                    "prompt": "a red cup",
                    "split": "test",
                    "model_id": "cloud",
                    "image_path": "p1-5.png",
                    "image_sha256": "b" * 64,
                    "sample_path": "samples/1.png",
                },
                {
                    "question_id": 2,
                    "prompt_id": "p2",
                    "seed": 3,
                    "category": "shape",
                    "prompt": "a round ball",
                    "split": "test",
                    "model_id": "cloud",
                    "image_path": "p2-3.png",
                    "image_sha256": "c" * 64,
                    "sample_path": "samples/2.png",
                },
            ]
            write_jsonl(mapping, rows)
            scores.write_text(
                json.dumps(
                    [
                        {"question_id": 2, "answer": "0.8"},
                        {"question_id": 0, "answer": 0.2},
                        {"question_id": 1, "answer": 0.6},
                    ]
                ),
                encoding="utf-8",
            )

            summary = score_bridge.attach(
                mapping=mapping, scores=scores, out=attached, metric="t2icompbench"
            )
            self.assertEqual(summary["metric"], "t2icompbench")
            self.assertEqual(summary["n_images"], 3)
            self.assertEqual(summary["n_prompts"], 2)
            self.assertAlmostEqual(summary["mean_score"], 0.5333333333333333)
            self.assertEqual(summary["categories"], {"color": 0.4, "shape": 0.8})

            per_prompt = read_jsonl(attached / "per_prompt.jsonl")
            self.assertEqual(
                [(row["prompt_id"], row["score"]) for row in per_prompt],
                [("p1", 0.4), ("p2", 0.8)],
            )

            color = root / "color.jsonl"
            shape = root / "shape.jsonl"
            write_jsonl(color, [per_prompt[0]])
            write_jsonl(shape, [per_prompt[1]])
            merged = root / "merged.jsonl"
            merged_summary = score_merger.merge_scores([color, shape], merged)
            self.assertEqual(merged_summary["n_inputs"], 2)
            self.assertEqual(merged_summary["n_prompts"], 2)
            self.assertEqual(merged_summary["categories"], {"color": 0.4, "shape": 0.8})
            self.assertEqual([row["prompt_id"] for row in read_jsonl(merged)], ["p1", "p2"])


class RouterLabelKeyAndPartialContractTest(unittest.TestCase):
    def test_matching_uses_prompt_id_and_keeps_partial_metric_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "labels"
            edge = root / "edge.jsonl"
            cloud = root / "cloud.jsonl"
            write_jsonl(
                edge,
                [
                    {"prompt_id": "p1", "prompt": "same", "category": "c", "split": "train", "clip": 1.0},
                    {"prompt_id": "p2", "prompt": "other", "category": "s", "split": "train", "hps": 2.0},
                    {"prompt_id": "p3", "prompt": "third", "category": "c", "split": "train", "clip": 5.0},
                ],
            )
            write_jsonl(
                cloud,
                [
                    {"prompt_id": "p3", "prompt": "third", "category": "c", "split": "train", "clip": 4.0},
                    {"prompt_id": "p1", "prompt": "same", "category": "c", "split": "train", "clip": 3.0},
                    {"prompt_id": "p2", "prompt": "other", "category": "s", "split": "train", "hps": 3.0},
                ],
            )
            args = [
                "--config",
                str(ROOT / "configs/router.yaml"),
                "--edge",
                str(edge),
                "--cloud",
                str(cloud),
                "--out",
                str(out),
                "--set",
                "labels.norm=none",
            ]
            with mock.patch("sys.stdout"):
                labels_builder.main(args)

            rows = read_jsonl(out / "labels.jsonl")
            self.assertEqual([row["prompt_id"] for row in rows], ["p1", "p2", "p3"])
            self.assertEqual([row["gap"] for row in rows], [2.0, 1.0, -1.0])
            self.assertEqual([row["label"] for row in rows], [1, 1, 0])
            self.assertNotIn("hps_edge", rows[0])
            self.assertNotIn("clip_edge", rows[1])


class TrainContractTest(unittest.TestCase):
    def test_tied_scores_have_half_auc(self) -> None:
        self.assertAlmostEqual(roc_auc(np.array([0, 1]), np.array([0.5, 0.5])), 0.5)

    def test_train_and_budget_calibration_are_cpu_usable(self) -> None:
        torch.manual_seed(0)
        model = __import__("ecflux.router.model", fromlist=["ComplexityRouter"]).ComplexityRouter(
            emb_dim=2, features="emb", hidden=4, dropout=0.0
        )
        x = torch.tensor([[-2.0, -1.0], [-1.0, -0.5], [1.0, 0.5], [2.0, 1.0]])
        y = torch.tensor([0, 0, 1, 1])
        auc = train_router(
            model,
            x,
            y,
            x,
            y,
            {"epochs": 2, "batch_size": 2, "lr": 1e-2, "seed": 0},
        )
        self.assertTrue(np.isfinite(auc))
        probabilities = model.prob(x).numpy()
        tau = calibrate_threshold(probabilities, y.numpy(), cloud_budget=0.5)
        self.assertLessEqual(float((probabilities >= tau).mean()), 0.5)


class CollabContractTest(unittest.TestCase):
    def test_modes_cascade_and_summary(self) -> None:
        calls: list[tuple[str, str, int, object]] = []

        def edge(prompt: str, seed: int, embeds: object):
            calls.append(("edge", prompt, seed, embeds))
            return "edge-image"

        def cloud(prompt: str, seed: int, embeds: object):
            calls.append(("cloud", prompt, seed, embeds))
            return "cloud-image"

        edge_system = EdgeCloudSystem(edge, cloud, mode="edge")
        cloud_system = EdgeCloudSystem(edge, cloud, mode="cloud")
        random_system = EdgeCloudSystem(edge, cloud, mode="random", random_ratio=1.0, seed=0)
        router_system = EdgeCloudSystem(edge, cloud, tau=0.0, mode="router")
        router_system.complexity = lambda prompt, result=None: (0.0, "prompt-embeds")

        results = [
            edge_system("p", seed=1),
            cloud_system("p", seed=2),
            random_system("p", seed=3),
            router_system("p", seed=4),
        ]
        self.assertEqual([result.route for result in results], ["edge", "cloud", "cloud", "cloud"])
        self.assertEqual([result.cloud_called for result in results], [False, True, True, True])
        self.assertIsNone(results[0].prob)
        self.assertEqual(results[-1].prob, 0.0)

        cascade = EdgeCloudSystem(
            edge,
            cloud,
            tau=0.5,
            band=0.1,
            cascade=True,
            hps_scorer=lambda images, prompts: [0.2],
            hps_gate=0.25,
            mode="router",
        )
        cascade.complexity = lambda prompt, result=None: (0.55, "prompt-embeds")
        cascade_result = cascade("p", seed=5)
        self.assertEqual(cascade_result.route, "cascade_cloud")
        self.assertTrue(cascade_result.cloud_called)
        summary = summarize(results + [cascade_result])
        self.assertEqual(summary["cloud_call_rate"], 0.8)
        self.assertEqual(summary["edge_calls"], 2)

    def test_cli_preserves_explicit_zero_tau(self) -> None:
        class FakeParser:
            def __init__(self, parsed_args):
                self.parsed_args = parsed_args

            def add_argument(self, *args, **kwargs):
                return None

            def parse_args(self):
                return self.parsed_args

        class FakeImage:
            def save(self, path: str) -> None:
                Path(path).write_bytes(b"image")

        captured: dict[str, object] = {}

        def fake_load_system(**kwargs):
            captured.update(kwargs)
            return object()

        with tempfile.TemporaryDirectory() as temp:
            args = SimpleNamespace(
                config=None,
                set=[],
                out=str(Path(temp) / "out"),
                prompts="prompts.txt",
                edge_transformer="edge-transformer",
                router=None,
                tau=0.0,
                band=None,
                hps_gate=None,
                rule=False,
                edge_device="cpu",
                cloud_device="cpu",
                cloud_count=None,
            )
            cfg = {
                "seed": 1,
                "dtype": "fp32",
                "paths": {
                    "student_pipeline": "student-pipeline",
                    "teacher_pipeline": "teacher-pipeline",
                },
                "data": {"max_sequence_length": 8},
                "collab": {
                    "mode": "edge",
                    "height": 8,
                    "width": 8,
                    "steps": 2,
                    "guidance_scale": 4.0,
                    "cascade": False,
                    "band": 0.0,
                    "hps_gate": 0.25,
                    "random_ratio": 0.3,
                },
            }
            with (
                mock.patch.object(collab_cli, "base_parser", return_value=FakeParser(args)),
                mock.patch.object(collab_cli, "init", return_value=cfg),
                mock.patch.object(collab_cli, "read_prompts", return_value=["p"]),
                mock.patch.object(collab_cli, "load_system", side_effect=fake_load_system),
                mock.patch.object(collab_cli, "run_requests", return_value={"n": 1}),
                mock.patch.object(collab_cli, "save_json"),
            ):
                collab_cli.main()
        self.assertEqual(captured["tau"], 0.0)


class ReplayInterfaceContractTest(unittest.TestCase):
    @staticmethod
    def pair_row(prompt_id: str, split: str, edge: float, cloud: float, hps: float) -> dict:
        return {
            "prompt_id": prompt_id,
            "prompt": f"prompt {prompt_id}",
            "category": "cat",
            "group_id": f"group-{prompt_id}",
            "split": split,
            "seed": 0,
            "score_edge": edge,
            "score_cloud": cloud,
            "hps_edge": hps,
            "hps_cloud": hps,
            "clip_edge": edge,
            "clip_cloud": cloud,
        }

    @staticmethod
    def prediction_row(prompt_id: str, split: str, score: float) -> dict:
        return {
            "prompt_id": prompt_id,
            "split": split,
            "objective": "bce",
            "features": "emb+struct",
            "train_seed": 42,
            "score": score,
        }

    def test_calibrate_replay_and_random_baseline_share_test_count(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pairs_path = root / "pairs.jsonl"
            predictions_path = root / "predictions.jsonl"
            out = root / "replay"
            pairs = [
                self.pair_row("c0", "calib", 0.1, 0.2, 0.1),
                self.pair_row("c1", "calib", 0.1, 0.3, 0.2),
                self.pair_row("c2", "calib", 0.1, 0.8, 0.3),
                self.pair_row("c3", "calib", 0.1, 0.9, 0.4),
                self.pair_row("t0", "test", 0.1, 0.5, 0.1),
                self.pair_row("t1", "test", 0.1, 0.7, 0.2),
            ]
            predictions = [
                self.prediction_row("c0", "calib", 0.1),
                self.prediction_row("c1", "calib", 0.2),
                self.prediction_row("c2", "calib", 0.8),
                self.prediction_row("c3", "calib", 0.9),
                self.prediction_row("t0", "test", 0.1),
                self.prediction_row("t1", "test", 0.9),
            ]
            write_jsonl(pairs_path, pairs)
            write_jsonl(predictions_path, predictions)

            frozen = replay_router.calibrate(predictions_path, pairs_path, out, budgets=[0.5])
            self.assertEqual(len(frozen["policies"]), 2)
            results = replay_router.replay(
                predictions_path, pairs_path, out, random_repeats=2
            )
            self.assertEqual(len(results), 6)
            self.assertEqual(
                sorted(result["cloud_calls"] for result in results if result["strategy"] == "random"),
                [1, 1],
            )
            self.assertTrue((out / "thresholds.json").is_file())
            self.assertTrue((out / "routes.jsonl.gz").is_file())
            self.assertTrue((out / "random_masks.jsonl").is_file())
            routes = list(replay_router.iter_routes(out))
            self.assertEqual(len(routes), 2 * 2 + 2 * 2 + 2 * 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
