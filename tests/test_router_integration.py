"""CPU integration of the paired router experiment, with synthetic images and scores."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router import pairs  # noqa: E402
from scripts import build_router_labels, replay_router, score_router_pairs, train_router  # noqa: E402

SEEDS = [701, 702, 703, 704]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), encoding="utf-8")


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def small_inventory():
    rows = []
    for split, n in (("train", 6), ("dev", 4), ("calib", 6), ("test", 5)):
        for i in range(n):
            pid = f"{split}-{i}"
            # Two related test prompts share a bootstrap group.
            group = "test-0" if pid == "test-2" else pid
            rows.append(dict(prompt_id=pid, prompt=f"two {split} cups with item {i}", split=split,
                             category="color" if i % 2 == 0 else "shape", group_id=group, official_idx=i))
    return rows


def fake_image(prompt, seed, model):
    # The three channels encode T2I, HPS and CLIP. Cloud gains average to +1/8, -1/8 or zero.
    i = int(prompt.split()[-1])
    quality = 32 if i % 2 == 0 else 64
    if model == "cloud":
        quality += (16, -16, 0)[i % 3] + (3, 1, -1, -3)[seed - 701]
    return Image.new("RGB", (4, 4), (quality, 32 + i * 8 + seed - 701, len(prompt) + int(model == "cloud")))


class RouterIntegrationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prompts = self.root / "prompts.jsonl"
        write_rows(self.prompts, small_inventory())
        self.rows = pairs.read_prompt_jsonl(self.prompts)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def generate_and_score(self, model):
        jobs = [job for split in pairs.SPLITS for job in pairs.build_jobs(self.rows, split, SEEDS, False, 0, 1)]
        for shard in range(2):
            selected = jobs[shard::2]
            options = dict(out=self.root / "pairs", model_id=model, model_fingerprint=f"fake-{model}",
                           generation_config=dict(height=4, width=4, device="cpu"), shard_id=shard, num_shards=2)
            generated = pairs.run_pair_shard(selected, lambda p, s: fake_image(p, s, model), **options)
            self.assertEqual(generated, (len(selected), 0))
            self.assertEqual(pairs.validate_pair_index(selected, **options), len(selected))

        bench, aux = defaultdict(list), []
        for split in pairs.SPLITS:
            staging = self.root / "stage" / split
            staged = score_router_pairs.stage(prompts=self.prompts, pairs_root=self.root / "pairs",
                                              out=staging, model_id=model, split=split, seeds=SEEDS)
            for category in staged["categories"]:
                directory = staging / model / category
                mapping = directory / "mapping.jsonl"
                responses = []
                for record in read_rows(mapping):
                    with Image.open(record["sample_path"]) as image:
                        red, green, blue = image.getpixel((0, 0))
                    responses.append(dict(question_id=record["question_id"], answer=red / 128))
                    aux.append(dict(record, hps=green / 128, clip=blue / 128))
                scores = directory / "answers.json"
                scores.write_text(json.dumps(responses[::-1]), encoding="utf-8")
                score_router_pairs.attach(mapping=mapping, scores=scores, out=directory, metric="t2icompbench")
                bench[category].extend(read_rows(directory / "per_image.jsonl"))
        for category, records in bench.items():
            write_rows(self.root / "bench" / model / category / "per_image.jsonl", reversed(records))
        write_rows(self.root / "aux" / model / "per_image.jsonl", reversed(aux))

    def build_labels(self, *splits):
        out = self.root / ("heldout" if splits == ("test",) else "development")
        build_router_labels.main([
            "--prompts", str(self.prompts), "--pairs", str(self.root / "pairs"),
            "--bench", str(self.root / "bench"), "--aux", str(self.root / "aux"),
            "--seeds", *map(str, SEEDS), "--splits", *splits, "--out", str(out),
        ])
        labels = read_rows(out / "labels.jsonl")
        ids = [r["prompt_id"] for r in self.rows if r["split"] in splits]
        self.assertEqual([r["prompt_id"] for r in labels], ids)
        for label in labels:
            gap = (0.125, -0.125, 0.0)[int(label["prompt_id"].split("-")[-1]) % 3]
            self.assertEqual((label["gap"], label["label"]), (gap, int(gap > 0)))
        requests = read_rows(out / "requests.jsonl")
        self.assertEqual([(r["prompt_id"], r["seed"]) for r in requests],
                         [(pid, seed) for pid in ids for seed in SEEDS])
        for request in requests:
            seed = request["seed"]
            i = int(request["prompt_id"].split("-")[-1])
            delta = (16, -16, 0)[i % 3] + (3, 1, -1, -3)[seed - 701]
            self.assertEqual(request["score_cloud"] - request["score_edge"], delta / 128)
            self.assertEqual(request["hps_edge"], (32 + 8 * i + seed - 701) / 128)
        return out

    def fit(self, development):
        out = self.root / "training"
        embeddings = torch.tensor([[len(r["prompt"]), int(r["prompt"][-1])] for r in self.rows],
                                  dtype=torch.float32)
        with patch.object(train_router, "pooled_embeddings", return_value=embeddings), \
                patch("ecflux.router.train.logger.info"):
            train_router.main([
                "--config", str(ROOT / "configs/router_20261225.yaml"), "--out", str(out),
                "--prompts", str(self.prompts), "--labels", str(development / "labels.jsonl"),
                "--features", "emb+struct", "--set", "device=cpu", "router.hidden=8",
                "router.batch_size=3", "router.epochs=2", f"paths.student_pipeline={self.root / 'stub'}",
            ])
        manifest = json.loads((out / "manifest.json").read_bytes())
        self.assertEqual(manifest["prompts_sha256"], pairs.sha256_file(self.prompts))
        self.assertEqual(manifest["labels_sha256"], pairs.sha256_file(development / "labels.jsonl"))
        self.assertEqual({m["objective"] for m in manifest["models"]}, {"bce", "regression"})
        for model in manifest["models"]:
            self.assertEqual(model["selection"]["split"], "dev")
            self.assertEqual(pairs.sha256_file(out / model["checkpoint"]), model["sha256"])
        return out / "predictions.jsonl"

    def test_paired_experiment(self):
        for model in ("edge", "cloud"):
            self.generate_and_score(model)
        # A stale image digest in otherwise complete scores must stop the pipeline.
        aux = self.root / "aux/cloud/per_image.jsonl"
        records = read_rows(aux)
        write_rows(aux, [*records[:-1], dict(records[-1], image_sha256="0" * 64)])
        with self.assertRaisesRegex(ValueError, "image_sha256 mismatch"):
            self.build_labels("train", "dev", "calib")
        write_rows(aux, records)
        development = self.build_labels("train", "dev", "calib")
        predictions = self.fit(development)
        run = self.root / "replay"
        frozen = replay_router.calibrate(predictions, development / "requests.jsonl", run)
        self.assertEqual(set(frozen["calib_prompt_ids"]), {r["prompt_id"] for r in self.rows if r["split"] == "calib"})
        for policy in frozen["policies"]:
            self.assertLessEqual(policy["calib_cloud_calls"], policy["calib_cloud_limit"])
        digest = pairs.sha256_file(run / "thresholds.json")
        heldout = self.build_labels("test") / "requests.jsonl"
        policies = replay_router.replay(predictions, heldout, run, random_repeats=3)
        self.assertEqual(digest, pairs.sha256_file(run / "thresholds.json"))
        self.check_routes(run, heldout, policies)
        self.check_report(run)

    def check_routes(self, run, heldout, policies):
        expected = {(r["prompt_id"], r["seed"]): r for r in read_rows(heldout)}
        self.assertEqual({p["strategy"] for p in policies}, {"direct", "cascade", "random", "edge", "cloud"})
        counts = {p["cloud_calls"] for p in policies if p["strategy"] in ("direct", "cascade")}
        random = Counter(p["cloud_calls"] for p in policies if p["strategy"] == "random")
        self.assertEqual(random, {k: 3 for k in counts})
        coverage, calls = defaultdict(set), Counter()
        for row in replay_router.iter_routes(run):
            policy = row["policy_id"]
            key = row["prompt_id"], row["seed"]
            self.assertNotIn(key, coverage[policy])
            coverage[policy].add(key)
            calls[policy] += row["cloud_called"]
            side = "cloud" if row["cloud_called"] else "edge"
            for metric in ("score", "hps", "clip"):
                self.assertEqual(row[metric], expected[key][f"{metric}_{side}"])
        for policy in policies:
            self.assertEqual(coverage[policy["policy_id"]], expected.keys())
            self.assertEqual(calls[policy["policy_id"]], policy["cloud_calls"])

    def check_report(self, run):
        out = self.root / "report"
        python = ROOT / ".venv-eval/bin/python"
        result = subprocess.run(
            [str(python) if python.exists() else sys.executable, "-B", str(ROOT / "scripts/summarize_router.py"),
             "--replay", str(run), "--out", str(out), "--draws", "32", "--seed", "20261225"],
            cwd=self.root, capture_output=True, text=True, timeout=60,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(self.root / "matplotlib")),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((out / "summary.json").read_bytes())
        self.assertEqual(report["metadata"]["n"], 20)
        self.assertEqual(report["metadata"]["groups"], 4)
        self.assertEqual(report["metadata"]["generation_seeds"], SEEDS)
        edge = next(r for r in report["methods"] if r["strategy"] == "edge")
        self.assertEqual(edge["t2i"], (0.25 + 0.5) / 2)
        for name in ("methods", "by_category", "random_runs", "comparisons"):
            with (out / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
                self.assertGreater(len(report[name]), 0)
                self.assertEqual(len(list(csv.DictReader(stream))), len(report[name]))
        text = (out / "summary.md").read_text(encoding="utf-8")
        for name in ("quality_vs_cloud.png", "paired_deltas.png"):
            self.assertIn(name, text)
            with Image.open(out / name) as image:
                self.assertEqual(image.format, "PNG")
                image.verify()


if __name__ == "__main__":
    unittest.main()
