"""CPU-only fixtures for the standalone run manifest and resource accounting."""

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import router_run_manifest as manifest  # noqa: E402


def digest(data):
    return hashlib.sha256(data).hexdigest()


class RunManifestTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.snapshot = manifest.Snapshot(self.root, True)
        repo = patch.object(manifest, "REPO", self.root)
        repo.start()
        self.addCleanup(repo.stop)
        self.primary = dict(objective="bce", features="emb+struct", train_seed=42, budget=0.3)
        self.sampling = dict(width=512, height=512, steps=20, guidance_scale=4.0)
        self.config = self.write(manifest.CONFIG, dict(collab=self.sampling, labels={"norm": "none"},
                                 experiment=dict(primary=self.primary, seeds=[1], budgets=[0.3], train_seeds=[42],
                                                 bootstrap={}, edge_transformer="test")))
        self.write("configs/base.yaml", dict(device="cuda", dtype="bf16", data=dict(max_sequence_length=512)))

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(value, list):
            value = "".join(json.dumps(r) + "\n" for r in value)
        elif isinstance(value, dict):
            value = json.dumps(value) + "\n"
        path.write_text(value, encoding="utf-8")
        return digest(value.encode())

    def test_node_only_uses_complete_samples(self):
        data = (b"time_bjt,gpu,util_percent,used_mib,power_w\n"
                b"2026-12-25T14:00:00+08:00,0,10,100,22\n"
                b"2026-12-25T14:00:00+08:00,1,40,200,33\n"
                b"2026-12-25T14:00:05+08:00,0,90,300,44\n")
        gpu0, gpu1, node = manifest.sample_usage(data)
        self.assertEqual((gpu0["mean_util_percent"], gpu1["samples"]), (50, 1))
        self.assertEqual((node["mean_util_percent"], node["mean_power_w"], node["peak_used_mib"]), (25, 55, 200))
        self.assertEqual(node["incomplete_samples"], 1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            manifest.sample_usage(data + data.splitlines()[-1])
        with self.assertRaisesRegex(ValueError, "util_percent"):
            manifest.sample_usage(data.replace(b",90,", b",nan,"))

    def test_command_union_per_gpu_and_wall(self):
        def command(name, gpu, second, duration, rc=0):
            return dict(task=name, gpu=gpu, start=f"2026-12-25T15:00:{second:02}+08:00",
                        seconds=duration, returncode=rc)

        self.write("commands.jsonl", [
            command("test-edge-color", "2", 0, 10),
            command("test-cloud-color", "3", 5, 10),
            command("test-edge-aux", "2", 8, 4, 1),
            command("live", "2,3", 10, 10),
            command("train", "", 15, 10),
        ])
        rows, _ = manifest.command_usage(self.snapshot)
        by_stage = {r["stage"]: r for r in rows}
        self.assertEqual(by_stage["scoring"]["wall_s"], 15)
        self.assertEqual(by_stage["scoring"]["gpu_s"], 22)
        self.assertEqual(by_stage["scoring"]["failures"], 1)
        self.assertEqual(by_stage["all"]["gpu_s"], 35)
        self.assertEqual(by_stage["all"]["wall_s"], 25)
        self.assertEqual(by_stage["live"]["gpu_s"], 20)

    def test_generation_ignores_reuse_and_verifies_audit(self):
        relative = "pairs/edge/shard-0/index.jsonl"
        args = (self.snapshot, "development", "edge",
                dict(seeds=[1, 2], config={}, model_fingerprints={}), {})
        record = dict(model_id="edge", model_fingerprint="model", generation_config={}, status="ok", prompt_id="p")
        runtime = dict(gpu="1", load_s=2, seconds=3, peak_allocated_bytes=100, peak_reserved_bytes=120)
        sha = self.write("development/" + relative, [dict(record, seed=1, runtime=runtime),
                                                   dict(record, seed=2, runtime={"reused_from": "pilot.png"})])
        audit = dict(side="edge", split="development", n=2, new=1, reused=1, input_sha256="missing",
                     index_sha256={relative: sha}, model_fingerprint="model", generation_config={},
                     peak_allocated_bytes=100, peak_reserved_bytes=120, observed_gpus=["1"],
                     generation_seconds=3, load_seconds=2)
        self.write("development/audit_edge.json", audit)
        row = manifest.generation(*args)
        self.assertEqual((row["gpu_s"], row["load_gpu_s"], row["new"], row["reused"]), (3, 2, 1, 1))
        for field, value in (("new", 2), ("generation_seconds", 5), ("index_sha256", {})):
            with self.subTest(field=field):
                self.write("development/audit_edge.json", dict(audit, **{field: value}))
                with self.assertRaisesRegex(ValueError, field):
                    manifest.generation(*args)

    def test_live_wall_excludes_nested_event_time(self):
        record = dict(prompt_id="a", policy_id="cloud", status="ok", latency_s=4, cloud_gpu_s=3, cloud_generate_s=3.5)
        self.write("live/routes.jsonl", [dict(record, seed=1), dict(record, seed=2, status="failed", latency_s=1)])
        self.write("live/summary.json", dict(policies=[dict(policy_id="cloud", n=2, failures=1)]))
        rows = manifest.live_usage(self.snapshot, {"concurrency": 1})
        self.assertEqual((rows[-1]["wall_s"], rows[-1]["failures"]), (5, 1))
        self.write("live/routes.jsonl", [dict(record, seed=1)] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            manifest.live_usage(self.snapshot, {})

    def test_partial_ignores_only_unfinished_log_tail(self):
        self.write("log", '{"n": 1}\n{"n":')
        self.assertEqual(list(self.snapshot.rows("log", log=True)), [{"n": 1}])
        self.assertEqual(self.snapshot.files["log"]["sha256"], digest(b'{"n": 1}\n'))
        with self.assertRaisesRegex(ValueError, "log:2"):
            list(manifest.Snapshot(self.root, False).rows("log", log=True))
        self.write("log", '{"n": 1}\n{"n":\n')
        with self.assertRaisesRegex(ValueError, "log:2"):
            list(self.snapshot.rows("log", log=True))

    def test_partial_exports_and_preserves_outputs_on_failed_checks(self):
        report = manifest.run(self.root, partial=True)
        self.assertTrue(report["partial"])
        self.assertIn("live/summary.json", report["pending"])
        path = self.root / "run_manifest.json"
        previous = path.read_bytes()
        for name in ("resources.csv", "resources.md"):
            self.assertEqual(digest((self.root / name).read_bytes()), report["resource_sha256"][name])
        with (self.root / "resources.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), len(report["resources"]))
        with self.assertRaisesRegex(ValueError, "incomplete run"):
            manifest.run(self.root)
        self.write("models/predictions.jsonl", "modified\n")
        self.write("replay/frozen.json", {"models/predictions.jsonl": "0" * 64})
        with self.assertRaisesRegex(ValueError, "SHA256"):
            manifest.run(self.root, partial=True)
        self.assertEqual(path.read_bytes(), previous)

    def test_complete_fixture_and_threshold_conflict(self):
        self.write("gpu.csv", "time_bjt,gpu,util_percent,used_mib,power_w\n2026-12-25T14:00:00+08:00,0,80,16,22\n")
        self.write("commands.jsonl", [dict(task="live", start="2026-12-25T14:00:00+08:00", seconds=3,
                                           gpu="0,1", returncode=0)])
        weight = self.write("weights/model", "abc")
        self.write("weights/MODEL_MANIFEST.tsv", "3\tmodel\n")
        self.write("weights/MODEL_SHA256SUMS", f"{weight}  model\n")
        self.write("weights/router-models-receipt.json", {"4b": dict(files={"model": dict(size=3, sha256=weight)})})
        prompts = [dict(split=s, prompt_id=s, group_id=s, prompt="text", category="color") for s in ("calib", "test")]
        inventory = self.write("data_v3/prompts.jsonl", prompts)
        latency = self.write("data_v3/latency_prompts.jsonl", prompts[1:])
        self.write("data_v3/split_manifest.json", dict(
            version=3, inventory_sha256=inventory, latency_sha256=latency, source_sha256={}, generation_seeds=[1],
            categories=["color"], split_counts=dict(calib=1, test=1),
            sampling_table_sha256=self.write("data_v3/sampling_table.json", "test"),
            isolation_audit_sha256=self.write("data_v3/isolation_audit.json", "test")))
        config = dict(self.sampling, dtype="bf16", max_sequence_length=512)
        labels = {}
        for split, prompt in zip(manifest.SPLITS, prompts):
            for side in manifest.SIDES:
                self.write(f"{split}/generation_{side}.json", dict(input_sha256=inventory, config_sha256=self.config,
                                                                  seeds=[1], expected=1, shards=1))
                name = f"pairs/{side}/shard-0/index.jsonl"
                record = dict(prompt, model_id=side, status="ok", seed=1, model_fingerprint=side,
                              generation_config=dict(config, device="cuda"), runtime={"reused_from": "pilot"})
                index = self.write(f"{split}/{name}", [record])
                self.write(f"{split}/audit_{side}.json", dict(
                    side=side, split=split, input_sha256=inventory, index_sha256={name: index}, n=1, new=0, reused=1,
                    observed_gpus=[], model_fingerprint=side, generation_config=record["generation_config"],
                    peak_allocated_bytes=0, peak_reserved_bytes=0, load_seconds=0, generation_seconds=0))
                folder = f"{split}/bench/{side}/color"
                self.write(f"{split}/aux/{side}/per_image.jsonl", [record])
                self.write(f"{folder}/summary.json", dict(
                    metric="t2icompbench", verified=True, category="color", seeds=[1], model_id=side, official_mean=0.5,
                    n_images=1, evaluator_sha256={}, components=[], checks={},
                    mapping_sha256=self.write(f"{folder}/mapping.jsonl", [record]),
                    per_image_sha256=self.write(f"{folder}/per_image.jsonl", [record])))
            labels[split] = self.write(f"{split}/labels/labels.jsonl", [prompt])
            self.write(f"{split}/labels/requests.jsonl", [prompt])
            self.write(f"{split}/labels/manifest.json", dict(prompts_sha256=inventory, seeds=[1],
                       model_fingerprints=dict(edge="edge", cloud="cloud"), output_rows=1, request_rows=1))
        for name in manifest.RESULTS:
            self.write(name, "placeholder")
        router = "bce/emb+struct/seed_42/router.pt"
        checkpoint = self.write(f"models/{router}", "router")
        predictions = self.write("models/predictions.jsonl", [dict(score=0.5)])
        models = self.write("models/manifest.json", dict(
            prompts_sha256=inventory, labels_sha256=labels["development"], predictions_sha256=predictions,
            models=[dict(checkpoint=router, sha256=checkpoint)]))
        self.write("classification/metrics.json", dict(labels_sha256=labels["test"], predictions_sha256=predictions))
        thresholds = self.write("replay/thresholds.json", dict(split="calib", calib_prompt_ids=["calib"],
                                policies=[dict(self.primary, strategy=s, tau=0.5, band=0.1, hps_gate=0.2)
                                          for s in ("direct", "cascade")]))
        self.write("replay/frozen.json", {"data_v3/prompts.jsonl": inventory, "models/manifest.json": models,
                   "models/predictions.jsonl": predictions, "replay/thresholds.json": thresholds,
                   f"models/{router}": checkpoint})
        live = dict(prompts_sha256=latency, router_sha256=checkpoint, generation_seeds=[1], generation_config=config,
                    concurrency=1, tau=0.5, cascade_tau=0.5, band=0.1, hps_gate=0.2)
        self.write("live/manifest.json", live)
        self.write("live/routes.jsonl", [dict(policy_id="edge", prompt_id="test", seed=1, status="ok", latency_s=2)])
        self.write("live/summary.json", dict(policies=[dict(policy_id="edge", n=1, failures=0)]))
        report = manifest.run(self.root)
        self.assertEqual(report["pending"], [])
        self.assertEqual(report["router"]["thresholds"]["direct"]["tau"], 0.5)
        self.write("live/manifest.json", dict(live, tau=0.7))
        with self.assertRaisesRegex(ValueError, "live tau"):
            manifest.run(self.root, partial=True)


if __name__ == "__main__":
    unittest.main()
