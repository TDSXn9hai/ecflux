"""CPU-only tests for the live audit, including real runner summaries."""

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.collab import EdgeCloudSystem  # noqa: E402
from scripts import audit_router_live as audit  # noqa: E402
from scripts import benchmark_router_live as live  # noqa: E402


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class LiveAuditTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.live = self.root / "live"
        self.routes = self.live / "routes.jsonl"
        self.report = self.root / "live_audit"
        prompts = self.root / audit.PROMPTS
        rows = [dict(prompt_id=pid, prompt=pid, category="color", split="test", group_id=pid, official_idx=i)
                for i, pid in enumerate(("z", "a", "b"))]
        write_lines(prompts, rows)
        scores = {"a": 0.25, "b": 0.5, "z": 0.75}
        primary = dict(objective="bce", features="emb+struct", train_seed=42)
        predictions = [dict(primary, prompt_id=pid, score=score, split="test") for pid, score in scores.items()]
        write_lines(self.root / audit.PREDICTIONS, [dict(predictions[0], train_seed=43, score=1), *predictions])
        labels = [dict(row, seed=seed, hps_edge=0.25 if seed % 2 else 0.2)
                  for row in rows for seed in (701, 702, 703, 704)]
        write_lines(self.root / audit.LABELS, reversed(labels))
        self.thresholds = self.root / "replay/thresholds.json"
        self.thresholds.parent.mkdir()
        policies = [dict(primary, strategy="direct", budget=0.3, tau=0.5, band=0, hps_gate=None),
                    dict(primary, strategy="cascade", budget=0.3, tau=0.5, band=0.25, hps_gate=0.25)]
        self.thresholds.write_text(json.dumps(dict(split="calib", policies=policies)))
        self.live.mkdir()
        manifest = dict(prompts_sha256=hashlib.sha256(prompts.read_bytes()).hexdigest(),
                        generation_seeds=[701, 702, 703, 704], random_seeds=[0, 3], hps_version="v2.1",
                        tau=0.5, cascade_tau=0.5, band=0.25, hps_gate=0.25, objective="bce")
        (self.live / "manifest.json").write_text(json.dumps(manifest))
        system = EdgeCloudSystem(lambda p, s, e: s, lambda p, s, e: s,
                                 SimpleNamespace(features="emb+struct", extra=primary), Mock(),
                                 mode="cascade", tau=0.5, band=0.25, hps_gate=0.25,
                                 hps_scorer=lambda imgs, ps: [0.25 if imgs[0] % 2 else 0.2])

        def complexity(prompt, result):
            result.edge_encode_s = result.router_s = 0.0
            return scores[prompt], "embedding"

        system.complexity = complexity
        live.benchmark(system, live.read_requests(prompts), self.live, warmup=1, random_seeds=[0, 3])
        self.rows = read_lines(self.routes)

    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts/audit_router_live.py"),
                               "--out", str(self.root), *args], cwd=self.root, text=True,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, timeout=30)

    def fields(self, partial=False):
        write_lines(self.routes, self.rows)
        result = audit.audit(self.root, partial)
        return {d["field"] for d in result["differences"]}

    def test_complete_cli_reports_conditional_latency_and_costs(self):
        process = self.cli()
        self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
        result = json.loads((self.report / "differences.json").read_text())
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["compared"], dict(direct=12, cascade=12, hps_edge=4))
        self.assertEqual(len(result["policies"]), 8)
        cascade = result["policies"]["cascade"]
        self.assertEqual([cascade[k] for k in ("cloud_calls", "edge_calls", "hps_calls", "cascade_cloud_calls")],
                         [6, 8, 4, 2])
        self.assertEqual(cascade["by_stage"]["cloud_generate_s"]["n"], 6)
        with (self.report / "latency.csv").open() as stream:
            table = list(csv.DictReader(stream))
        hps = next(r for r in table if r["policy_id"] == "cascade" and r["condition"] == "hps_s")
        self.assertEqual(int(hps["n"]), 4)
        self.assertIn("cascade_cloud", (self.report / "latency.md").read_text())

    def test_wrong_score_threshold_hps_and_replay_route(self):
        direct = next(r for r in self.rows if r["strategy"] == "direct" and r["prompt_id"] == "b")
        direct.update(tau=0.8, router_score=0.1, decision="edge", route="edge")
        cascade = next(r for r in self.rows if r["route"] == "cascade_edge")
        cascade.update(hps_edge=0.1, route="cascade_cloud", cloud_called=True)
        self.assertTrue({"tau", "router_score", "replay.decision", "replay.route", "hps_edge",
                         "replay.cloud_called"} <= self.fields())

    def test_failures_duplicates_missing_and_timing_are_reported(self):
        self.rows[0].update(status="failed", error="edge error", failed_stage="edge_generate")
        self.rows[1].update(hps_called=True, hps_edge=0.4, edge_generate_s=-3)
        self.rows[2]["edge_encode_s"] = self.rows[2]["latency_s"] + 1
        self.rows[3] = self.rows[4].copy()
        fields = self.fields()
        self.assertTrue({"failed_request", "hps_called", "hps_edge", "edge_generate_s", "stage_sum_s",
                         "missing_requests", "duplicate_request"} <= fields)
        edge = json.loads((self.report / "differences.json").read_text())["policies"]["edge"]
        self.assertEqual((edge["failures"], edge["edge_calls"], edge["successes"]), (1, 12, 11))

    def test_random_same_quota_wrong_membership_and_missing_run(self):
        group = [r for r in self.rows if r["policy_id"] == "random-6-0"]
        first = next(r for r in group if r["cloud_called"])
        second = next(r for r in group if not r["cloud_called"])
        first["cloud_called"], second["cloud_called"] = False, True
        self.rows = [r for r in self.rows if r["policy_id"] != "random-8-3"]
        fields = self.fields()
        self.assertIn("random_mask", fields)
        self.assertNotIn("random_quota", fields)
        self.assertIn("missing_random", fields)
        first["cloud_called"] = True
        self.assertIn("random_quota", self.fields())

    def test_summary_drift_and_missing_reference(self):
        path = self.live / "summary.json"
        data = json.loads(path.read_text())
        data["policies"][0]["edge_calls"] = 0
        data["policies"][0]["by_stage"]["edge_generate_s"]["p95_s"] = 50
        path.write_text(json.dumps(data))
        labels = self.root / audit.LABELS
        write_lines(labels, read_lines(labels)[1:])
        self.assertTrue({"summary.edge_calls", "summary.by_stage.edge_generate_s.p95_s", "missing_reference"}
                        <= self.fields())

    def test_nonfinite_timing_keeps_report_json_valid(self):
        self.rows[0]["edge_encode_s"] = float("nan")
        self.rows[1]["latency_s"] = float("inf")
        self.assertTrue({"edge_encode_s", "latency_s"} <= self.fields())
        report = json.loads((self.report / "differences.json").read_text())
        self.assertEqual(report["policies"]["edge"]["by_stage"]["edge_encode_s"]["n"], 11)

    def test_partial_without_inventory_ignores_training_predictions(self):
        (self.root / audit.PROMPTS).unlink()
        path = self.root / audit.PREDICTIONS
        rows = read_lines(path)
        write_lines(path, [dict(rows[1], split="train", prompt_id="unrelated"), *rows])
        result = audit.audit(self.root, partial=True)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["differences"], [])
        self.assertEqual(result["compared"]["direct"], 12)

    def test_partial_logs_alone_then_detect_contradiction(self):
        for path in (self.thresholds, self.root / audit.PROMPTS, self.root / audit.LABELS,
                     self.root / audit.PREDICTIONS, self.live / "summary.json", self.live / "manifest.json"):
            path.unlink()
        self.rows = [r for r in self.rows if r["strategy"] == "cascade"][:6]
        write_lines(self.routes, self.rows)
        with self.routes.open("ab") as stream:
            stream.write(b'{"prompt_id":')
        process = self.cli("--partial")
        self.assertEqual(process.returncode, 0, process.stderr + process.stdout)
        report = json.loads((self.report / "differences.json").read_text())
        self.assertEqual(report["status"], "partial")
        self.assertIn("unfinished_line", {item["field"] for item in report["pending"]})
        self.assertEqual(report["policies"]["cascade"]["n"], 6)
        self.assertEqual(self.cli().returncode, 1)
        self.rows[0]["edge_called"] = False
        self.assertIn("edge_called", self.fields(partial=True))


if __name__ == "__main__":
    unittest.main()
