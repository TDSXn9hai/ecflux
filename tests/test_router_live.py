"""CPU-only local routing tests. Run with CUDA_VISIBLE_DEVICES='' .venv/bin/python tests/test_router_live.py."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router import collab, policies  # noqa: E402
from ecflux.router.collab import EdgeCloudSystem, RouteResult, summarize  # noqa: E402
from ecflux.router.features import rule_score  # noqa: E402
from ecflux.router.model import ComplexityRouter  # noqa: E402
from scripts import benchmark_router_live as live  # noqa: E402
from scripts import collab_infer  # noqa: E402


def constant_model(value, *, features="struct", objective="regression"):
    model = ComplexityRouter(2, features, hidden=4).eval()
    model.extra = dict(objective=objective, train_seed=42, tau=99)
    with torch.no_grad():
        model.mlp[-1].weight.zero_()
        model.mlp[-1].bias.fill_(value)
    return model


class FakeEncoder:
    def __init__(self):
        self.emb = torch.tensor([[[1., 2.], [3., 4.], [50., 60.]]])
        self.calls = []

    def encode(self, prompts, return_mask=False):
        self.calls.append((prompts, return_mask))
        return (self.emb, torch.tensor([[1, 1, 0]])) if return_mask else self.emb


class LiveRequestTest(unittest.TestCase):
    def test_struct_and_rule_delay_encoding_until_generation(self):
        for rule in (False, True):
            with self.subTest(rule=rule):
                encoder = FakeEncoder()
                edge, cloud = Mock(return_value="edge"), Mock(return_value="cloud")
                system = EdgeCloudSystem(edge, cloud, None if rule else constant_model(0), encoder,
                                         tau=0, rule=rule)
                result = system("a red chair", 701)
                self.assertEqual(result.route, "cloud")
                self.assertEqual(result.score, rule_score("a red chair") if rule else 0)
                self.assertIsNone(result.edge_encode_s)
                self.assertEqual(encoder.calls, [])
                cloud.assert_called_once_with("a red chair", 701, None)
                system.tau = 2
                result = system("a red chair", 702)
                self.assertEqual(result.route, "edge")
                self.assertEqual(encoder.calls, [(["a red chair"], False)])
                edge.assert_called_once_with("a red chair", 702, encoder.emb)

    def test_masked_embedding_reused_only_on_edge(self):
        for features in ("emb", "emb+struct"):
            encoder = FakeEncoder()
            router = constant_model(0, features=features, objective="bce")
            edge, cloud = Mock(return_value="edge"), Mock(return_value="cloud")
            system = EdgeCloudSystem(edge, cloud, router, encoder, tau=0.6)
            with patch.object(router, "build_input", wraps=router.build_input) as build:
                result = system("test", 703)
                pooled, struct = build.call_args.args
                torch.testing.assert_close(pooled, torch.tensor([[2., 3.]]))
                self.assertEqual(struct is None, features == "emb")
            self.assertEqual((result.route, result.score, result.prob), ("edge", 0.5, 0.5))
            self.assertEqual(encoder.calls, [(["test"], True)])
            self.assertIs(edge.call_args.args[2], encoder.emb)
            system.tau = 0
            result = system("test", 704)
            self.assertEqual(result.route, "cloud")
            cloud.assert_called_once_with("test", 704, None)

    def test_raw_regression_zero_threshold_strict_band_and_gate(self):
        hps = Mock(side_effect=[[0.25], [0.249]])
        for score, expected in [(-0.125, "edge"), (0.125, "cloud"), (-0.1, "cascade_edge"),
                                (0.0, "cascade_cloud")]:
            with self.subTest(score=score):
                system = EdgeCloudSystem(Mock(return_value="e"), Mock(return_value="c"), constant_model(score),
                                         tau=0.0, band=0.125, mode="cascade", hps_scorer=hps, hps_gate=0.25)
                r = system("p", 701)
                self.assertEqual(r.route, expected)
                self.assertAlmostEqual(r.score, score)
                self.assertIsNone(r.prob)
                self.assertEqual(r.hps_called, expected.startswith("cascade"))
                self.assertEqual(r.cloud_called, expected.endswith("cloud"))
                self.assertEqual(r.edge_called, expected != "cloud")
        self.assertEqual(hps.call_count, 2)

    def test_cascade_nonoverlapping_timing_and_billing(self):
        clock = Mock()
        clock.perf_counter.side_effect = range(12)
        edge, cloud = Mock(return_value="e"), Mock(return_value="c")
        hps = Mock(return_value=[0.1])
        system = EdgeCloudSystem(edge, cloud, constant_model(0), FakeEncoder(), tau=0, band=1,
                                 cascade=True, hps_scorer=hps, hps_gate=0.2)
        with patch.object(collab, "time", clock):
            result = system("p", 704)
        self.assertEqual((result.image, result.route, result.latency_s), ("c", "cascade_cloud", 11))
        self.assertEqual([result.router_s, result.edge_encode_s, result.edge_generate_s,
                          result.hps_s, result.cloud_generate_s], [1] * 5)
        self.assertIsNone(result.cloud_gpu_s)
        self.assertEqual(edge.call_args.args[:2], ("p", 704))
        hps.assert_called_once_with(["e"], ["p"])
        cloud.assert_called_once_with("p", 704, None)
        summary = summarize([result])
        self.assertEqual([summary[k] for k in ("edge_calls", "hps_calls", "cloud_calls", "cascade_cloud_calls")],
                         [1, 1, 1, 1])

    def test_failed_stage_charges_attempts_and_never_returns_stale_image(self):
        for stage, calls in [("router", (0, 0, 0)), ("edge_encode", (0, 0, 0)), ("edge_generate", (1, 0, 0)),
                             ("hps", (1, 1, 0)), ("cloud_generate", (1, 1, 1))]:
            with self.subTest(stage=stage):
                system = EdgeCloudSystem(Mock(return_value="edge"), Mock(return_value="cloud"), constant_model(0),
                                         FakeEncoder(), tau=0, band=1, mode="cascade", hps_scorer=Mock(return_value=[0]))
                if stage == "router":
                    system.router.score = Mock(return_value=[float("inf")])
                elif stage == "edge_encode":
                    system.text_encoder.encode = Mock(side_effect=ValueError("encode"))
                elif stage == "edge_generate":
                    system.edge_fn.side_effect = RuntimeError("edge")
                elif stage == "hps":
                    system.hps_scorer.return_value = [float("nan")]
                else:
                    system.cloud_fn.side_effect = RuntimeError("cloud")
                r = system("prompt")
                self.assertEqual((r.status, r.failed_stage), ("failed", stage))
                self.assertIsNotNone(getattr(r, stage + "_s"))
                self.assertIsNone(r.image)
                self.assertTrue(r.error)
                self.assertEqual((r.edge_called, r.hps_called, r.cloud_called), calls)
                json.dumps(r.record(), allow_nan=False)

    def test_conditional_percentiles_do_not_include_failures_or_unused_stages(self):
        results = [RouteResult("a", route="edge", edge_called=True, edge_generate_s=1, latency_s=2),
                   RouteResult("b", route="cloud", cloud_called=True, cloud_generate_s=3, latency_s=4, cloud_gpu_s=2),
                   RouteResult("c", route="cloud", cloud_called=True, cloud_generate_s=7, latency_s=8, cloud_gpu_s=6),
                   RouteResult("d", route="cloud", cloud_called=True, cloud_generate_s=99, latency_s=100,
                               cloud_gpu_s=9, status="failed", failed_stage="cloud_generate")]
        stats = summarize(results)
        self.assertEqual(stats["cloud_calls"], 3)
        self.assertEqual(stats["cloud_gpu_s"], 17)
        self.assertEqual(stats["failure_rate"], 0.25)
        self.assertEqual(stats["p50_latency_s"], 4)
        self.assertAlmostEqual(stats["p95_latency_s"], 7.6)
        self.assertEqual(stats["by_route"]["cloud"]["p50_s"], 6)
        self.assertEqual(stats["by_stage"]["cloud_generate_s"]["mean_s"], 5)
        self.assertEqual(stats["by_stage"]["edge_generate_s"]["n"], 1)
        self.assertIsNone(stats["by_stage"]["hps_s"]["p95_s"])
        self.assertIsNone(summarize(results[-1:])["avg_latency_s"])
        self.assertEqual(summarize([])["n"], 0)


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class LiveBatchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.prompts = self.root / "prompts.jsonl"
        rows = [dict(prompt_id=pid, prompt="prompt " + pid, group_id=pid, category="color", split="test")
                for pid in ("b", "a")]
        self.prompts.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.checkpoint = self.root / "router.pt"
        constant_model(0).save(self.checkpoint)

    def test_cli_zero_tau_overrides_checkpoint_and_routes_to_cloud(self):
        prompts = self.root / "one.txt"
        prompts.write_text("one\n", encoding="utf-8")
        argv = ["collab_infer.py", "--config", str(ROOT / "configs/router.yaml"), "--prompts", str(prompts),
                "--router", str(self.checkpoint), "--tau", "0.0", "--out", str(self.out),
                "--edge-device", "cpu", "--cloud-device", "cpu", "--set", "collab.cascade=false"]
        edge = Mock(text_encoder=FakeEncoder())
        cloud = Mock(return_value=[Image.new("RGB", (2, 2))])
        with patch.object(collab_infer, "T2IGenerator", side_effect=[edge, cloud]), \
                patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            collab_infer.main()
        row, = read_log(self.out / "images/index.jsonl")
        self.assertEqual((row["router_score"], row["route"], row["status"]), (0.0, "cloud", "ok"))
        edge.assert_not_called()
        cloud.assert_called_once()

    def test_fixed_requests_sorted_like_replay_and_validate_subset(self):
        requests = live.read_requests(self.prompts)
        self.assertEqual([(r["prompt_id"], r["seed"]) for r in requests],
                         [(pid, seed) for pid in ("a", "b") for seed in range(701, 705)])
        self.assertEqual((requests[0]["idx"], requests[0]["k"], requests[0]["group_id"]), (1, 0, "a"))
        text = self.prompts.read_text(encoding="utf-8")
        for invalid in ("", text.replace('"test"', '"train"', 1), text + text):
            self.prompts.write_text(invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                live.read_requests(self.prompts)

    def test_failure_continues_and_is_charged_but_not_indexed(self):
        def cloud(prompt, seed, emb):
            if seed == 702:
                raise RuntimeError("fake generation failure")
            return Image.new("RGB", (2, 2))

        self.out.mkdir()
        system = EdgeCloudSystem(None, cloud, mode="cloud")
        with (self.out / "routes.jsonl").open("w", encoding="utf-8") as log:
            stats = collab_infer.run_requests(system, live.read_requests(self.prompts), {"strategy": "cloud"},
                                              log, images=self.out / "images")
        rows = read_log(self.out / "routes.jsonl")
        images = read_log(self.out / "images/index.jsonl")
        self.assertEqual((len(rows), len(images), stats["failures"], stats["cloud_calls"]), (8, 6, 2, 8))
        self.assertEqual(stats["by_stage"]["cloud_generate_s"]["n"], 6)
        self.assertTrue(all(row["seed"] != 702 and Path(row["path"]).is_file() for row in images))
        self.assertEqual((rows[1]["path"], rows[1]["status"], rows[1]["failed_stage"]),
                         (None, "failed", "cloud_generate"))
        self.assertIn("fake generation failure", rows[1]["error"])

    def test_benchmark_matches_actual_calls_including_failed_cloud_and_shared_counts(self):
        def cloud(prompt, seed, emb):
            if seed == 703:
                raise RuntimeError("fake cloud error")
            return "c"

        system = EdgeCloudSystem(Mock(return_value="e"), cloud, constant_model(0), tau=0, band=0,
                                 hps_scorer=Mock(return_value=[1.0]))
        stats = live.benchmark(system, live.read_requests(self.prompts), self.out, warmup=1)
        self.assertEqual(len(stats["policies"]), 5)
        random = stats["policies"][-1]
        self.assertEqual((random["strategy"], random["matched_to"]), ("random", ["direct", "cascade"]))
        self.assertEqual((random["cloud_calls"], random["failures"]), (8, 2))
        self.assertEqual(system.hps_scorer.call_count, 1)
        self.assertEqual(len(read_log(self.out / "routes.jsonl")), 40)

    def test_full_cli_mock_two_devices_warmup_and_exact_random_masks(self):
        argv = ["--prompts", str(self.prompts), "--router", str(self.checkpoint), "--out", str(self.out),
                "--tau", "0.1", "--cascade-tau", "0", "--band", "0.125", "--hps-gate", "0.25",
                "--warmup", "2", "--random-seeds", "0", "11"]
        edge = Mock(text_encoder=FakeEncoder(), side_effect=lambda prompts, seed, **kw: [seed])
        cloud = Mock(return_value=["cloud"])
        hps = Mock(side_effect=lambda images, prompts: [0.2 if images[0] % 2 else 0.25])
        with (
            patch.object(collab_infer, "T2IGenerator", side_effect=[edge, cloud]) as load,
            patch("ecflux.metrics.HPSv2Scorer", return_value=hps) as load_hps,
            patch.object(live, "model_fingerprint", return_value="mock"),
            patch.object(live, "sha256_file", return_value="mock"),
            patch.object(torch.cuda, "get_device_name", return_value="fake A800"),
            patch.object(torch.cuda, "device") as devices,
            patch.object(torch.cuda, "synchronize") as sync,
            patch.object(torch.cuda, "Event") as events,
            redirect_stdout(io.StringIO()),
        ):
            events.return_value.elapsed_time.return_value = 125
            live.main(argv)
        self.assertEqual(load.call_args_list, [
            call(str(live.EDGE.resolve()), str(live.DEFAULT_EDGE_TRANSFORMER.resolve()),
                 device="cuda:0", dtype=torch.bfloat16, max_sequence_length=512),
            call(str(live.CLOUD.resolve()), None, device="cuda:1", dtype=torch.bfloat16, max_sequence_length=512),
        ])
        load_hps.assert_called_once_with(version="v2.1", device="cuda:0", batch_size=1)
        for dev in ("cuda:0", "cuda:1"):
            self.assertIn(call(torch.device(dev)), devices.call_args_list)
            self.assertIn(call(torch.device(dev)), sync.call_args_list)
        for generator in (edge, cloud):
            for args, kwargs in generator.call_args_list:
                self.assertEqual(len(args[0]), 1)
                self.assertIn(kwargs.pop("seed"), (701, 702, 703, 704))
                if generator is edge:
                    self.assertIs(kwargs.pop("prompt_embeds"), edge.text_encoder.emb)
                self.assertEqual(kwargs, dict(height=512, width=512, steps=20, guidance_scale=4.0))

        manifest = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual((manifest["objective"], manifest["cascade_tau"]), ("regression", 0))
        summary = json.loads((self.out / "summary.json").read_text())
        stats = {row["policy_id"]: row for row in summary["policies"]}
        self.assertEqual(len(stats), 8)
        self.assertEqual(stats["direct"]["cloud_calls"], 0)
        self.assertEqual(stats["cascade"]["cloud_calls"], 4)
        self.assertEqual(stats["cascade"]["cloud_gpu_s"], 0.5)
        self.assertEqual(stats["cascade"]["routes"], {"cascade_edge": 4, "cascade_cloud": 4})
        self.assertTrue(all(row["n"] == 8 and not row["failures"] for row in stats.values()))
        rows = read_log(self.out / "routes.jsonl")
        self.assertEqual(len(rows), 8 * len(stats))
        for name, generator in (("edge", edge), ("cloud", cloud), ("hps", hps)):
            self.assertEqual(generator.call_count, 2 + sum(row[name + "_called"] for row in rows))
        for k in (0, 4):
            for seed in (0, 11):
                mask = [r["cloud_called"] for r in rows if r["policy_id"] == f"random-{k}-{seed}"]
                self.assertEqual(mask, policies.random_mask(8, k, seed))

    def test_cli_rejects_missing_objective_and_nonfinite_thresholds_before_loading(self):
        argv = ["--prompts", str(self.prompts), "--router", str(self.checkpoint), "--out", str(self.out),
                "--tau", "0", "--band", "0.1", "--hps-gate", "0.2"]
        constant_model(0).save(self.checkpoint, extra={})
        with patch.object(live, "load_system") as load, redirect_stderr(io.StringIO()):
            for args in (argv, argv[:-2], argv + ["--band", "nan"], argv + ["--cloud-device", "cuda:0"]):
                with self.assertRaises(SystemExit):
                    live.main(args)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
