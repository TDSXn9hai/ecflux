"""CPU checks for sparse gradient diagnostics and alignment paths."""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.data import SyntheticCachedDataset, collate_cached  # noqa: E402
from ecflux.distill.diagnostics import GradientDiagnostics, MAX_ELEMENTS  # noqa: E402
from ecflux.distill.losses import DistillLoss, HiddenProjectors, attention_loss  # noqa: E402
from ecflux.distill.trainer import Distiller  # noqa: E402
from ecflux.flux_utils import tiny_transformer  # noqa: E402
from ecflux.hooks import FeatureRecorder  # noqa: E402


class DiagnosticsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "grad_diagnostics.jsonl"
        model = torch.nn.Module()
        model.x_embedder = torch.nn.Linear(2, 1, bias=False)
        self.p = model.x_embedder.weight
        with torch.no_grad():
            self.p.copy_(torch.tensor([[1., 0.]]))
        self.rec = SimpleNamespace(model=model, hidden={"s": self.p[None]}, attn={0: self.p[None, None]})

    def rows(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_weighted_terms_at_half_ramp_and_existing_grads(self):
        cfg = dict(lambda_vel=2., lambda_hid=6., lambda_attn=4., lambda_gt=0.5, ramp_start=0, ramp_end=2,
                   grad_diagnostics=dict(steps=[1], path=self.path))
        proj = HiddenProjectors(["s"], 2, 2)
        loss = DistillLoss(cfg, proj, ["s"], ["t"], [0])
        self.p.grad = torch.tensor([[2., 3.]])
        target = torch.tensor([[0., 1.]])
        total, logs = loss(1, self.p, torch.tensor([[2., 0.]]), self.rec, {"t": target[None]},
                           {0: target[None, None]}, target=torch.zeros_like(self.p))
        # The three vectors are (-2, 0), (0, -3), (4, -4). RF contributes (0.5, 0) only to total.
        row, = self.rows()
        self.assertEqual(row["weights"], {"vel": 2., "hid": 3., "attn": 2.})
        self.assertEqual(row["norm"], {"vel": 2., "hid": 3., "attn": math.sqrt(32)})
        self.assertEqual(row["cos"]["vel_hid"], 0.)
        self.assertAlmostEqual(row["cos"]["vel_attn"], -math.sqrt(0.5))
        self.assertAlmostEqual(row["cos"]["hid_attn"], math.sqrt(0.5))
        expected_keys = {f"{key}_{term}" for key in ("loss", "w") for term in ("vel", "gt", "hid", "attn")}
        self.assertEqual(set(logs), expected_keys)
        torch.testing.assert_close(self.p.grad, torch.tensor([[2., 3.]]))
        self.assertIsNone(proj.proj["s"].weight.grad)
        total.backward()
        torch.testing.assert_close(self.p.grad, torch.tensor([[4.5, -4.]]))
        self.assertIsNotNone(proj.proj["s"].weight.grad)

    def test_schedule_rf_only_and_missing_attention(self):
        cfg = dict(ramp_start=1, ramp_end=2, grad_diagnostics=dict(steps=[1, 2, 3], path=self.path))
        loss = DistillLoss(cfg, None, [], [], [0])
        with mock.patch("torch.autograd.grad", wraps=torch.autograd.grad) as grad:
            for step in (0, 1, 1, 2):
                loss(step, self.p, self.p.detach(), self.rec, {}, {})
            self.assertEqual(grad.call_count, 2)
            cfg.update(use_vel=False, use_hid=False, use_attn=False, lambda_gt=1.)
            total, _ = loss(3, self.p, None, self.rec, {}, {}, target=torch.zeros_like(self.p))
            self.assertEqual(grad.call_count, 2)
        total.backward()
        torch.testing.assert_close(self.p.grad, self.p.detach())
        rows = self.rows()
        self.assertEqual([r["step"] for r in rows], [1, 2, 3])
        self.assertEqual(rows[0]["status"], {"vel": "zero", "hid": "inactive", "attn": "inactive"})
        self.assertEqual(rows[0]["norm"]["vel"], 0.)
        self.assertEqual(rows[1]["status"]["attn"], "missing")
        self.assertEqual(set(rows[2]["status"].values()), {"inactive"})
        self.assertTrue(all(c is None for r in rows for c in r["cos"].values()))

    def test_unused_and_detached_are_distinct(self):
        probe = GradientDiagnostics([0], path=self.path)
        terms = dict(vel=self.p.sum(), hid=torch.ones(1, requires_grad=True).sum(), attn=self.p.detach().sum())
        probe.record(0, self.rec, dict.fromkeys(terms, 1.), terms)
        row, = self.rows()
        self.assertEqual(row["status"], {"vel": "ok", "hid": "unused", "attn": "detached"})
        self.assertIsNone(row["cos"]["vel_attn"])

    def test_nonzero_rank_and_oversized_probe_do_not_run_autograd(self):
        with mock.patch("torch.distributed.is_initialized", return_value=True), \
                mock.patch("torch.distributed.get_rank", return_value=1):
            probe = GradientDiagnostics([0], path=self.path)
        terms = {"vel": self.p.sum()}
        self.rec.model.large = torch.nn.Parameter(torch.empty(MAX_ELEMENTS + 1))
        with mock.patch("torch.autograd.grad", side_effect=AssertionError):
            probe.record(0, self.rec, {"vel": 1.}, terms)
            probe = GradientDiagnostics([0], params=["large"], path=self.path)
            with self.assertRaisesRegex(ValueError, "at most"):
                probe.record(0, self.rec, {"vel": 1.}, terms)
        self.assertFalse(self.path.exists())

    def test_strided_image_queries_and_text_keys(self):
        # Three text and five image tokens. The softmax denominator includes all eight keys.
        gen = torch.Generator().manual_seed(8)
        q, k = [torch.randn(1, 8, 2, 4, generator=gen, requires_grad=True) for _ in range(2)]
        student = FeatureRecorder(None, query_stride=2)
        student._record_attn(0, q, k, 3, True, False)
        full = torch.einsum("bihd,bjhd->bhij", q, k).div(2).softmax(-1)
        torch.testing.assert_close(student.attn[0], full[:, :, [3, 5, 7], :3])
        teacher = FeatureRecorder(None, query_stride=2, detach=True)
        teacher._record_attn(0, -q, k, 3, True, False)
        self.assertFalse(teacher.attn[0].requires_grad)
        loss = attention_loss(student.attn[0], teacher.attn[0])
        loss.backward()
        self.assertGreater(q.grad[:, 3::2].norm(), 0)
        self.assertEqual(q.grad[:, [0, 1, 2, 4, 6]].norm(), 0)
        self.assertGreater(k.grad[:, :3].norm(), 0)
        self.assertGreater(k.grad[:, 3:].norm(), 0)

    def test_checkpointed_student_gradients_match_with_and_without_probe(self):
        batch = collate_cached([SyntheticCachedDataset(n=1, hw=3, seq_len=5, teacher_embed_dim=48)[0]])
        for amp in (False, True):
            runs = []
            for enabled in (False, True):
                student = tiny_transformer(num_layers=2, num_single_layers=2, heads=2).train()
                student.enable_gradient_checkpointing()
                teacher = tiny_transformer(num_layers=3, num_single_layers=3, heads=3, joint_dim=48, seed=4)
                teacher.eval().requires_grad_(False)
                options = dict(progressive=False, student_hidden_layers=["double:1", "single:1"])
                if enabled:
                    options["grad_diagnostics"] = dict(steps=[1], path=self.path)
                cfg = dict(distill=options, teacher=dict(embeds_key="teacher_prompt_embeds"))
                d = Distiller(student, teacher, cfg, torch.device("cpu"))
                try:
                    with torch.autocast("cpu", enabled=amp, dtype=torch.bfloat16):
                        total, logs = d.compute(batch, 1)
                    self.assertEqual(d.s_rec.attn[0].shape, (1, 2, 5, 5))
                    self.assertEqual(d.s_rec.hidden["single:1"].shape, (1, 9, 32))
                    self.assertEqual(d.projectors.proj["single_1"].weight.shape, (48, 32))
                    params = [*student.parameters(), *d.projectors.parameters()]
                    self.assertTrue(all(p.grad is None for p in params))
                    total.backward()
                    runs.append((logs, [p.grad for p in params], torch.get_rng_state()))
                finally:
                    d.close()
            torch.testing.assert_close(runs[0], runs[1], atol=0, rtol=0)
        self.assertEqual(len(self.rows()), 2)
        for row in self.rows():
            self.assertEqual(row["params"], ["x_embedder.weight"])
            self.assertTrue(all(n > 0 for n in row["norm"].values()))
            self.assertTrue(all(-1 <= c <= 1 for c in row["cos"].values()))


if __name__ == "__main__":
    unittest.main()
