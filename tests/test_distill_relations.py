"""CPU tests for local hidden relations and token-wise spatial attention."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.distill.losses import DistillLoss, HiddenProjectors, attention_loss, hidden_loss  # noqa: E402
from ecflux.distill.relations import hidden_relation_loss, spatial_attention_loss  # noqa: E402


class RelationsTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(42)

    def test_edges_match_enumeration(self):
        for side in (2, 5):
            s, t = [torch.randn(2, side**2, width, generator=self.gen) for width in (3, 7)]
            centered = [x - x.mean(1, keepdim=True) for x in (s, t)]
            errors = []
            for i in range(side**2):
                y, x = divmod(i, side)
                for dy, dx in ((0, 1), (1, 0), (0, 4), (4, 0)):
                    if y + dy < side and x + dx < side:
                        j = i + dy * side + dx
                        a, b = [F.cosine_similarity(h[:, i], h[:, j]) for h in centered]
                        errors.append((a - b).square())
            actual = hidden_loss(s, t, kind="relations")
            torch.testing.assert_close(actual, torch.stack(errors).mean())
            offset = torch.randn(2, 1, 3, generator=self.gen)
            widened = F.pad(s * 2 + offset, (0, 4))
            self.assertLess(hidden_relation_loss(s, widened).item(), 1e-10)

    def test_spatial_head_mean_then_hellinger_and_token_mean(self):
        mask = torch.arange(16) < torch.tensor([[14], [13]])
        # Three valid columns with H^2 of 0.2, 1, 0 respectively.
        student = torch.ones(2, 2, 2, 16)
        teacher = torch.ones(2, 1, 2, 16)
        student[0, :, :, 3] = torch.tensor([[1., 0.], [3., 1.]])
        teacher[0, 0, :, 3] = torch.tensor([0.1, 0.4])
        student[0, :, 1, 4] = 0
        teacher[0, :, 0, 4] = 0
        student.requires_grad_()
        value = attention_loss(student, teacher, kind="spatial", txt_mask=mask)
        self.assertAlmostEqual(value.item(), 0.4, places=6)
        value.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertGreater(student.grad[0, :, :, 3].norm(), 0)

    def test_padding_and_wrappers_including_truncation(self):
        mask = torch.arange(512) < torch.tensor([[17], [512]])
        valid = torch.zeros_like(mask)
        valid[0, 3:8] = True
        valid[1, 3:503] = True
        s = torch.rand(2, 2, 3, 512, generator=self.gen, requires_grad=True)
        t = torch.rand(2, 3, 3, 512, generator=self.gen)
        loss = spatial_attention_loss(s, t, mask)
        excluded = ~valid[:, None, None, :]
        changed = spatial_attention_loss(s.masked_fill(excluded, 100), t.masked_fill(excluded, 0), mask)
        torch.testing.assert_close(loss, changed, rtol=0, atol=0)
        loss.backward()
        self.assertTrue(torch.equal(s.grad.abs().sum((1, 2)) > 0, valid))

    def test_no_content_returns_differentiable_zero(self):
        s = torch.rand(1, 2, 3, 12, generator=self.gen, requires_grad=True)
        loss = spatial_attention_loss(s, torch.zeros_like(s), torch.ones(1, 12))
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertEqual(s.grad.norm(), 0.)

    def test_combined_backward_skips_projector(self):
        proj = HiddenProjectors(["s"], 3, 7)
        initial = proj.proj["s"].weight.detach().clone()
        cfg = dict(progressive=False, hidden_kind="relations", attn_kind="spatial")
        loss = DistillLoss(cfg, proj, ["s"], ["t"], [0])
        v = torch.randn(1, 4, 2, generator=self.gen, requires_grad=True)
        h = torch.randn(1, 4, 3, generator=self.gen, requires_grad=True)
        a = torch.rand(1, 2, 3, 16, generator=self.gen, requires_grad=True)
        ht = torch.randn(1, 4, 7, generator=self.gen, requires_grad=True)
        at = torch.rand(1, 3, 3, 16, generator=self.gen, requires_grad=True)
        rec = SimpleNamespace(hidden={"s": h}, attn={0: a})
        total, logs = loss(0, v, torch.zeros_like(v), rec, {"t": ht}, {0: at}, txt_mask=torch.ones(1, 16))
        expected = logs["loss_vel"] + 0.5 * logs["loss_hid"] + 0.1 * logs["loss_attn"]
        self.assertAlmostEqual(total.item(), expected, places=6)
        total.backward()
        for x in (v, h, a):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.norm(), 0)
        self.assertIsNone(ht.grad)
        self.assertIsNone(at.grad)
        self.assertIsNone(proj.proj["s"].weight.grad)
        torch.optim.AdamW(proj.parameters(), lr=0.1).step()
        torch.testing.assert_close(initial, proj.proj["s"].weight, atol=0, rtol=0)

    def test_shape_and_mask_errors(self):
        h = torch.ones(1, 4, 3)
        for invalid in (None, h[0], h.expand(2, -1, -1), torch.ones(1, 9, 7)):
            with self.assertRaises(ValueError):
                hidden_relation_loss(h, invalid)
        with self.assertRaisesRegex(ValueError, "square"):
            hidden_relation_loss(h[:, :3], h[:, :3])
        a = torch.ones(1, 2, 3, 16)
        for bad_mask in (None, torch.ones(16), torch.ones(1, 15), torch.ones(2, 16)):
            with self.assertRaisesRegex(ValueError, "txt_mask"):
                spatial_attention_loss(a, a, bad_mask)
        for invalid in (None, a[0], a.expand(2, -1, -1, -1), a[:, :, :2], a[..., :15]):
            with self.assertRaises(ValueError):
                spatial_attention_loss(a, invalid, torch.ones(1, 16))

    def test_missing_layer_maps_and_legacy_defaults(self):
        h = torch.randn(1, 4, 3, generator=self.gen)
        a = torch.rand(1, 2, 3, 16, generator=self.gen)
        rec = SimpleNamespace(hidden={"s": h}, attn={0: a})
        cfg = dict(progressive=False, use_vel=False, hidden_kind="relations", attn_kind="spatial")
        loss = DistillLoss(cfg, None, ["s"], ["t"], [0])
        for hidden, attn in (({}, {0: a}), ({"t": h}, {})):
            with self.assertRaisesRegex(ValueError, "missing teacher"):
                loss(0, h, h, rec, hidden, attn, txt_mask=torch.ones(1, 16))
        with self.assertRaisesRegex(ValueError, "txt_mask"):
            loss(0, h, h, rec, {"t": h}, {0: a})
        legacy = DistillLoss(dict(progressive=False), HiddenProjectors(["s"], 3, 3), ["s"], ["t"], [0])
        old, _ = legacy(0, h, h, rec, {"t": -h}, {0: a[..., :14]})
        torch.testing.assert_close(old, torch.tensor(1.))


if __name__ == "__main__":
    unittest.main()
