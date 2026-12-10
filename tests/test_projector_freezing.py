import unittest
import torch


class ProjectorFreezingTests(unittest.TestCase):
    def test_frozen_projector_still_transmits_student_gradients(self):
        from ecflux.distill.trainer import configure_projector_trainability
        projector = torch.nn.Linear(2, 3, bias=False)
        configure_projector_trainability(projector, {"freeze_projectors": True})
        x = torch.ones(1, 2, requires_grad=True)
        projector(x).square().sum().backward()
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in projector.parameters()))
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.norm()), 0.)

    def test_default_projectors_remain_trainable(self):
        from ecflux.distill.trainer import configure_projector_trainability
        projector = torch.nn.Linear(2, 3)
        configure_projector_trainability(projector, {})
        self.assertTrue(all(p.requires_grad for p in projector.parameters()))
