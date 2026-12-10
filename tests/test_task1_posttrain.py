import copy
from pathlib import Path
import sys
import tempfile
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class PosttrainTests(unittest.TestCase):
    def module(self):
        from scripts import task1_posttrain_diagnostic
        return task1_posttrain_diagnostic

    def test_preserves_original_ramp_and_config(self):
        module = self.module()
        cfg = {"distill": {"lambda_vel": 1., "lambda_hid": .5, "lambda_attn": .1,
                          "progressive": True, "ramp_start": 100, "ramp_end": 500,
                          "robust": True}, "teacher": {"embeds_key": "teacher_prompt_embeds"}}
        before = copy.deepcopy(cfg)
        raw, weights = module.prepare_diagnostic_config(cfg, 199)
        self.assertEqual(cfg, before)
        self.assertAlmostEqual(weights["hid"], .5 * 99 / 400)
        self.assertFalse(raw["distill"]["robust"])
        self.assertFalse(raw["distill"]["progressive"])
        self.assertEqual(module.prepare_diagnostic_config(cfg, 799)[1]["hid"], .5)

    def test_v_zero_weights_still_have_auxiliary_graphs(self):
        module = self.module()
        from ecflux.distill.losses import HiddenProjectors
        cfg, weights = module.prepare_diagnostic_config(
            {"distill": {"lambda_hid": 0., "lambda_attn": 0., "use_hid": False, "use_attn": False}}, 799)
        proj = HiddenProjectors(["double:0"], 4, 6)
        loss = module.AllRawLoss(cfg["distill"], proj, ["double:0"], ["double:0"], [0])
        vs = torch.randn(1, 2, 4, requires_grad=True)
        hs = torch.randn(1, 2, 4, requires_grad=True)
        attention = torch.randn(1, 1, 2, 3, requires_grad=True)
        rec = type("Recorder", (), {"hidden": {"double:0": hs}, "attn": {0: attention}})()
        total, logs, terms = loss(0, vs, torch.randn_like(vs), rec,
                                 {"double:0": torch.randn(1, 2, 6)},
                                 {0: torch.randn_like(attention)}, return_terms=True)
        self.assertEqual(set(terms), {"vel", "hid", "attn"})
        self.assertEqual(loss.weights(0), weights)
        torch.testing.assert_close(total, terms["vel"])
        self.assertGreater(module.real.full_gradient_norm(terms["hid"], proj.parameters()), 0.)
        self.assertEqual(logs["w_hid"], 0.)

    def test_missing_projectors_never_fall_back_to_fresh(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                self.module().required_restore(torch.nn.Linear(1, 1), Path(directory))

    def test_teacher_identity_rejects_changed_path_or_weight(self):
        module = self.module()
        teacher = Path("/models/teacher")
        cfg = {"paths": {"teacher_pipeline": str(teacher)}}
        manifest = {"config": {"teacher": str(teacher)}}
        files = {str(teacher / "transformer/model.safetensors"): "original"}
        module.validate_teacher_identity(teacher, cfg, manifest, files, files)
        with self.assertRaises(ValueError):
            module.validate_teacher_identity(Path("/models/other"), cfg, manifest, files, files)
        changed = {next(iter(files)): "changed"}
        with self.assertRaises(ValueError):
            module.validate_teacher_identity(teacher, cfg, manifest, files, changed)

    def test_tiny_v_snapshot_records_auxiliary_terms_without_updates(self):
        module = self.module()
        from ecflux.flux_utils import tiny_transformer
        torch.set_num_threads(1)
        student = tiny_transformer(num_layers=1, num_single_layers=1, heads=1, head_dim=16, joint_dim=8)
        teacher = tiny_transformer(num_layers=1, num_single_layers=1, heads=2, head_dim=16, joint_dim=12, seed=1)
        cfg = {"distill": {"lambda_hid": 0., "lambda_attn": 0., "use_hid": False, "use_attn": False,
                           "student_hidden_layers": ["double:0"], "teacher_hidden_layers": ["double:0"],
                           "attn_k": 1, "attn_query_stride": 1},
               "teacher": {"embeds_key": "teacher_prompt_embeds"}}
        raw, weights = module.prepare_diagnostic_config(cfg, 799)
        dist = module.real.SnapshotDistiller(student, teacher, module.capture_config(raw), torch.device("cpu"))
        dist.cfg = raw
        dist.loss = module.AllRawLoss(raw["distill"], dist.projectors, dist.s_hidden, dist.t_hidden, dist.attn_layers)
        batch = {"latents": torch.randn(1, 16, 4, 4), "prompt_embeds": torch.randn(1, 4, 8),
                 "teacher_prompt_embeds": torch.randn(1, 4, 12), "txt_mask": torch.ones(1, 4),
                 "teacher_txt_mask": torch.ones(1, 4), "t": torch.tensor([.5])}
        try:
            report = module.real.diagnose(dist, batch, module.real.subset(student), 42, full=True)
            self.assertEqual(set(report["raw"]), {"vel", "hid", "attn"})
            self.assertEqual(report["weights"], weights)
            self.assertEqual(report["weighted"]["hid"], 0.)
            self.assertGreater(report["full_projector_norm"]["hid"], 0.)
            self.assertTrue(all(p.grad is None for p in student.parameters()))
        finally:
            dist.close()


if __name__ == "__main__":
    unittest.main()
