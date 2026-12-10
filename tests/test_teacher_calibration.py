"""Guards for the no-train full-gradient hidden-weight calibration (teacher alignment Task 2).

Only pure pieces are exercised here (no GPU / no model load): the pooled-median weight rule and
the per-teacher mapping/embedding tables.  The real per-teacher run needs GPUs and is not run by
this test file.
"""
import importlib.util
import math
from pathlib import Path
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_module():
    path = ROOT / "scripts" / "calibrate_teacher_alignment.py"
    assert path.is_file(), "missing scripts/calibrate_teacher_alignment.py"
    spec = importlib.util.spec_from_file_location("calibrate_teacher_alignment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rec(rid, vel, hid):
    return {"record_id": rid, "full_gradient_norm": {"vel": vel, "hid": hid}}


class ChooseHiddenWeightTests(unittest.TestCase):
    def setUp(self):
        self.m = load_module()

    def test_pooled_median_times_target(self):
        # ratios 1,2,3,4 -> median 2.5 -> *0.1 = .25
        records = [rec("a", 1.0, 1.0), rec("b", 4.0, 2.0), rec("c", 9.0, 3.0), rec("d", 16.0, 4.0)]
        out = self.m.choose_hidden_weight(records, target=.1)
        self.assertAlmostEqual(out["median_ratio"], 2.5)
        self.assertAlmostEqual(out["weight"], .25)
        self.assertEqual(out["n"], 4)
        self.assertEqual(out["target"], .1)
        self.assertEqual(out["ratios"], sorted(out["ratios"]))

    def test_odd_count_uses_middle(self):
        records = [rec("a", 1.0, 1.0), rec("b", 2.0, 1.0), rec("c", 100.0, 1.0)]
        self.assertAlmostEqual(self.m.choose_hidden_weight(records)["median_ratio"], 2.0)

    def test_default_target_is_tenth(self):
        self.assertEqual(self.m.choose_hidden_weight([rec("a", 2.0, 1.0)])["weight"], .2)

    def test_zero_norms_rejected(self):
        for bad in (rec("z", 0.0, 1.0), rec("z", 1.0, 0.0)):
            with self.assertRaises(ValueError):
                self.m.choose_hidden_weight([rec("ok", 2.0, 1.0), bad])

    def test_nonfinite_and_missing_rejected(self):
        for bad in (rec("n", math.inf, 1.0), rec("n", 1.0, math.nan), {"record_id": "m", "full_gradient_norm": {}},
                    {"record_id": "m", "full_gradient_norm": {"vel": None, "hid": 1.0}}):
            with self.assertRaises(ValueError):
                self.m.choose_hidden_weight([bad])

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            self.m.choose_hidden_weight([])

    def test_near_zero_gradients_rejected(self):
        with self.assertRaises(ValueError):
            self.m.choose_hidden_weight([rec("tiny", 1e-12, 1e-12)])


class MappingAndEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.m = load_module()

    def test_teacher_embeddings_never_share_student_prompt(self):
        self.assertEqual(self.m.EMBEDS_KEY[4], "prompt_embeds")
        self.assertEqual(self.m.EMBEDS_KEY[9], "teacher_prompt_embeds")
        self.assertNotEqual(self.m.EMBEDS_KEY[4], self.m.EMBEDS_KEY[9])

    def test_widths_and_layer_maps(self):
        self.assertEqual(self.m.HIDDEN, {4: 3072, 9: 4096})
        self.assertEqual(self.m.TEACHER_LAYERS[4], ["double:3", "double:4", "single:11"])
        self.assertEqual(self.m.TEACHER_LAYERS[9], ["double:5", "double:7", "single:13"])

    def test_init_seeds_and_samples_fixed(self):
        self.assertEqual(self.m.INIT_SEEDS, (173, 174))
        self.assertEqual(self.m.SAMPLES, (0, 1, 16, 17, 32, 33))
        self.assertEqual(self.m.LAMBDA_TARGET, .1)

    def test_all_hidden_terms_are_used_not_only_first_layer(self):
        p = torch.nn.Parameter(torch.ones(1))
        student = torch.nn.ParameterList([p])
        recorder = type("Recorder", (), {"clear": lambda self: None})()
        dist = type("Dist", (), {"device": "cpu", "student": student, "s_rec": recorder,
                                "compute": lambda self, *a, **k: (p.sum(), {}, {
                                    "vel": (2 * p).sum(), "hid": (6 * p).sum()})})()
        helpers = self.m.load_helpers()
        full = self.m.compute_terms(dist, {}, 173, helpers.full_gradient_norm)
        self.assertAlmostEqual(full["vel"], 2.)
        self.assertAlmostEqual(full["hid"], 6.)

    def test_noise_matches_original_diagnostic_coordinates(self):
        from ecflux.flux_utils import pack_latents
        sample = {"latents": torch.zeros(128, 2, 2), "prompt_embeds": torch.zeros(2, 8),
                  "teacher_prompt_embeds": torch.zeros(2, 12), "txt_mask": torch.ones(2),
                  "teacher_txt_mask": torch.ones(2)}
        helpers = self.m.load_helpers()
        batch = self.m.build_batch(sample, 16, 42)
        seed = int(helpers.digest([42, 16, 0, "rf"])[:15], 16)
        expected = torch.randn(pack_latents(batch["latents"]).shape, generator=torch.Generator().manual_seed(seed))
        torch.testing.assert_close(batch["noise"], expected)


if __name__ == "__main__":
    unittest.main()
