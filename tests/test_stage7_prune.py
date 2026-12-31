import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from ecflux.flux_utils import load_transformer, tiny_transformer
from scripts import stage7_prune as exp


class TinyCache:
    def __getitem__(self, index):
        g = torch.Generator().manual_seed(index)
        return dict(latents=torch.randn(16, 4, 4, generator=g),
                    prompt_embeds=torch.randn(8, 32, generator=g),
                    txt_mask=torch.tensor([1] * 5 + [0] * 3))


class TestPruning(unittest.TestCase):
    def config(self, arm="P", seed=681, micro=4, smoke=False):
        return exp.experiment_config(arm, seed, micro, smoke, Path("test"))

    def test_budget_and_split(self):
        order, calib = exp.indices(self.config())
        self.assertEqual((len(set(order)), len(set(calib))), (48_000, 64))
        self.assertTrue(set(order).isdisjoint(calib))
        for arm in exp.ARMS:
            cfg = self.config(arm)
            self.assertEqual(exp.indices(cfg), (order, calib))
            rc = cfg["recover"]
            self.assertEqual((rc["merge_steps"], rc["steps"], rc["batch_size"], rc["grad_accum"]),
                             (2000, 2000, 4, 1))
            self.assertFalse(cfg["prune"]["prune_blocks"])
            self.assertTrue(cfg["prune"]["mask_text_padding"])
        other, other_calib = exp.indices(self.config(seed=682))
        self.assertEqual(set(order), set(other))
        self.assertNotEqual(order, other)
        self.assertEqual(calib, other_calib)

    def test_mask_and_index_validation(self):
        with TemporaryDirectory() as tmp, patch.object(exp, "CACHE", Path(tmp)):
            path = Path(tmp) / "00000/00000002.pt"
            path.parent.mkdir()
            sample = dict(TinyCache()[2], sample_index=2, teacher_prompt_embeds=torch.ones(2))
            torch.save(sample, path)
            batch = exp.StudentCache()[2]
            self.assertNotIn("teacher_prompt_embeds", batch)
            self.assertTrue(torch.equal(batch["txt_mask"], sample["txt_mask"]))
            for invalid in (dict(sample_index=3), dict(txt_mask=torch.zeros(8)),
                            dict(txt_mask=torch.ones(7)), dict(txt_mask=sample["txt_mask"].flip(0))):
                torch.save(dict(sample, **invalid), path)
                with self.assertRaises(ValueError):
                    exp.StudentCache()[2]

    def test_paired_samples_noise_times_and_masks(self):
        def draw(cfg, calibration=False):
            order = exp.indices(cfg)[int(calibration)][:8]
            batches = list(exp.batches(TinyCache(), order, cfg, "cpu", torch.float32,
                                       calibration=calibration, workers=0))
            return {k: torch.cat([b[k] for b in batches]) for k in batches[0]}

        ref = draw(self.config())
        for arm, micro in (("D", 1), ("drift", 2), ("F", 4), ("P31", 4)):
            torch.rand(16)
            other = draw(self.config(arm, micro=micro))
            for k, v in ref.items():
                self.assertTrue(torch.equal(v, other[k]), k)
        self.assertEqual(ref["txt_mask"].sum().item(), 40)
        self.assertFalse(torch.equal(ref["noise"][:4], ref["noise"][4:]))
        self.assertFalse(torch.equal(ref["noise"], draw(self.config(seed=682))["noise"]))
        self.assertTrue(torch.equal(draw(self.config(), True)["noise"], draw(self.config(seed=682), True)["noise"]))

    def test_fixed_rates_and_dynamic_gates(self):
        for arm in ("P", "F", "P31"):
            cfg = self.config(arm)
            policy = cfg["apra"]
            self.assertEqual({policy[k] for k in ("up", "mid", "down")}, {policy["up"]})
            self.assertFalse(policy["rollback"])
            self.assertIsNone(policy["gates"])
            self.assertEqual(cfg["block"]["remove_first"], [6, 10] if arm == "P31" else [6, 8, 10, 13])
            for group, endpoint in zip(cfg["groups"], (0.077564625, 0.3102585, 0.3102585,
                                                        0.15512925, 0.077564625, 0.15512925), strict=True):
                self.assertAlmostEqual(group["init"] * policy["up"]**4, endpoint)
        cfg = self.config("D")
        self.assertEqual(set(cfg["apra"]["gates"]), {"hps_ref", "traj_ref"})
        self.assertTrue(cfg["apra"]["rollback"])
        self.assertIsNone(cfg["apra"]["target_param_ratio"])

    def test_cpu_training_export_and_guards(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        class Gate:
            def set_trained_steps(self, n):
                self.n = n

            def __call__(self, model):
                # Reject D's first attempt only. The next attempt must use ckpt_2 again.
                high = getattr(self, "calls", 0) == 1
                self.calls = getattr(self, "calls", 0) + 1
                self.last = dict(hps_abs=0.2, ref_ckpt=getattr(self, "n", 0),
                                 hps_ref=0.1 if high else 0.0, traj_ref=0.0)
                return 0.0

        def cpu_train(arm, cfg, dest):
            cfg = copy.deepcopy(cfg)
            cfg["recover"]["use_8bit_adam"] = False
            model = tiny_transformer(heads=4, head_dim=16).eval().requires_grad_(False)
            return exp.train_model(arm, cfg, dest, model, Gate(), TinyCache(), workers=0)

        with TemporaryDirectory() as tmp, patch.object(exp, "OUTPUT", Path(tmp)), \
                patch.object(exp, "verify_data"), patch.object(exp, "digest", return_value="test"), \
                patch.object(exp, "train", side_effect=cpu_train) as train:
            folder = Path(tmp) / "smoke/s681_m4"
            with self.assertRaises(ValueError):
                exp.run("D", 681, 4, True)
            train.assert_not_called()
            for arm in ("drift", "P", "F", "P31", "D"):
                with patch.object(exp.apra, "build_optimizer", wraps=exp.apra.build_optimizer) as optimizer:
                    info = exp.run(arm, 681, 4, True)
                    self.assertEqual(optimizer.call_count, 6)
                self.assertEqual(info["trained_steps"], 5 if arm == "D" else 6)
                self.assertEqual(exp.run(arm, 681, 4, True), info)
                if arm == "drift":
                    self.check_reference(folder)
                    continue
                self.assertEqual(info["attempted_steps"], 6)
                self.assertFalse(info["target_met"])
                self.assertEqual(info["target_params"], exp.LARGE_TARGET if arm == "P31" else exp.TARGET)
                model = load_transformer(str(folder / arm / "final"), dtype=torch.float32)
                self.assertEqual(exp.count_params(model), info["params_final"])
                self.assertEqual(len(model.single_transformer_blocks), 18 if arm == "P31" else 16)
            self.assertEqual(train.call_count, 5)
            history = json.loads((folder / "D/history.json").read_text())
            self.assertEqual([r["aux"]["ref_ckpt"] for r in history["rounds"]], [2, 2, 3, 4, 5])
            (folder / "drift/ckpt_1/model.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                exp.run("drift", 681, 4, True)
            with self.assertRaises(ValueError):
                exp.verify_run(folder / "P", "P", dict(config=self.config("P", seed=682)))
            with patch.object(exp, "train", side_effect=exp.cutoff), self.assertRaises(TimeoutError):
                exp.run("P", 682, 4, True)
            self.assertFalse((Path(tmp) / "smoke/s682_m4/P").exists())

    def check_reference(self, folder):
        cfg = exp.experiment_config("D", 681, 4, True, folder)
        cfg["eval"].update(width=64, height=64)
        model = tiny_transformer(heads=4, head_dim=16).eval()
        hps = Mock(spec=exp.HPSEvaluator, return_value=0.05, mean=0.15, per_item=[], per_step=[])
        with patch.object(exp, "TextEncoder") as encoder, patch.object(exp, "load_vae"), \
                patch.object(exp, "read_prompts", return_value=["a"] * 4), \
                patch.object(exp, "load_scheduler", return_value=exp.load_scheduler(None)), \
                patch.object(exp, "HPSEvaluator", return_value=hps), patch.object(torch.cuda, "empty_cache"):
            encoder.return_value.encode.side_effect = lambda prompts: torch.zeros(len(prompts), 8, 32)
            evaluator = exp.make_evaluator(model, cfg, "cpu", torch.float32)
            evaluator.set_trained_steps(1)
            evaluator(model)
            self.assertEqual(evaluator.last["ref_ckpt"], 1)
            self.assertAlmostEqual(evaluator.last["hps_ref"], 0.05)
            self.assertTrue(torch.isfinite(torch.tensor(evaluator.last["traj_ref"])))


if __name__ == "__main__":
    unittest.main()
