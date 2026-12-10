"""真实诊断/校准划分不修改训练集，不含校准样本进诊断。"""
import importlib.util
from pathlib import Path
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]

class PreparationTests(unittest.TestCase):
    def module(self):
        path = ROOT / "scripts" / "prepare_task1.py"
        self.assertTrue(path.is_file(), "missing task1 real-data preparation")
        spec = importlib.util.spec_from_file_location("prepare_task1", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_deterministic_length_stratification(self):
        module = self.module()
        rows = [{"image": f"img{i}.png", "caption": f"caption{i}"} for i in range(60)]
        selected = module.pick_diagnostics(rows, list(range(60)), per_stratum=4)
        self.assertEqual(len(selected), 12)
        self.assertEqual(len({r["image"] for r in selected}), 12)
        self.assertEqual(selected, module.pick_diagnostics(rows, list(range(60)), 4))
        self.assertEqual({r["length_stratum"] for r in selected}, {"short", "medium", "long"})

    def test_calibration_partition_disjoint(self):
        module = self.module()
        rows = [{"image": str(i), "caption": str(i)} for i in range(1000)]
        select, confirm = module.partition_calibration(rows, 400)
        self.assertEqual((len(select), len(confirm)), (400, 600))
        self.assertFalse({r["image"] for r in select} & {r["image"] for r in confirm})

    def test_invalid_mask_or_latent_shape_rejected(self):
        module = self.module()
        sample = {"latents": torch.zeros(128, 32, 32), "prompt_embeds": torch.zeros(512, 7680),
                  "teacher_prompt_embeds": torch.zeros(512, 12288),
                  "txt_mask": torch.ones(512), "teacher_txt_mask": torch.ones(512)}
        module.validate_sample(sample)
        sample["txt_mask"] = torch.zeros(512)
        with self.assertRaises(ValueError):
            module.validate_sample(sample)
        sample["txt_mask"] = torch.ones(511)
        with self.assertRaises(ValueError):
            module.validate_sample(sample)

if __name__ == "__main__":
    unittest.main()
