"""任务1预检：缺真实训练数据时拒绝启动，五目标预算完全相同。"""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ManifestTests(unittest.TestCase):
    def load_module(self):
        path = ROOT / "scripts" / "prepare_distill_ablation.py"
        self.assertTrue(path.is_file(), "缺少消融预检入口")
        spec = importlib.util.spec_from_file_location("prepare_distill_ablation", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_missing_training_data_is_blocked(self):
        module = self.load_module()
        result = module.build_manifest(
            train_index="/nonexistent/training.jsonl",
            student="/nonexistent/student",
            teacher="/nonexistent/teacher",
            output_root="/nonexistent/new-output",
            seeds=[42, 43], steps=4000, batch_size=64,
            lambda_hid=0.1, lambda_attn=5.0,
        )
        self.assertEqual(result["status"], "blocked")
        self.assertTrue(result["blockers"])
        self.assertFalse(result["launch_allowed"])

    def test_plan_has_equal_budget_and_five_distinct_targets(self):
        module = self.load_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "training.jsonl"
            index.write_text(json.dumps({"image": "missing.jpg", "caption": "training photo"}) + "\n")
            result = module.build_manifest(
                train_index=str(index), student=str(root / "student"),
                teacher=str(root / "teacher"), output_root=str(root / "outputs"),
                seeds=[42, 43], steps=4000, batch_size=64,
                lambda_hid=0.1, lambda_attn=5.0,
            )
        self.assertEqual(len(result["runs"]), 10)
        self.assertEqual({run["seed"] for run in result["runs"]}, {42, 43})
        self.assertEqual(
            {run["name"] for run in result["runs"]},
            {"vel_only", "vel_hid", "vel_attn", "full", "gt_rf"},
        )
        self.assertEqual({run["steps"] for run in result["runs"]}, {4000})
        self.assertEqual({run["batch_size"] for run in result["runs"]}, {64})
        self.assertEqual(len({run["out"] for run in result["runs"]}), 10)
        gt = next(run for run in result["runs"] if run["name"] == "gt_rf")
        self.assertFalse(gt["distill"]["use_vel"])
        self.assertEqual(gt["distill"]["lambda_gt"], 1.0)
        self.assertFalse(gt["distill"]["use_hid"])
        self.assertFalse(gt["distill"]["use_attn"])
        self.assertEqual(result["status"], "blocked", "缺图片/模型不得标ready")

    def test_nonpositive_budget_and_duplicate_seeds_rejected(self):
        module = self.load_module()
        base = dict(train_index="missing", student="missing", teacher="missing",
                    output_root="new", seeds=[42, 43], steps=4000,
                    batch_size=64, lambda_hid=0.1, lambda_attn=5.0)
        for override in ({"steps": 0}, {"batch_size": 0}, {"seeds": [42, 42]}, {"seeds": [42]}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                module.build_manifest(**dict(base, **override))

    def test_non_image_does_not_count_as_valid_training(self):
        module = self.load_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fake.jpg").write_text("not an image")
            index = root / "train.jsonl"
            index.write_text(json.dumps({"image": "fake.jpg", "caption": "a photo"}) + "\n")
            blockers = []
            info = module.check_training(index, blockers, excluded_images=set())
        self.assertEqual(info["valid_record_count"], 0)
        self.assertTrue(any("image" in item for item in blockers))

    def test_known_validation_original_image_is_excluded(self):
        module = self.load_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = root / "train.jsonl"
            index.write_text(json.dumps({"image": "images/000444.png", "caption": "photo"}) + "\n")
            blockers = []
            info = module.check_training(index, blockers, excluded_images={"000444.png"})
        self.assertEqual(info["valid_record_count"], 0)
        self.assertTrue(any("held-out" in item for item in blockers))

    def test_invalid_model_format_blocked(self):
        module = self.load_module()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            path.write_text("not model weights")
            blockers = []
            module.check_weight_file(path, blockers)
        self.assertTrue(any("weight format" in item for item in blockers))

    def test_renamed_symlink_to_heldout_original_is_excluded(self):
        module = self.load_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from PIL import Image
            Image.new("RGB", (2, 2)).save(root / "heldout.png")
            (root / "training_alias.png").symlink_to(root / "heldout.png")
            index = root / "train.jsonl"
            index.write_text(json.dumps({"image": "training_alias.png", "caption": "photo"}) + "\n")
            blockers = []
            module.check_training(index, blockers, excluded_images={"heldout.png"})
        self.assertTrue(any("held-out" in item for item in blockers))

    def test_wrong_shard_assignment_is_blocked(self):
        module = self.load_module()
        import torch
        from safetensors.torch import save_file
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file({"a": torch.ones(1)}, str(root / "a.safetensors"))
            save_file({"b": torch.ones(1)}, str(root / "b.safetensors"))
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "b.safetensors", "b": "a.safetensors"}}))
            blockers = []
            module.check_weights(root, blockers)
        self.assertTrue(any("shard" in item for item in blockers))


if __name__ == "__main__":
    unittest.main()
