import importlib.util
from pathlib import Path
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[1]


class RescoreTests(unittest.TestCase):
    def module(self):
        path = ROOT / "scripts/task1_rescore.py"
        self.assertTrue(path.is_file(), "missing versioned saved-detection reassessment")
        spec = importlib.util.spec_from_file_location("rescore", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def case(self):
        meta = {"id": "one", "category": "counting", "objects": {"cat": 1},
                "prompt": "exactly one cat and no other objects"}
        cat = {"label": "cat", "box": [0, 0, 10, 10], "score": .9}
        record = {"id": "one", "category": "counting", "correct": False,
                  "detections": [cat, dict(cat, label="animal")], "color_yes": {}}
        return [meta], {"results": [record], "C": 0., "categories": {"counting": 0.}}

    def test_saved_records_reproduce_legacy_and_target_only_counts(self):
        module = self.module()
        prompts, old = self.case()
        new = module.rescore_records(prompts, old)
        self.assertEqual(new["C"], 1.)
        self.assertEqual(new["legacy_C"], 0.)
        self.assertEqual(new["changed_ids"], ["one"])
        self.assertTrue(new["results"][0]["correct"])
        self.assertFalse(old["results"][0]["correct"])

    def test_refuses_duplicate_or_missing_ids(self):
        module = self.module()
        prompts, old = self.case()
        with self.assertRaises(ValueError):
            module.rescore_records(prompts + prompts, old)
        old["results"] = []
        with self.assertRaises(ValueError):
            module.rescore_records(prompts, old)

    def test_refuses_nonreproducible_legacy_results(self):
        module = self.module()
        prompts, old = self.case()
        old["results"][0]["correct"] = True
        with self.assertRaises(ValueError):
            module.rescore_records(prompts, old)

    def test_rejects_cross_group_checkpoint_identity(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            (checkpoint / "model.safetensors").write_bytes(b"fixture")
            manifest = {"checkpoint_sha256": module.composition.sha(checkpoint / "model.safetensors")}
            quality = {"student": str(checkpoint), "seed": 1001}
            module.validate_student_identity(quality, manifest, checkpoint)
            quality["student"] = str(checkpoint / "other")
            with self.assertRaises(ValueError):
                module.validate_student_identity(quality, manifest, checkpoint)

    def test_rejects_changed_rule_even_if_booleans_equal(self):
        module = self.module()
        rules = {"detector_threshold": .5, "nms_iou": .5, "vqa_yes_threshold": .5,
                 "geometric_rule": "strict box-center ordering"}
        module.validate_rules(rules)
        rules["nms_iou"] = .7
        with self.assertRaises(ValueError):
            module.validate_rules(rules)

    def test_hps_rejects_duplicate_and_wrong_prompt(self):
        module = self.module()
        expected = {"one": {"prompt": "cat"}}
        records = [{"id": "one", "prompt": "cat", "seed": 1001, "hps": .2, "category": "pexels"}]
        module.validate_hps_records(records, expected)
        with self.assertRaises(ValueError):
            module.validate_hps_records(records + records, expected)
        records[0]["prompt"] = "dog"
        with self.assertRaises(ValueError):
            module.validate_hps_records(records, expected)


if __name__ == "__main__":
    unittest.main()
