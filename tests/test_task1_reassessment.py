import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_composition():
    spec = importlib.util.spec_from_file_location("composition_policy", ROOT / "scripts/task1_composition.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def det(label, box, score=.9):
    return {"label": label, "box": box, "score": score}


class CountingPolicyTests(unittest.TestCase):
    def setUp(self):
        self.module = load_composition()
        self.meta = {"category": "counting", "objects": {"cat": 1},
                     "prompt": "exactly one cat and no other objects"}
        self.cat = det("cat", [0, 0, 10, 10])

    def test_target_only_ignores_same_box_parent_labels(self):
        detections = [self.cat, det("animal", [0, 0, 10, 10]), det("carnivore", [0, 0, 10, 10])]
        self.assertTrue(self.module.check_composition(self.meta, detections, {}, counting_policy="target_only_v2"))

    def test_target_only_does_not_verify_absence_of_other_objects(self):
        self.assertTrue(self.module.check_composition(
            self.meta, [self.cat, det("dog", [40, 0, 50, 10])], {}, counting_policy="target_only_v2"))

    def test_extra_target_still_fails(self):
        self.assertFalse(self.module.check_composition(
            self.meta, [self.cat, det("cat", [20, 0, 30, 10])], {}, counting_policy="target_only_v2"))

    def test_missing_target_still_fails(self):
        self.assertFalse(self.module.check_composition(
            self.meta, [det("animal", [0, 0, 10, 10])], {}, counting_policy="target_only_v2"))

    def test_legacy_and_default_still_veto_non_target(self):
        detections = [self.cat, det("animal", [0, 0, 10, 10])]
        self.assertFalse(self.module.check_composition(self.meta, detections, {}))
        self.assertFalse(self.module.check_composition(self.meta, detections, {}, counting_policy="legacy"))

    def test_threshold_and_same_class_nms_unchanged(self):
        detections = [self.cat, dict(self.cat, score=.8), det("cat", [20, 0, 30, 10], .49)]
        self.assertTrue(self.module.check_composition(self.meta, detections, {}, counting_policy="target_only_v2"))

    def test_relation_and_color_unchanged(self):
        detections = [self.cat, det("dog", [30, 0, 40, 10])]
        meta = {"category": "position", "objects": {"cat": 1, "dog": 1},
                "relation": ["cat", "left of", "dog"], "colors": {"cat": "red"}}
        self.assertTrue(self.module.check_composition(meta, detections, {"cat": .9}, counting_policy="target_only_v2"))
        self.assertFalse(self.module.check_composition(meta, detections, {"cat": .2}, counting_policy="target_only_v2"))
        meta["relation"] = ["dog", "left of", "cat"]
        self.assertFalse(self.module.check_composition(meta, detections, {"cat": .9}, counting_policy="target_only_v2"))

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            self.module.check_composition(self.meta, [self.cat], {}, counting_policy="unknown")


if __name__ == "__main__":
    unittest.main()
