import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class CompositionTests(unittest.TestCase):
    def module(self):
        path = ROOT / "scripts/task1_composition.py"
        self.assertTrue(path.is_file(), "missing explicit composition evaluator")
        spec = importlib.util.spec_from_file_location("composition", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_count_requires_exact_all_requested_objects(self):
        module = self.module()
        meta = {"category": "counting", "objects": {"cat": 2}}
        cat = {"label": "cat", "box": [0, 0, 10, 10], "score": 0.9}
        self.assertFalse(module.check_composition(meta, [cat], {}))
        self.assertTrue(module.check_composition(meta, [cat, dict(cat, box=[20, 0, 30, 10])], {}))
        meta["prompt"] = "exactly two cats and no other objects"
        dog = {"label": "dog", "box": [40, 0, 50, 10], "score": .9}
        self.assertFalse(module.check_composition(meta, [cat, dict(cat, box=[20, 0, 30, 10]), dog], {}))

    def test_position_and_color_binding(self):
        module = self.module()
        detections = [{"label": "cat", "box": [0, 0, 10, 10], "score": 0.9},
                      {"label": "dog", "box": [30, 0, 40, 10], "score": 0.9}]
        meta = {"category": "position", "objects": {"cat": 1, "dog": 1}, "relation": ["cat", "left of", "dog"]}
        self.assertTrue(module.check_composition(meta, detections, {}))
        meta["relation"] = ["dog", "left of", "cat"]
        self.assertFalse(module.check_composition(meta, detections, {}))
        meta = {"category": "attribute_binding", "objects": {"cat": 1, "dog": 1},
                "colors": {"cat": "red", "dog": "blue"}}
        self.assertTrue(module.check_composition(meta, detections, {"cat": 0.9, "dog": 0.8}))
        self.assertFalse(module.check_composition(meta, detections, {"cat": 0.9, "dog": 0.2}))

if __name__ == "__main__":
    unittest.main()
