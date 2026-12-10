import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class SchedulingTests(unittest.TestCase):
    def module(self):
        path = ROOT / "scripts/task1_driver.py"
        self.assertTrue(path.is_file(), "missing deadline-aware experiment driver")
        spec = importlib.util.spec_from_file_location("driver", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_formal_gate_requires_composition_and_hps(self):
        module = self.module()
        base = [{"H": .25, "C": .50}, {"H": .25, "C": .50}]
        self.assertTrue(module.worth_formal(base, [{"H": .251, "C": .52}, {"H": .252, "C": .51}]))
        self.assertFalse(module.worth_formal(base, [{"H": .27, "C": .40}, {"H": .27, "C": .41}]))
        with self.assertRaises(ValueError):
            module.worth_formal(base, [{"H": .3}, {"H": .3}])

    def test_budget_gate_preserves_finish_and_evaluation_reserve(self):
        module = self.module()
        self.assertTrue(module.fits_deadline(now=0, stop=1000, steps=20, seconds_per_step=10, evaluation_seconds=100))
        self.assertFalse(module.fits_deadline(now=0, stop=250, steps=20, seconds_per_step=10, evaluation_seconds=100))

if __name__ == "__main__":
    unittest.main()
