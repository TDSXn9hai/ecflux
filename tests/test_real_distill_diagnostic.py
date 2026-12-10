import importlib.util
from pathlib import Path
import sys
import unittest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

class RealDiagnosticTests(unittest.TestCase):
    def test_full_gradient_norm_includes_unmeasured_parameters(self):
        path = ROOT / "scripts" / "real_distill_diagnostic.py"
        self.assertTrue(path.is_file(), "missing real diagnostic runner")
        spec = importlib.util.spec_from_file_location("real_diag", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        a = torch.nn.Parameter(torch.ones(2))
        b = torch.nn.Parameter(torch.ones(2))
        loss = (3 * a).sum() + (4 * b).sum()
        self.assertAlmostEqual(module.full_gradient_norm(loss, [a, b]), 50 ** 0.5, places=6)
        self.assertIsNone(a.grad)
        self.assertIsNone(b.grad)

if __name__ == "__main__":
    unittest.main()
