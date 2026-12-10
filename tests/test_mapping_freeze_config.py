from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class MappingFreezeConfigTests(unittest.TestCase):
    def test_m_f_configs_differ_only_in_projector_freeze(self):
        from scripts.run_projector_P import mapped_config
        layers = ["double:4", "double:7", "single:12"]
        m = mapped_config(173, Path("/repo"), Path("/out"), .2, 800, layers, False)
        f = mapped_config(173, Path("/repo"), Path("/out"), .2, 800, layers, True)
        self.assertEqual(m["distill"]["teacher_hidden_layers"], layers)
        self.assertFalse(m["distill"]["freeze_projectors"])
        self.assertTrue(f["distill"]["freeze_projectors"])
        f["distill"]["freeze_projectors"] = False
        self.assertEqual(m, f)
