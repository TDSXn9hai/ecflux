from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class PrefitProtocolTests(unittest.TestCase):
    def test_fixed_spatial_indices_are_unique_and_shared(self):
        from scripts.fit_hidden_alignment import spatial_indices
        indices = spatial_indices(1024, 128)
        self.assertEqual(len(indices), 128)
        self.assertEqual(len(set(indices)), 128)
        self.assertEqual(indices[0], 0)
        self.assertLess(indices[-1], 1024)
        with self.assertRaises(ValueError):
            spatial_indices(4, 8)

    def test_rf_seed_is_deterministic_per_sample_time(self):
        from scripts.fit_hidden_alignment import rf_seed
        self.assertEqual(rf_seed(1, .5), rf_seed(1, .5))
        self.assertNotEqual(rf_seed(1, .5), rf_seed(2, .5))
        self.assertNotEqual(rf_seed(1, .5), rf_seed(1, .9))
