import itertools
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ecflux.data import FixedMixDataset
from ecflux.distill.trainer import PairedOrder


class TrainingContractTest(unittest.TestCase):
    def test_order_on_resume(self):
        expected = list(itertools.islice(PairedOrder(64, 51, 0), 256))
        for start in range(0, 256, 64):
            self.assertEqual(sorted(expected[start:start + 64]), list(range(64)))
        self.assertNotEqual(expected[:64], expected[64:128])
        self.assertNotEqual(expected[:64], list(itertools.islice(PairedOrder(64, 52, 0), 64)))
        for offset in (0, 2, 64, 68, 127, 150):
            self.assertEqual(expected[offset:], list(itertools.islice(PairedOrder(64, 51, offset), 256 - offset)))

    def test_fixed_mix(self):
        with TemporaryDirectory() as tmp:
            roots = [str(Path(tmp) / p) for p in ("source", "extra")]
            for root, n in zip(roots, (100, 4)):
                Path(root).mkdir()
                for i in range(n):
                    (Path(root) / f"{i}.pt").touch()
            mix = FixedMixDataset(roots, 451)
            self.assertEqual(len(mix), 100)
            self.assertEqual(len(mix.slots), 20)
            self.assertEqual(Counter(mix.slots.values()), {i: 5 for i in range(4)})
            self.assertEqual(mix.slots, FixedMixDataset(roots, 451).slots)
            self.assertNotEqual(mix.slots, FixedMixDataset(roots, 452).slots)
