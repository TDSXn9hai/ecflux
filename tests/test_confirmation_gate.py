from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ConfirmationGateTests(unittest.TestCase):
    def test_4b_hidden_route_passes_development_gate(self):
        from scripts.summarize_teacher_alignment import paired_gate
        baseline = [{"H": .2569164329022169, "C": .4296875},
                    {"H": .2570619383454323, "C": .4140625}]
        candidate = [{"H": .2570565475523472, "C": .4296875},
                     {"H": .25673952281475065, "C": .4375}]
        self.assertTrue(paired_gate(baseline, candidate))

    def test_heterogeneous_routes_fail_gate(self):
        from scripts.summarize_teacher_alignment import paired_gate
        v9 = [{"H": .2542711439356208, "C": .4765625},
              {"H": .25444567799568174, "C": .421875}]
        m = [{"H": .25476229064166545, "C": .40625},
             {"H": .25533266201615334, "C": .3828125}]
        f = [{"H": .25461942359805106, "C": .3671875},
             {"H": .25514911603182555, "C": .3828125}]
        self.assertFalse(paired_gate(v9, m))
        self.assertFalse(paired_gate(v9, f))

    def test_gate_rejects_hps_drop_beyond_tolerance(self):
        from scripts.summarize_teacher_alignment import paired_gate
        self.assertFalse(paired_gate([{"H": .26, "C": .4}], [{"H": .256, "C": .5}]))

    def test_mismatched_seed_count_rejected(self):
        from scripts.summarize_teacher_alignment import paired_gate
        with self.assertRaises(ValueError):
            paired_gate([{"H": .26, "C": .4}], [])
