import unittest

import numpy as np

from scripts import stage7_reference as ref


class FixedReferenceTest(unittest.TestCase):
    def test_seeds_paired_before_resampling(self):
        groups = {"a": np.array([0., 1.]), "b": np.array([0.5])}
        data = {name: groups for name in ref.HISTORY}
        data["student_s683_2400"] = {"a": np.array([0., 0.]), "b": np.array([0.])}
        data["student_s684_2400"] = {"a": np.array([0., 2.]), "b": np.array([1.])}
        out = ref.summarize(data, ("student",), 100)
        result = out["candidates"]["student"]
        self.assertEqual(result["vs_full"]["ci95"], [0., 0.])
        self.assertEqual(result["vs_full_by_seed"]["683"]["macro"], -0.5)
        self.assertEqual(result["vs_full_by_seed"]["684"]["macro"], 0.5)
        self.assertEqual(len(out["history"]), 4)

    def test_missing_seed_cannot_get_average(self):
        data = {name: {"a": np.array([0.])} for name in ref.HISTORY}
        data["student_s683_2400"] = data["full"]
        with self.assertRaises(KeyError):
            ref.summarize(data, ("student",), 10)

    def test_different_prompt_groups_rejected(self):
        with self.assertRaises(ValueError):
            ref.mean_groups({"a": np.zeros(2)}, {"a": np.zeros(1)})
        with self.assertRaises(ValueError):
            ref.mean_groups({"a": np.zeros(2)}, {"b": np.zeros(2)})
