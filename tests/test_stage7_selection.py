import unittest

import numpy as np

from scripts import stage7_selection as selection


class SelectionTests(unittest.TestCase):
    def test_same_grade_and_na(self):
        grades = np.array([[1, 1], [0, 0], [-1, 1], [-1, -1]])
        scores = np.array([[2, 1]] * 4)
        result = selection.estimate(grades, scores, np.array([[0, 1, 0, 3], [2, 3, 2, 3]]))
        self.assertEqual(result["both_visible"], 2)
        self.assertEqual(result["correct"]["value"], None)
        self.assertEqual(result["error_delta"], dict(value=0, ci95=[0, 0], valid_draws=1))
        self.assertEqual(result["random_na"], 3/8)
        self.assertEqual(result["selected_na"], 1/2)

    def test_wins_losses_ties_and_swap(self):
        grades = np.array([[1, 0], [0, 1], [0, 1], [1, 0], [1, 1]])
        scores = np.array([[1, 3], [2, 2], [3, 5], [0, 3], [1, 0]])
        samples = np.array([[0, 1, 2, 3, 4], [4, 4, 4, 4, 4]])
        result = selection.estimate(grades, scores, samples)
        self.assertEqual(result["ties_on_discordant"], 1)
        self.assertEqual(result["correct"]["value"], 2.5/4)
        self.assertEqual(result["error_delta"]["value"], -0.1)
        self.assertEqual(result["correct"]["valid_draws"], 1)
        self.assertEqual(result, selection.estimate(grades[:, ::-1], scores[:, ::-1], samples))

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            selection.estimate(np.array([[0, 0]]), np.array([[0, np.nan]]), np.array([[0]]))
        row = dict(prompt_id="people-001", seed=812, model="full")
        for rows in [[row], [row, row]]:
            with self.assertRaises(ValueError):
                selection.grid(rows, "full")
