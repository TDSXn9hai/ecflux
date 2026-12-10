from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class RidgeProjectorTests(unittest.TestCase):
    def module(self):
        from ecflux.distill import alignment_fit
        return alignment_fit

    def test_literal_known_solution(self):
        # A = diag(2, 3), B = [[4, 0], [0, 6]], alpha = 1
        # W = (A + alpha I)^{-1} B^T = [[4/3, 0], [0, 6/4]]
        a = torch.diag(torch.tensor([2.0, 3.0], dtype=torch.float64))
        b = torch.tensor([[4.0, 0.0], [0.0, 6.0]], dtype=torch.float64)
        w = self.module().ridge_projector(a, b, 1.0)
        expected = torch.tensor([[4.0 / 3.0, 0.0], [0.0, 6.0 / 4.0]], dtype=torch.float64)
        self.assertEqual(w.shape, (2, 2))
        self.assertEqual(w.dtype, torch.float32)
        torch.testing.assert_close(w, expected.to(torch.float32))

    def test_output_shape_is_t_by_d(self):
        a = torch.eye(4, dtype=torch.float64)
        b = torch.zeros(4, 7, dtype=torch.float64)
        w = self.module().ridge_projector(a, b, 0.5)
        self.assertEqual(w.shape, (7, 4))

    def test_solves_in_fp64_and_returns_fp32_on_input_device(self):
        a = torch.diag(torch.tensor([2.0, 3.0]))
        b = torch.tensor([[4.0, 0.0], [0.0, 6.0]])
        w = self.module().ridge_projector(a, b, 1.0)
        self.assertEqual(w.dtype, torch.float32)
        self.assertEqual(w.device, a.device)

    def test_rejects_non_square_a(self):
        with self.assertRaises(ValueError):
            self.module().ridge_projector(torch.zeros(2, 3, dtype=torch.float64),
                                          torch.zeros(2, 2, dtype=torch.float64), 1.0)

    def test_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            self.module().ridge_projector(torch.zeros(2, 2, dtype=torch.float64),
                                          torch.zeros(3, 2, dtype=torch.float64), 1.0)

    def test_rejects_alpha_non_positive(self):
        a = torch.eye(2, dtype=torch.float64)
        b = torch.zeros(2, 2, dtype=torch.float64)
        with self.assertRaises(ValueError):
            self.module().ridge_projector(a, b, 0.0)
        with self.assertRaises(ValueError):
            self.module().ridge_projector(a, b, -1.0)

    def test_rejects_non_finite_inputs(self):
        a = torch.eye(2, dtype=torch.float64)
        bad_b = torch.tensor([[float("nan"), 0.0], [0.0, 1.0]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            self.module().ridge_projector(a, bad_b, 1.0)
        bad_a = torch.tensor([[float("inf"), 0.0], [0.0, 1.0]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            self.module().ridge_projector(bad_a, torch.eye(2, dtype=torch.float64), 1.0)

    def test_singular_propagates_runtime_error(self):
        # A + alpha*I singular: diag(-1, 1) + 1*I = diag(0, 2)
        a = torch.diag(torch.tensor([-1.0, 1.0], dtype=torch.float64))
        b = torch.zeros(2, 2, dtype=torch.float64)
        with self.assertRaises(RuntimeError):
            self.module().ridge_projector(a, b, 1.0)


class SelectRegularizationTests(unittest.TestCase):
    def module(self):
        from ecflux.distill import alignment_fit
        return alignment_fit

    def test_picks_min_loss_tie_breaks_to_largest_alpha(self):
        scores = {0.001: 0.5, 0.01: 0.2, 0.1: 0.2}
        self.assertEqual(self.module().select_regularization(scores), 0.1)

    def test_picks_min_loss(self):
        scores = {0.001: 0.9, 0.01: 0.1, 0.1: 0.4}
        self.assertEqual(self.module().select_regularization(scores), 0.01)

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            self.module().select_regularization({})

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            self.module().select_regularization({0.001: 0.5, 0.01: float("nan")})
        with self.assertRaises(ValueError):
            self.module().select_regularization({0.001: float("inf")})


if __name__ == "__main__":
    unittest.main()
