"""layer_matching 单元测试：linear_cka 与 select_monotonic_layers。

TDD 先写测试（RED），再补实现（GREEN）。全程 CPU、FP64、固定 seed，不加载真实模型。
"""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ecflux.distill.layer_matching import linear_cka, select_monotonic_layers  # noqa: E402


def _gen(n=24, d=5, t=4, seed=2024):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, d, generator=g, dtype=torch.float64),
            torch.randn(n, t, generator=g, dtype=torch.float64))


class LinearCkaTests(unittest.TestCase):
    def test_identical_scores_one(self):
        X, _ = _gen()
        score = linear_cka(X, X.clone())
        self.assertIsInstance(score, float)
        self.assertAlmostEqual(score, 1.0, places=10)

    def test_orthogonal_channel_transform_invariant(self):
        X, _ = _gen()
        R, _ = torch.linalg.qr(torch.randn(5, 5, generator=torch.Generator().manual_seed(99), dtype=torch.float64))
        base = linear_cka(X, X.clone())
        rotated = linear_cka(X @ R, X.clone())
        self.assertAlmostEqual(base, 1.0, places=10)
        self.assertAlmostEqual(rotated, base, places=10)

    def test_identical_after_rotation_and_scaling(self):
        X, _ = _gen()
        R, _ = torch.linalg.qr(torch.randn(5, 5, generator=torch.Generator().manual_seed(7), dtype=torch.float64))
        X2 = (X @ R) * 3.5
        self.assertAlmostEqual(linear_cka(X, X2), 1.0, places=10)

    def test_orthogonal_observation_features_near_zero(self):
        g = torch.Generator().manual_seed(11)
        X = torch.randn(200, 6, generator=g, dtype=torch.float64)
        Y = torch.randn(200, 6, generator=g, dtype=torch.float64)  # 独立观测 -> Gram 近似正交
        score = linear_cka(X, Y)
        self.assertLess(abs(score), 0.2)

    def test_rejects_bad_inputs(self):
        X, Y = _gen(n=10, d=3, t=2)
        with self.assertRaises(ValueError):
            linear_cka(X, Y[:9])          # N mismatch
        with self.assertRaises(ValueError):
            linear_cka(X[:1], Y[:1])      # N < 2
        bad = X.clone()
        bad[0, 0] = float("inf")
        with self.assertRaises(ValueError):
            linear_cka(bad, Y)            # nonfinite
        const = torch.ones(10, 3, dtype=torch.float64)  # 每列常数 -> 中心化后全 0 -> 零分母
        with self.assertRaises(ValueError):
            linear_cka(const, Y)


class SelectMonotonicLayersTests(unittest.TestCase):
    def test_returns_tagged_best_pair_and_single(self):
        double = [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9],
                  [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]]
        single = [0.01 * k for k in range(24)]
        single[17] = 0.95                      # single 峰值
        result = select_monotonic_layers(double, single)
        # 两条分量均递增，最优 i<j 为 (6, 7) -> 0.7+0.8=1.5，优于 (0,7)=0.9。
        self.assertEqual(result, ["double:6", "double:7", "single:17"])

    def test_global_monotonic_pair_beats_greedy_individual_max(self):
        # 个体最大在 late(first=7) / early(second=0)，但单调 i<j 不足以配对；
        # 全局最优是 i=1,j=2 -> 0.39+0.40=0.79（手算校验）。
        double = [[0.10, 0.39, 0.20, 0.05, 0.01, 0.02, 0.03, 0.90],
                  [0.95, 0.10, 0.40, 0.05, 0.01, 0.02, 0.03, 0.04]]
        single = [0.0] * 24
        result = select_monotonic_layers(double, single)
        self.assertEqual(result[:2], ["double:1", "double:2"])

    def test_pair_ties_lexicographic_earliest(self):
        double = [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                  [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        single = [0.0] * 24
        result = select_monotonic_layers(double, single)
        self.assertEqual(result[:2], ["double:0", "double:1"])

    def test_single_ties_earliest(self):
        double = [[0.0] * 8, [0.0] * 8]
        single = [0.0] * 24
        self.assertEqual(select_monotonic_layers(double, single)[2], "single:0")

    def test_rejects_bad_inputs(self):
        good_d = [[0.0] * 8, [0.0] * 8]
        good_s = [0.0] * 24
        with self.assertRaises(ValueError):
            select_monotonic_layers([[0.0] * 8], good_s)        # double 需两条
        with self.assertRaises(ValueError):
            select_monotonic_layers([good_d[0], [0.0] * 7], good_s)  # 长度非 8
        with self.assertRaises(ValueError):
            select_monotonic_layers(good_d, [0.0] * 23)         # single 长度非 24
        bad = [list(r) for r in good_d]
        bad[0][0] = float("nan")
        with self.assertRaises(ValueError):
            select_monotonic_layers(bad, good_s)                # nonfinite


if __name__ == "__main__":
    unittest.main()
