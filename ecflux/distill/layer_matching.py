"""层匹配（独立模块）：线性 CKA 相似度与单调层对/单层选择。

linear_cka(X, Y)：按观测（行）中心化后计算线性 CKA，score = sum(KL)/sqrt(sum(K²)·sum(L²))。
select_monotonic_layers(double, single)：在 double 的两条长度 8 分数列表中枚举 i<j 最大化
double[0][i]+double[1][j]（并列取字典序最早），single 取长度 24 中最大（并列最早），
返回标签 ["double:i", "double:j", "single:k"]。
"""

import math

import torch


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """线性 CKA，返回 float。全程 FP64，CPU。

    X: (N, D)，Y: (N, T)。按观测（行）中心化，K = Xc @ Xc.T，L = Yc @ Yc.T，
    score = sum(KL) / sqrt(sum(K²)·sum(L²))。
    - 非 2D / N 不一致 / N < 2 -> ValueError
    - 非有限值 -> ValueError
    - 零分母（任一 Gram 全 0）-> ValueError
    """
    if X.dim() != 2 or Y.dim() != 2:
        raise ValueError(f"X and Y must be 2D, got {X.dim()}D and {Y.dim()}D")
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"N mismatch: X has {X.shape[0]} rows, Y has {Y.shape[0]}")
    if X.shape[0] < 2:
        raise ValueError(f"N must be >= 2, got {X.shape[0]}")
    if not torch.isfinite(X).all() or not torch.isfinite(Y).all():
        raise ValueError("X and Y must be finite")

    x = X.to(torch.float64)
    y = Y.to(torch.float64)
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    k = xc @ xc.T
    l = yc @ yc.T
    sum_k_sq = (k * k).sum()
    sum_l_sq = (l * l).sum()
    denom = torch.sqrt(sum_k_sq * sum_l_sq)
    if not torch.isfinite(denom) or float(denom) == 0.0:
        raise ValueError("zero denominator: Gram matrix is all-zero (constant features)")
    return float((k * l).sum() / denom)


def _check_scores(scores, name: str, expected_len: int) -> list:
    row = list(scores)
    if len(row) != expected_len:
        raise ValueError(f"{name} length must be {expected_len}, got {len(row)}")
    for v in row:
        if not math.isfinite(v):
            raise ValueError(f"{name} contains non-finite value: {v}")
    return row


def select_monotonic_layers(double_scores, single_scores) -> list:
    """选择单调最优层对与最优单层，返回 ["double:i", "double:j", "single:k"]。

    - double_scores: 两条长度 8 的分数列表；枚举 i<j 最大化 double[0][i]+double[1][j]，
      并列取字典序最早 (i, j)。
    - single_scores: 长度 24 的分数列表；取最大，并列取最小索引。
    - 尺寸不符 / 非有限值 -> ValueError。
    """
    if len(double_scores) != 2:
        raise ValueError(f"double_scores must have 2 rows, got {len(double_scores)}")
    first = _check_scores(double_scores[0], "double_scores[0]", 8)
    second = _check_scores(double_scores[1], "double_scores[1]", 8)
    single = _check_scores(single_scores, "single_scores", 24)

    best_i, best_j, best = 0, 1, -math.inf
    for i in range(8):
        for j in range(i + 1, 8):
            total = first[i] + second[j]
            if total > best:  # 严格大于 -> 并列保留字典序最早
                best_i, best_j, best = i, j, total

    best_k, best_s = 0, single[0]
    for k in range(1, 24):
        if single[k] > best_s:
            best_k, best_s = k, single[k]

    return [f"double:{best_i}", f"double:{best_j}", f"single:{best_k}"]
