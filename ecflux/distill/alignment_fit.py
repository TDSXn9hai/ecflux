"""Ridge 投影拟合与正则强度选择（独立模块）。

ridge_projector：闭式求解 W = (A + alpha·I)^{-1} B^T，用于把学生特征线性对齐到教师特征。
select_regularization：在给定候选 alpha 与验证损失中挑选最优 alpha（并列取最大 alpha）。
"""

import torch


def ridge_projector(A: torch.Tensor, B: torch.Tensor, alpha: float) -> torch.Tensor:
    """闭式岭投影：返回 W = (A + alpha·I)^{-1} B^T，形状 (T, D)。

    A: (D, D) 小矩阵（如学生特征 Gram）；B: (D, T)。全程 FP64 求解，返回 FP32 且位于 input device。
    - shape 非方 / B 首维与 A 不符 -> ValueError
    - A / B 含非有限值 -> ValueError
    - alpha <= 0 -> ValueError
    - 奇异不处理，向上传播 torch 的 RuntimeError / LinAlgError
    """
    if A.dim() != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square (D, D), got {tuple(A.shape)}")
    if B.dim() != 2 or B.shape[0] != A.shape[0]:
        raise ValueError(f"B must be (D, T) with D={A.shape[0]}, got {tuple(B.shape)}")
    if alpha <= 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if not torch.isfinite(A).all() or not torch.isfinite(B).all():
        raise ValueError("A and B must be finite")

    device = A.device
    a64 = A.to(torch.float64)
    b64 = B.to(torch.float64).to(device)
    eye = torch.eye(a64.shape[0], dtype=torch.float64, device=device)
    w = torch.linalg.solve(a64 + alpha * eye, b64).T
    return w.to(torch.float32)


def select_regularization(scores: dict) -> float:
    """从 {alpha: val_loss} 选择最小 loss 的 alpha；并列取最大 alpha。

    empty 或任一非有限值 -> ValueError。
    """
    if not scores:
        raise ValueError("scores must be non-empty")
    if not all(torch.isfinite(torch.tensor(v, dtype=torch.float64)) for v in scores.values()):
        raise ValueError("scores must be finite")
    return max(scores, key=lambda a: (-scores[a], a))
