"""BCE 判别器和收益回归训练，以及旧入口使用的阈值校准。"""

import logging

import numpy as np
import torch
import torch.nn.functional as F

from .model import ComplexityRouter

logger = logging.getLogger("ecflux")


def train_router(model: ComplexityRouter, x_tr, y_tr, x_va, y_va, cfg: dict, *, objective="bce"):
    """只用验证集选轮次，同分保留最早轮次。回归的 y 为未缩放的 gap。"""
    if objective not in ("bce", "regression"):
        raise ValueError(f"unknown objective {objective!r}")
    bs, epochs = int(cfg.get("batch_size", 128)), int(cfg.get("epochs", 30))
    if not len(x_tr) or not len(x_va) or bs <= 0 or epochs <= 0:
        raise ValueError("train and dev must be nonempty, batch_size and epochs must be positive")
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=float(cfg.get("wd", 1e-2)))
    y_tr, y_va = y_tr.float(), y_va.float()
    if objective == "bce":
        pos = y_tr.mean().clamp(1e-3, 1 - 1e-3)
        pos_weight = ((1 - pos) / pos) if cfg.get("balance", True) else None
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        dev_labels = y_va.cpu().numpy()
        metric = "auroc" if dev_labels.min() != dev_labels.max() else "bce"
    else:
        loss_fn = torch.nn.MSELoss()
        metric = "mse"
    best, best_state = None, None
    g = torch.Generator().manual_seed(int(cfg.get("seed", 0)))
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr), generator=g)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            raw = model(x_va)
            if not torch.isfinite(raw).all() or not torch.isfinite(loss):
                raise ValueError(f"non-finite router output or loss at epoch {ep}")
            if metric == "auroc":
                value = roc_auc(dev_labels, raw.sigmoid().cpu().numpy())
            elif metric == "bce":
                value = F.binary_cross_entropy_with_logits(raw, y_va).item()
            else:
                value = F.mse_loss(raw, y_va).item()
        if not np.isfinite(value):
            raise ValueError(f"non-finite dev {metric} at epoch {ep}")
        if best is None or (value > best if metric == "auroc" else value < best):
            best, best_epoch = value, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % max(1, epochs // 10) == 0 or ep == epochs:
            logger.info(f"[router] epoch {ep} loss={loss.item():.4f} dev_{metric}={value:.4f}")
    model.load_state_dict(best_state)
    model.extra = {"objective": objective, "selection": {
        "split": "dev", "metric": metric, "mode": "max" if metric == "auroc" else "min",
        "epoch": best_epoch, "value": best,
    }}
    return best


def _ranks(values: np.ndarray) -> np.ndarray:
    """从 1 起算，并列值取平均秩。"""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[inverse]


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    if not len(y) or y.min() == y.max():
        return float("nan")
    ranks = _ranks(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


def spearman(scores: np.ndarray, gap: np.ndarray) -> float | None:
    """并列值取平均秩，常量序列的秩相关记为 JSON null。"""
    if not len(scores) or not np.ptp(scores) or not np.ptp(gap):
        return None
    return float(np.corrcoef(_ranks(scores), _ranks(gap))[0, 1])


def classification_metrics(target: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    auc = roc_auc(target, scores)
    report = classification_report(target, scores, threshold)
    return {"auroc": auc if np.isfinite(auc) else None,
            **{k: report[k] for k in ("accuracy", "precision", "recall", "f1", "specificity")}}


def dev_metrics(objective: str, target: np.ndarray, scores: np.ndarray) -> dict:
    if objective == "bce":
        return classification_metrics(target, scores, 0.5)
    diff = scores.astype(np.float64) - target
    return {"mse": float(np.mean(diff ** 2)), "mae": float(np.mean(np.abs(diff))),
            "spearman": spearman(scores, target)}


def classification_report(y: np.ndarray, p: np.ndarray, tau: float) -> dict:
    pred = (p >= tau).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {"tau": float(tau), "accuracy": float((pred == y).mean()), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(1e-8, prec + rec), "specificity": tn / max(1, tn + fp),
            "cloud_rate": float(pred.mean())}


def tradeoff_curve(p: np.ndarray, y: np.ndarray, q_edge: np.ndarray | None = None, q_cloud: np.ndarray | None = None,
                   n_points: int = 51) -> list[dict]:
    """成本-质量权衡曲线：每个阈值下的云端调用率、召回率与（若提供逐 prompt 质量）系统平均质量。"""
    out = []
    for tau in np.linspace(0, 1, n_points):
        r = classification_report(y, p, tau)
        if q_edge is not None and q_cloud is not None:
            r["system_quality"] = float(np.where(p >= tau, q_cloud, q_edge).mean())
        out.append(r)
    return out


def calibrate_threshold(p: np.ndarray, y: np.ndarray, cloud_budget: float | None = None, objective: str = "f1") -> float:
    """cloud_budget 给定时：取满足 云端调用率 ≤ budget 的最小阈值（尽量多地把复杂请求送上云）；
    否则在验证集上最大化 objective（f1 / accuracy / youden）。"""
    if cloud_budget is not None:
        if cloud_budget <= 0:
            return 1.0 + 1e-6
        # 在候选阈值（各样本得分）中取满足预算的最小值；考虑并列得分，保证调用率不超预算
        for tau in np.sort(np.unique(p)):
            if (p >= tau).mean() <= cloud_budget + 1e-12:
                return float(tau)
        return float(p.max() + 1e-6)
    best_tau, best = 0.5, -1
    for tau in np.unique(np.concatenate([p, [0.5]])):
        r = classification_report(y, p, tau)
        score = r["recall"] + r["specificity"] - 1 if objective == "youden" else r[objective]
        if score > best:
            best, best_tau = score, float(tau)
    return best_tau
