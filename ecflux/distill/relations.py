"""Local image relations and per-token spatial attention for distillation."""

import math

import torch
import torch.nn.functional as F


def _edge_cosines(h: torch.Tensor, side: int) -> torch.Tensor:
    h = h.float()
    grid = F.normalize(h - h.mean(dim=1, keepdim=True), dim=-1, eps=1e-8).unflatten(1, (side, side))
    edges = []
    for distance in (1, 4):
        if distance >= side:
            continue
        for axis in (1, 2):
            # Both endpoints are views. Only the scalar similarities are concatenated.
            start = grid.narrow(axis, 0, side - distance)
            end = grid.narrow(axis, distance, side - distance)
            edges.append((start * end).sum(-1).flatten(1))
    return torch.cat(edges, dim=1)


def hidden_relation_loss(h_s: torch.Tensor, h_t: torch.Tensor) -> torch.Tensor:
    """Mean squared error over valid horizontal and vertical edges, allowing different widths."""
    if any(not torch.is_tensor(h) or h.ndim != 3 or min(h.shape) == 0 for h in (h_s, h_t)):
        raise ValueError("relations requires nonempty (B, N, D) hidden maps")
    if h_s.shape[:2] != h_t.shape[:2]:
        raise ValueError(f"relations requires matching batch and image tokens, got {h_s.shape} and {h_t.shape}")
    side = math.isqrt(h_s.shape[1])
    if side < 2 or side * side != h_s.shape[1]:
        raise ValueError(f"relations requires a square image grid of at least 2x2, got {h_s.shape[1]} tokens")
    target = _edge_cosines(h_t.detach().to(h_s.device), side)
    return F.mse_loss(_edge_cosines(h_s, side), target)


def _spatial_root(a: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    # Reduce heads before any large dtype conversion. A zero-mass column becomes uniform.
    scores = a.mean(dim=1, dtype=torch.float32).masked_fill(~valid[:, None, :], 0.0).clamp_min(1e-30)
    return (scores / scores.sum(dim=1, keepdim=True)).sqrt()


def spatial_attention_loss(a_s: torch.Tensor, a_t: torch.Tensor, txt_mask: torch.Tensor) -> torch.Tensor:
    """Squared Hellinger distance over queries, averaged over all prompt content tokens."""
    if any(not torch.is_tensor(a) or a.ndim != 4 or min(a.shape) == 0 for a in (a_s, a_t)):
        raise ValueError("spatial requires nonempty (B, H, Nq, T) attention maps")
    b, _, q, t = a_s.shape
    if a_t.shape[0] != b or a_t.shape[2:] != (q, t):
        raise ValueError(f"spatial requires matching batch, queries and text, got {a_s.shape} and {a_t.shape}")
    if not torch.is_tensor(txt_mask) or txt_mask.shape != (b, t):
        raise ValueError(f"spatial requires txt_mask of shape ({b}, {t})")

    mask = txt_mask.to(device=a_s.device, dtype=torch.bool)
    pos = torch.arange(t, device=a_s.device)
    # Right padding. Keep the conservative suffix exclusion even for truncated prompts.
    valid = mask & (pos >= 3) & (pos < mask.sum(dim=1, keepdim=True) - 9)
    teacher = _spatial_root(a_t.detach().to(a_s.device), valid)
    student = _spatial_root(a_s, valid)
    distances = 0.5 * (student - teacher).square().sum(dim=1)
    return distances.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)
