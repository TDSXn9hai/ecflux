"""Sparse, rank-local measurements of weighted distillation gradients."""

import json
import logging
import math
from itertools import combinations
from pathlib import Path

import torch
import torch.distributed as dist

logger = logging.getLogger("ecflux")

# At most 4 MiB per loss in float32. Never concatenate model gradients.
MAX_ELEMENTS = 1 << 20


class _DiscardWrites:
    """Checkpoint recomputation runs the recorder again, including its large map writes."""

    def __setitem__(self, key, value):
        pass


def _dot(left, right):
    # A parameter unused by one branch contributes zero in that coordinate.
    return float(sum(a.dot(b) for a, b in zip(left, right) if a is not None and b is not None))


def _measure(terms, weights, params):
    gradients, norms, status = {}, {}, {}
    for name, term in terms.items():
        norms[name] = None
        if weights[name] <= 0:
            status[name] = "inactive"
        elif not torch.is_tensor(term):
            status[name] = "missing"
        elif not term.requires_grad:
            status[name] = "detached"
        else:
            # Keep the forward graph for the trainer's backward. Never populate .grad.
            grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
            if all(g is None for g in grads):
                status[name] = "unused"
                continue
            flat = [g.detach().float().reshape(-1) if g is not None else None for g in grads]
            norm = math.sqrt(_dot(flat, flat))
            if not math.isfinite(norm):
                status[name] = "nonfinite"
                continue
            norms[name] = norm
            status[name] = "ok" if norm else "zero"
            if norm:
                gradients[name] = flat

    cosines = {}
    for a, b in combinations(terms, 2):
        cosine = None
        if a in gradients and b in gradients:
            value = _dot(gradients[a], gradients[b]) / (norms[a] * norms[b])
            if math.isfinite(value):
                cosine = max(-1.0, min(1.0, value))
        cosines[f"{a}_{b}"] = cosine
    return {"norm": norms, "cos": cosines, "status": status}


class GradientDiagnostics:
    """Sample the first microbatch before loss scaling, accumulation and all-reduce."""

    def __init__(self, steps, params=None, path=None):
        if not isinstance(steps, list) or any(type(s) is not int or s < 0 for s in steps):
            raise ValueError("grad_diagnostics.steps must be a list of nonnegative integers")
        self.pending = set(steps)
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            self.pending.clear()
        self.names = ["x_embedder.weight"] if params is None else params
        if not isinstance(self.names, list) or not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("grad_diagnostics.params must be a nonempty list of distinct parameter names")
        self.path = Path(path) if path else None

    def record(self, step, recorder, weights, terms):
        if step not in self.pending:
            return
        self.pending.remove(step)
        params = [recorder.model.get_parameter(name) for name in self.names]
        if not all(p.requires_grad for p in params) or sum(p.numel() for p in params) > MAX_ELEMENTS:
            raise ValueError(f"choose trainable grad_diagnostics.params totaling at most {MAX_ELEMENTS} elements")

        hidden, attn = recorder.hidden, recorder.attn
        try:
            recorder.hidden = recorder.attn = _DiscardWrites()
            with torch.autocast(params[0].device.type, enabled=False):
                metrics = _measure(terms, weights, params)
        finally:
            recorder.hidden, recorder.attn = hidden, attn

        row = {"step": step, "rank": 0, "microbatch": 0, "params": self.names,
               "weights": {k: weights[k] for k in terms}, **metrics}
        line = json.dumps(row, allow_nan=False)
        logger.info("grad_diagnostics %s", line)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
