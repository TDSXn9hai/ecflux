"""CPU-only routing primitives and budget calibration on paired requests."""

import math
import random
from collections import Counter
from decimal import Decimal


def _finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def decide(score: float, tau: float, band: float = 0.0) -> str:
    """Choose the first action. A zero band disables the HPS check."""
    _finite(score, "score")
    _finite(tau, "tau")
    _finite(band, "band")
    if band < 0:
        raise ValueError("band must be nonnegative")
    if abs(score - tau) < band:
        return "cascade"
    return "cloud" if score >= tau else "edge"


def resolve(decision: str, hps_edge: float | None, hps_gate: float | None) -> str:
    """Resolve the final route. Only a cascade needs an edge HPS score."""
    if decision in ("edge", "cloud"):
        return decision
    if decision != "cascade":
        raise ValueError(f"unknown decision {decision!r}")
    _finite(hps_edge, "hps_edge")
    _finite(hps_gate, "hps_gate")
    return "cascade_cloud" if hps_edge < hps_gate else "cascade_edge"


def random_mask(n: int, k: int, seed: int) -> list[bool]:
    """Sample exactly k cloud requests without replacement using a local RNG."""
    if any(type(x) is not int for x in (n, k, seed)) or not 0 <= k <= n:
        raise ValueError("expected integer n, k, seed and 0 <= k <= n")
    mask = [False] * n
    for i in random.Random(seed).sample(range(n), k):
        mask[i] = True
    return mask


def budget_limit(n: int, budget: float) -> int:
    _finite(budget, "budget")
    if not 0 <= budget <= 1:
        raise ValueError("budget must be in [0, 1]")
    # Avoid losing a call to binary rounding, e.g. 0.29 * 100.
    return int(Decimal(str(budget)) * n)


def _above(value: float) -> float:
    threshold = math.nextafter(value, math.inf)
    _finite(threshold, "threshold above maximum")
    return threshold


def direct_threshold(scores: list[float], budget: float) -> float:
    """Use as much of the cap as possible without splitting tied requests."""
    if not scores:
        raise ValueError("empty calibration scores")
    for score in scores:
        _finite(score, "score")
    remaining = budget_limit(len(scores), budget)
    counts = Counter(scores)
    tau = None
    for score in sorted(counts, reverse=True):
        if counts[score] > remaining:
            break
        remaining -= counts[score]
        tau = score
    return tau if tau is not None else _above(max(scores))


# The cascade is calibrated only for the primary BCE model (probability scale).
CASCADE_BANDS = (0.025, 0.05, 0.1, 0.2)


def cascade_grid(scores: list[float], pairs: list[dict], budgets: list[float]) -> dict:
    """Joint search over observed scores, bands and empirical HPS quantiles.

    Maximize the category macro score subject to each hard call cap. The
    all-edge macro score is constant, so only weighted gains are needed.
    Break quality ties by filling the budget, then using fewer HPS checks.
    """
    if not pairs or len(scores) != len(pairs) or any(p["split"] != "calib" for p in pairs):
        raise ValueError("cascade search requires aligned calib requests")
    n = len(pairs)
    limits = {b: budget_limit(n, b) for b in budgets}
    counts = Counter(p["category"] for p in pairs)
    gains = [(p["score_cloud"] - p["score_edge"]) / counts[p["category"]] for p in pairs]
    hps = sorted(p["hps_edge"] for p in pairs)
    gates = sorted({hps[i * (n - 1) // 20] for i in range(21)} | {_above(hps[-1])})
    best = {}
    for tau in sorted(set(scores)) + [_above(max(scores))]:
        for band in CASCADE_BANDS:
            actions = [decide(score, tau, band) for score in scores]
            direct = [i for i, action in enumerate(actions) if action == "cloud"]
            if len(direct) > max(limits.values()):
                continue
            checks = [i for i, action in enumerate(actions) if action == "cascade"]
            for gate in gates:
                cloud = direct + [i for i in checks if resolve(actions[i], pairs[i]["hps_edge"], gate)
                                  == "cascade_cloud"]
                rank = (math.fsum(gains[i] for i in cloud), len(cloud), -len(checks))
                for budget, limit in limits.items():
                    if len(cloud) <= limit and (budget not in best or rank > best[budget][0]):
                        best[budget] = rank, (tau, band, gate)
    return {budget: params for budget, (_, params) in best.items()}
