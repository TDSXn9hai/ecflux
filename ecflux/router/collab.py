"""Single-request execution and timing for local edge/cloud routing."""

import math
import random
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

import numpy as np
import torch

from . import policies
from .features import struct_feature_tensor


@dataclass
class RouteResult:
    prompt: str
    image: object = None
    route: str | None = None
    prob: float | None = None
    latency_s: float = 0.0
    cloud_called: bool = False
    hps_edge: float | None = None
    extra: dict = field(default_factory=dict)
    decision: str | None = None
    score: float | None = None
    edge_called: bool = False
    hps_called: bool = False
    edge_encode_s: float | None = None
    router_s: float | None = None
    edge_generate_s: float | None = None
    hps_s: float | None = None
    cloud_generate_s: float | None = None
    cloud_gpu_s: float | None = None
    status: str = "ok"
    failed_stage: str | None = None
    error: str | None = None

    def fail(self, stage, exc):
        self.status, self.failed_stage = "failed", stage
        self.error = f"{type(exc).__name__}: {exc}"
        self.image = None

    def record(self):
        data = {k: v for k, v in vars(self).items() if k != "image"}
        data["router_score"] = data.pop("score")
        return data


@contextmanager
def _timed(result, stage, device=None):
    """Synchronize the device actually running this stage, including on failure."""
    cuda = device is not None and device.type == "cuda"
    result.failed_stage = stage
    with torch.cuda.device(device) if cuda else nullcontext():
        events = cuda and stage == "cloud_generate"
        if cuda:
            torch.cuda.synchronize(device)
        if events:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            try:
                if events:
                    end.record()
                if cuda:
                    torch.cuda.synchronize(device)
            finally:
                setattr(result, stage + "_s", time.perf_counter() - t0)
            if events:
                result.cloud_gpu_s = start.elapsed_time(end) / 1000
    result.failed_stage = None


class EdgeCloudSystem:
    """Generators take (prompt, seed, optional edge embedding) and return one image."""

    def __init__(self, edge_fn, cloud_fn, router=None, text_encoder=None, tau: float = 0.5, band: float = 0.0,
                 cascade: bool = False, hps_scorer=None, hps_gate: float = 0.25, mode: str = "router",
                 random_ratio: float = 0.3, seed: int = 0, *, edge_device="cpu", cloud_device="cpu",
                 cascade_tau=None, rule=False):
        self.edge_fn, self.cloud_fn = edge_fn, cloud_fn
        self.router, self.text_encoder = router, text_encoder
        self.edge_device, self.cloud_device = torch.device(edge_device), torch.device(cloud_device)
        self.tau, self.band = tau, band
        self.cascade_tau = tau if cascade_tau is None else cascade_tau
        self.hps_scorer, self.hps_gate = hps_scorer, hps_gate
        self.mode = ("cascade" if cascade else "direct") if mode == "router" else mode
        self.random_ratio, self.rng = random_ratio, random.Random(seed)
        self.objective = "rule" if rule else getattr(router, "extra", {}).get("objective", "bce")
        if self.objective not in ("bce", "regression") and not rule:
            raise ValueError(f"unknown router objective {self.objective!r}")
        if self.mode == "cascade" and hps_scorer is None:
            raise ValueError("cascade requires an hps_scorer")

    @torch.no_grad()
    def complexity(self, prompt: str, result=None):
        """Return the routing score and an edge embedding only if routing needed one."""
        result = result or RouteResult(prompt)
        emb = pooled = None
        if self.objective == "rule":
            from .features import rule_score

            with _timed(result, "router"):
                return float(rule_score(prompt)), None

        features = self.router.features
        if "emb" in features:
            from ..flux_utils import masked_mean_pool

            with _timed(result, "edge_encode", self.edge_device):
                emb, mask = self.text_encoder.encode([prompt], return_mask=True)
        with _timed(result, "router"):
            if emb is not None:
                pooled = masked_mean_pool(emb, mask).cpu()
            struct = struct_feature_tensor([prompt]) if "struct" in features else None
            x = self.router.build_input(pooled, struct)
            return float(self.router.score(x)[0]), emb

    def _edge(self, r, seed, emb):
        if emb is None and self.text_encoder is not None:
            with _timed(r, "edge_encode", self.edge_device):
                emb = self.text_encoder.encode([r.prompt])
        with _timed(r, "edge_generate", self.edge_device):
            r.edge_called = True
            r.image = self.edge_fn(r.prompt, seed, emb)
            if r.image is None:
                raise ValueError("missing edge image")

    def _hps(self, r):
        with _timed(r, "hps", self.edge_device):
            r.hps_called = True
            score = float(self.hps_scorer([r.image], [r.prompt])[0])
            if not math.isfinite(score):
                raise ValueError("non-finite HPS score")
            r.hps_edge = score

    def _cloud(self, r, seed):
        with _timed(r, "cloud_generate", self.cloud_device):
            r.cloud_called = True
            r.image = self.cloud_fn(r.prompt, seed, None)
            if r.image is None:
                raise ValueError("missing cloud image")

    @torch.no_grad()
    def warmup(self, prompt, seed):
        """Exercise every backend once regardless of the selected thresholds. Fail fast."""
        r = RouteResult(prompt)
        score, emb = self.complexity(prompt, r)
        policies.decide(score, self.cascade_tau, self.band)
        self._edge(r, seed, emb)
        self._hps(r)
        policies.resolve("cascade", r.hps_edge, self.hps_gate)
        self._cloud(r, seed)

    @torch.no_grad()
    def __call__(self, prompt: str, seed: int = 0, *, strategy=None, random_cloud=None) -> RouteResult:
        strategy = strategy or self.mode
        if strategy not in ("edge", "cloud", "random", "direct", "cascade"):
            raise ValueError(strategy)
        r = RouteResult(prompt)
        t0 = time.perf_counter()
        emb = None
        try:
            if strategy in ("direct", "cascade"):
                score, emb = self.complexity(prompt, r)
                cascade = strategy == "cascade"
                r.decision = policies.decide(score, self.cascade_tau if cascade else self.tau,
                                             self.band if cascade else 0.0)
                r.score = score
                if self.objective == "bce":
                    r.prob = score
            elif strategy == "random":
                # Standalone legacy requests have no cohort. Both batch CLIs supply an exact mask.
                if random_cloud is None:
                    random_cloud = self.rng.random() < self.random_ratio
                r.decision = "cloud" if random_cloud else "edge"
            else:
                r.decision = strategy

            if r.decision == "cascade":
                self._edge(r, seed, emb)
                self._hps(r)
            r.route = policies.resolve(r.decision, r.hps_edge, self.hps_gate)
            if r.route == "edge":
                self._edge(r, seed, emb)
            elif r.route in ("cloud", "cascade_cloud"):
                self._cloud(r, seed)
        except Exception as exc:
            r.fail(r.failed_stage or "router", exc)
        r.latency_s = time.perf_counter() - t0
        return r


def _stats(values):
    if not values:
        return {"n": 0, "mean_s": None, "p50_s": None, "p95_s": None}
    p50, p95 = np.percentile(values, [50, 95])
    return {"n": len(values), "mean_s": sum(values) / len(values), "p50_s": float(p50), "p95_s": float(p95)}


def summarize(results: list[RouteResult]) -> dict:
    """Bill all attempts. Latency distributions condition on success and stage execution."""
    n = len(results)
    ok = [r for r in results if r.status == "ok"]
    cloud_calls = sum(r.cloud_called for r in results)
    latency = _stats([r.latency_s for r in ok])
    routes = Counter(r.route for r in ok)
    stages = ("edge_encode_s", "router_s", "edge_generate_s", "hps_s", "cloud_generate_s", "cloud_gpu_s")
    gpu = [r.cloud_gpu_s for r in results if r.cloud_gpu_s is not None]
    return {
        "n": n, "successes": len(ok), "failures": n - len(ok), "failure_rate": (n - len(ok)) / max(n, 1),
        "failed_stages": dict(Counter(r.failed_stage for r in results if r.status != "ok")),
        "edge_calls": sum(r.edge_called for r in results), "hps_calls": sum(r.hps_called for r in results),
        "cloud_calls": cloud_calls, "cloud_call_rate": cloud_calls / max(n, 1),
        "direct_cloud_calls": sum(r.cloud_called and r.decision == "cloud" for r in results),
        "cascade_cloud_calls": sum(r.cloud_called and r.decision == "cascade" for r in results),
        "cloud_gpu_s": sum(gpu) if len(gpu) == cloud_calls else None,
        "avg_latency_s": latency["mean_s"], "p50_latency_s": latency["p50_s"], "p95_latency_s": latency["p95_s"],
        "routes": dict(routes),
        "by_route": {route: _stats([r.latency_s for r in ok if r.route == route]) for route in routes},
        "by_stage": {key: _stats([getattr(r, key) for r in ok if getattr(r, key) is not None]) for key in stages},
    }
