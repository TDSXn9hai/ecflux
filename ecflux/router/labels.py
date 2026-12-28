"""4.4.1 复杂度标签构造：以「云端教师 - 端侧学生」的综合质量差距作为信号。

逐图配对模式使用同种子的 T2I-CompBench 原始分差。以下是旧版多指标模式的输入（每条 prompt）：
    {"prompt": ..., "<metric>_edge": ..., "<metric>_cloud": ...}
gap = Σ_m w_m · norm(q_cloud^m - q_edge^m)；gap > δ 记为复杂(1)，否则简单(0)。
norm=zscore 时各指标差值按全体样本标准化，避免量纲差异（CLIP≈30、HPS≈0.3、GenEval∈{0,1}）。
"""

import math

import numpy as np

METRICS = ("clip", "hps", "geneval", "t2icompbench")
DEFAULT_WEIGHTS = dict.fromkeys(METRICS, 1.0)


def image_key(row: dict, model_id: str, location: str) -> tuple[str, int, str]:
    """Validate the join key against the side of the input directory."""
    pid, seed = row.get("prompt_id"), row.get("seed")
    if not isinstance(pid, str) or not pid.strip() or type(seed) is not int or seed < 0:
        raise ValueError(f"{location}: invalid pair key (prompt_id={pid!r}, seed={seed!r})")
    if row.get("model_id") != model_id:
        raise ValueError(f"{location}: model_id mismatch for {(pid, seed)!r}, expected {model_id!r}")
    if row.get("status", "ok") != "ok" or row.get("failed") or row.get("error"):
        raise ValueError(f"{location}: unsuccessful status for {(pid, seed, model_id)!r}")
    return pid, seed, model_id


def finite_score(value, context):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{context}: expected a finite numeric score, got {value!r}")
    return value


def make_paired_labels(prompts: list[dict], seeds: list[int], scores: dict) -> tuple[list[dict], list[dict]]:
    """Build replay requests and raw T2I-CompBench gains in manifest and seed order."""
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    labels, requests = [], []
    for prompt in prompts:
        identity = {field: prompt[field] for field in ("prompt_id", "prompt", "category", "split")}
        gains = []
        for seed in seeds:
            request = dict(identity, seed=seed, group_id=prompt["group_id"])
            for side in ("edge", "cloud"):
                key = (prompt["prompt_id"], seed, side)
                if key not in scores:
                    raise ValueError(f"missing paired scores for {key!r}")
                for metric in ("score", "hps", "clip"):
                    request[f"{metric}_{side}"] = finite_score(scores[key].get(metric), f"{key!r} {metric}")
            requests.append(request)
            gains.append(request["score_cloud"] - request["score_edge"])
        gap = finite_score(math.fsum(gains) / len(gains), f"{prompt['prompt_id']} gap")
        labels.append(dict(identity, gap=gap, label=int(gap > 0)))
    return labels, requests


def quality_gap(records: list[dict], weights: dict | None = None, norm: str = "zscore",
                *, allow_partial: bool = False) -> np.ndarray:
    """allow_partial 时按每项指标的所有有效配对拟合，缺少配对的记录无该项贡献。"""
    weights = weights or DEFAULT_WEIGHTS
    gap = np.zeros(len(records))
    for m in METRICS:
        w = weights.get(m, 0.0)
        if w == 0:
            continue
        edge, cloud = f"{m}_edge", f"{m}_cloud"
        indices = [i for i, r in enumerate(records) if edge in r and cloud in r]
        if not indices or (not allow_partial and len(indices) != len(records)):
            continue
        d = np.array([records[i][cloud] - records[i][edge] for i in indices], dtype=np.float64)
        if norm == "zscore":
            d = (d - d.mean()) / (d.std() + 1e-8)
        gap[indices] += w * d
    return gap


def make_labels(records: list[dict], weights=None, norm="zscore", threshold: float = 0.0,
                threshold_mode: str = "value", *, allow_partial: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """threshold_mode=value：gap > threshold；quantile：最差的 (1-threshold) 分位标为复杂。"""
    gap = quality_gap(records, weights, norm, allow_partial=allow_partial)
    thr = np.quantile(gap, threshold) if threshold_mode == "quantile" else threshold
    return (gap > thr).astype(np.int64), gap
