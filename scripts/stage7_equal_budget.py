"""Post-hoc CPU replay at fixed K. Run from the repository root with
CUDA_VISIBLE_DEVICES='' .venv-eval/bin/python -B scripts/stage7_equal_budget.py
"""

import csv
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.policies import decide  # noqa: E402
from scripts.replay_router import iter_routes  # noqa: E402
from scripts.summarize_router import STRATIFICATION, paired_bootstrap  # noqa: E402

SOURCE = ROOT / "outputs/router_20261225"
OUT = ROOT / "outputs/stage7_20261228/route_equal"
K, N = 2880, 9600
DRAWS, SEED = 10000, 20261225
SEEDS = (701, 702, 703, 704)
TRAIN_SEEDS = (42, 43, 44)
OBJECTIVES = ("bce", "regression")
CATEGORIES = ("3d_spatial", "color", "complex", "non_spatial", "numeracy", "shape", "spatial", "texture")
DIRECT = {f"direct-{obj}-emb+struct-{seed}-0.3": f"{obj}_{seed}"
          for obj in OBJECTIVES for seed in TRAIN_SEEDS}
CASCADE = "cascade-bce-emb+struct-42-0.3"


class Request(NamedTuple):
    prompt_id: str
    seed: int
    category: str
    group_id: str


@dataclass(frozen=True)
class Allocation:
    cloud: np.ndarray
    checked: np.ndarray

    @property
    def edge(self):
        return ~self.cloud | self.checked


def validate_requests(keys):
    """Require complete, sorted prompt blocks before ranking or joining scores."""
    identities = [(r.prompt_id, r.seed) for r in keys]
    if not keys or identities != sorted(set(identities)):
        raise ValueError("duplicate, unordered or empty requests")
    for pid, block in groupby(keys, key=lambda r: r.prompt_id):
        rows = list(block)
        if (tuple(r.seed for r in rows) != SEEDS or len({r[2:] for r in rows}) != 1
                or not pid or not rows[0].group_id):
            raise ValueError(f"incomplete seeds or inconsistent identity for {pid}")


def select_text(keys, scores, k):
    """Take whole prompts. Ties always use ascending prompt_id."""
    width = len(SEEDS)
    if not 0 <= k <= len(keys) or k % width or len(scores) != len(keys):
        raise ValueError("budget must select complete prompts")
    blocks = np.asarray(scores, dtype=float).reshape(-1, width)
    if not np.isfinite(blocks).all() or not np.all(blocks == blocks[:, :1]):
        raise ValueError("expected one finite router score per prompt")
    order = sorted(range(len(blocks)), key=lambda i: (-blocks[i, 0], keys[i * width].prompt_id))
    mask = np.zeros(len(blocks), dtype=bool)
    mask[order[:k // width]] = True
    return Allocation(mask.repeat(width), np.zeros(len(keys), dtype=bool))


def select_hps(keys, hps, k, regions=None):
    """Without a frozen first action, every request needs an edge image and HPS."""
    if regions is None:
        regions = ["cascade"] * len(keys)
    if len(regions) != len(keys) or set(regions) - {"edge", "cloud", "cascade"}:
        raise ValueError("invalid first actions")
    regions = np.asarray(regions)
    cloud, checked = regions == "cloud", regions == "cascade"
    remaining = k - int(cloud.sum())
    if not 0 <= remaining <= checked.sum():
        raise ValueError("frozen direct and ambiguous regions cannot meet K")
    hps = np.asarray(hps, dtype=float)
    if hps.shape != checked.shape or not np.isfinite(hps[checked]).all():
        raise ValueError("missing or non-finite edge HPS")
    order = sorted(np.flatnonzero(checked), key=lambda i: (hps[i], keys[i].prompt_id, keys[i].seed))
    cloud[order[:remaining]] = True
    return Allocation(cloud, checked)


def verify_inputs(root):
    files = json.loads((root / "run_manifest.json").read_text())["files"]
    paths = ["replay/routes.jsonl.gz", "replay/frozen.json", "replay/thresholds.json",
             "test/aux/edge/per_image.jsonl"]
    paths += [f"test/bench/{side}/{cat}/per_image.jsonl" for side in ("edge", "cloud") for cat in CATEGORIES]
    hashes = {}
    for name in paths:
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if digest != files[name]["sha256"]:
            raise ValueError(f"manifest mismatch for {name}")
        hashes[name] = digest
    frozen = json.loads((root / "replay/frozen.json").read_text())
    if frozen["replay/thresholds.json"] != hashes["replay/thresholds.json"]:
        raise ValueError("thresholds differ from frozen calibration")
    return hashes


def load_replay(root):
    """Project the frozen replay onto request IDs, router predictions and first actions only."""
    replay = root / "replay"
    policies = json.loads((replay / "thresholds.json").read_text())["policies"]
    policy = next(p for p in policies if p["policy_id"] == CASCADE)
    scores, keys, regions = {}, None, None
    for name, block in groupby(iter_routes(replay, include_random=False), key=lambda r: r["policy_id"]):
        if name not in DIRECT and name != CASCADE:
            continue
        rows = list(block)
        ids = [Request(r["prompt_id"], r["seed"], r["category"], r["group_id"]) for r in rows]
        if keys is None:
            validate_requests(ids)
            keys = ids
        if (name in scores or ids != keys or
                any(r["split"] != "test" or r["status"] != "ok" for r in rows)):
            raise ValueError(f"{name}: duplicate policy, misaligned or failed test requests")
        scores[name] = np.array([r["router_score"] for r in rows], dtype=float)
        if name == CASCADE:
            regions = [r["decision"] for r in rows]
            if regions != [decide(s, policy["tau"], policy["band"]) for s in scores[name]]:
                raise ValueError("first actions inconsistent with frozen cascade")
    if scores.keys() != set(DIRECT) | {CASCADE}:
        raise ValueError("incomplete replay")
    if not np.array_equal(scores[CASCADE], scores["direct-bce-emb+struct-42-0.3"]):
        raise ValueError("cascade and direct BCE 42 predictions differ")
    if Counter(r.category for r in keys) != {c: N // len(CATEGORIES) for c in CATEGORIES}:
        raise ValueError("unexpected test coverage")
    return keys, {label: scores[name] for name, label in DIRECT.items()}, regions


def image_values(root, keys, side, metric):
    """Join by (prompt_id, generation seed) regardless of shard order."""
    if metric == "hps":
        paths = [root / "test/aux" / side / "per_image.jsonl"]
    else:
        paths = [root / "test/bench" / side / c / "per_image.jsonl" for c in CATEGORIES]
    indices = {(r.prompt_id, r.seed): i for i, r in enumerate(keys)}
    values = np.empty(len(keys))
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                key = row["prompt_id"], row["seed"]
                i = indices.pop(key, None)
                if (i is None or row["split"] != "test" or row["model_id"] != side
                        or row.get("status", "ok") != "ok" or row["category"] != keys[i].category
                        or (metric == "score" and row["group_id"] != keys[i].group_id)):
                    raise ValueError(f"{path}: duplicate, failed or misaligned image {key}")
                values[i] = row[metric]
    if indices or not np.isfinite(values).all():
        raise ValueError(f"incomplete or non-finite {side} {metric}")
    return values


def quota_probabilities(cloud, categories):
    """Exact inclusion probabilities under uniform sampling at each observed K_c."""
    probabilities = np.empty(len(cloud))
    for idx in categories.values():
        probabilities[idx] = cloud[idx].mean()
    return probabilities


def count(value):
    # Expected counts can be fractional, even though all actual allocations are integral.
    value = float(value)
    return round(value) if abs(value - round(value)) < 1e-9 else value


def evaluate(keys, allocations, edge, cloud, k, draws=DRAWS):
    labels = np.array([r.category for r in keys])
    categories = {c: np.flatnonzero(labels == c) for c in sorted(set(labels))}
    groups = [r.group_id for r in keys]
    n = len(keys)
    if any(a.cloud.sum() != k for a in allocations.values()):
        raise ValueError("unequal cloud budgets")

    # Average *outcomes* across training seeds, never rank averaged predictions.
    probs = {name: a.cloud for name, a in allocations.items()}
    for obj in OBJECTIVES:
        probs[f"{obj}_mean"] = np.mean([probs[f"{obj}_{s}"] for s in TRAIN_SEEDS], axis=0)
    methods = list(probs)
    probs["global_random"] = np.full(n, k / n)
    contrasts = []
    for name in methods:
        ref = f"quota_{name}"
        probs[ref] = quota_probabilities(probs[name], categories)
        contrasts.extend([(name, "global_random"), (name, ref), (ref, "global_random")])
    contrasts.extend((b, a) for a, b in combinations(methods, 2))

    # Fixed probabilities and fixed decisions move with the requests in every draw.
    values = {name: (1 - p) * edge + p * cloud for name, p in probs.items()}
    diffs = np.column_stack([values[a] - values[b] for a, b in contrasts])
    bounds, info = paired_bootstrap(diffs, categories, groups, draws, SEED)

    tables, comparisons = [], []
    for category, limits in bounds.items():
        idx = slice(None) if category is None else categories[category]
        label = "macro" if category is None else category
        scores = {}
        for name, p in probs.items():
            if category is None:
                scores[name] = float(np.mean([values[name][j].mean() for j in categories.values()]))
            else:
                scores[name] = float(values[name][idx].mean())
            a = allocations.get(name)
            # Text seed averages and analytic random allocations all route directly.
            hps = int(a.checked[idx].sum()) if a else 0
            both = int((a.checked[idx] & a.cloud[idx]).sum()) if a else 0
            e, c, q = edge[idx], cloud[idx], p[idx]
            calls = count(q.sum())
            tables.append(dict(method=name, category=label, n=len(q), t2i=scores[name],
                               cloud_calls=calls, cloud_rate=calls / len(q),
                               direct_cloud_calls=calls - both, after_edge_cloud_calls=both,
                               edge_calls=len(q) - calls + both, extra_edge_calls=both, hps_calls=hps,
                               improved=count(q[c > e].sum()), worsened=count(q[c < e].sum()),
                               tied=count(q[c == e].sum()), missed_improvements=count((1 - q)[c > e].sum()),
                               edge_zero=int((e == 0).sum()),
                               zero_to_positive=count(q[(e == 0) & (c > 0)].sum()),
                               positive_to_zero=count(q[(e > 0) & (c == 0)].sum()),
                               final_zero=count((1 - q)[e == 0].sum() + q[c == 0].sum())))
        for i, (a, b) in enumerate(contrasts):
            comparisons.append(dict(method=a, reference=b, category=label,
                                    t2i=scores[a], reference_t2i=scores[b], delta=scores[a] - scores[b],
                                    ci_low=float(limits[0, i]), ci_high=float(limits[1, i])))
    metadata = dict(n=n, k=k, prompts=len(set(r.prompt_id for r in keys)), generation_seeds=SEEDS,
                    training_seeds=TRAIN_SEEDS, features="emb+struct", cascade_policy=CASCADE,
                    metric="macro_t2i", draws=draws, seed=SEED, ci="paired percentile 95%",
                    fixed_assignments=True, fixed_inclusion_probabilities=True,
                    stratification=STRATIFICATION, **info)
    return dict(metadata=metadata, methods=[r for r in tables if r["category"] == "macro"],
                by_category=[r for r in tables if r["category"] != "macro"], comparisons=comparisons)


def publish(report, keys, regions, allocations):
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as temp:
        directory = Path(temp)
        for name in ("methods", "by_category", "comparisons"):
            rows = report[name]
            with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        with (directory / "routes.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow([*Request._fields, "cascade_region", *allocations])
            for i, key in enumerate(keys):
                writer.writerow([*key, regions[i], *(int(a.cloud[i]) for a in allocations.values())])
        summary = dict(metadata=report["metadata"], methods=report["methods"],
                       comparisons=[r for r in report["comparisons"] if r["category"] == "macro"])
        (directory / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for file in directory.iterdir():
            file.replace(OUT / file.name)


def main():
    hashes = verify_inputs(SOURCE)
    keys, scores, regions = load_replay(SOURCE)
    hps = image_values(SOURCE, keys, "edge", "hps")
    allocations = {name: select_text(keys, values, K) for name, values in scores.items()}
    allocations["hps_only"] = select_hps(keys, hps, K)
    allocations["cascade"] = select_hps(keys, hps, K, regions)

    # Only now read the two sets of evaluation scores. Do not re-rank during resampling.
    edge = image_values(SOURCE, keys, "edge", "score")
    cloud = image_values(SOURCE, keys, "cloud", "score")
    report = evaluate(keys, allocations, edge, cloud, K)
    report["metadata"].update(source=str(SOURCE.relative_to(ROOT)), sha256=hashes,
                              regions=dict(Counter(regions)), numpy=np.__version__)
    publish(report, keys, regions, allocations)
    print(f"K={K}/{N}, {report['metadata']['groups']} groups, {DRAWS} draws. Wrote {OUT}")


if __name__ == "__main__":
    main()
