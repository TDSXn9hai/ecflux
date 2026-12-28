"""Audit macro T2I against uniform global sampling without replacement.

.venv-eval/bin/python scripts/check_router_random.py --out outputs/router_20261225

Only the completed replay is required. Report the existing masks' statistics
alongside the analytic moments without replacing any primary analysis files.
"""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import summarize_router as summary  # noqa: E402

DRAWS = 10000
SEED = 20261225
REPEATS = 20


def exact_moments(edge_macro, weighted_gains, k):
    """Moments of edge_macro plus a simple random sample sum of k weighted gains."""
    gains = np.asarray(weighted_gains, dtype=float)
    if (gains.ndim != 1 or not gains.size or not np.isfinite(gains).all() or not math.isfinite(edge_macro)
            or type(k) is not int or not 0 <= k <= gains.size):
        raise ValueError("expected finite scores, nonempty gains and integer 0 <= K <= N")
    n = gains.size
    mean = edge_macro + k * gains.mean()
    # Finite-population correction for the sum, with sample variance denominator N-1.
    variance = k * (n - k) / n * gains.var(ddof=1) if 0 < k < n and np.ptp(gains) else 0.0
    sd = math.sqrt(variance)
    return float(mean), sd, sd / math.sqrt(REPEATS)


def _diagnostics(path, policies, edge, cloud, weights):
    base = float(weights @ edge)
    gains = weights * (cloud - edge)
    records = {}
    for k, runs, masks in summary._masks(path, policies):
        if len(runs) != REPEATS:
            raise ValueError(f"K={k} requires {REPEATS} random masks, found {len(runs)}")
        mean, sd, se = exact_moments(base, gains, k)
        # Score the stored selections directly, independently of the moment formula.
        observed = np.where(masks, cloud, edge) @ weights
        empirical = float(observed.mean())
        spread = float(observed.std(ddof=1)) if np.ptp(observed) else 0.0
        error = empirical - mean
        records[k] = dict(matched_k=k, n=len(edge), cloud_rate=k / len(edge), repeats=len(runs),
                          exact_mean=mean, exact_std=sd, theoretical_se_20=se,
                          random_mean=empirical, random_std=spread, mean_error=error,
                          mean_error_in_se=error / se if se else None)
    return records


def compute(replay):
    path = Path(replay)
    policies = summary._policies(path)
    methods, primary = [], {}
    for p, keys, scores, _ in summary._logs(path, policies):
        values = scores[:, 0]
        if p["strategy"] == "edge":
            indices = defaultdict(list)
            for i, (_, _, label, _) in enumerate(keys):
                indices[label].append(i)
            categories = {label: np.array(idx) for label, idx in sorted(indices.items())}
            weights = np.empty(len(keys))
            for idx in categories.values():
                weights[idx] = 1 / (len(categories) * len(idx))
            edge = values
        elif p["strategy"] == "cloud":
            cloud = values
        else:
            point = summary._primary(p) and p["budget"] == 0.3
            row = {key: p[key] for key in ("policy_id", "strategy", *summary.MODEL_FIELDS, "budget")}
            row.update(matched_k=p["cloud_calls"], method_t2i=float(weights @ values), primary=point)
            methods.append(row)
            if point:
                primary[p["strategy"]] = row, values
    if set(primary) != {"direct", "cascade"}:
        raise ValueError("missing primary direct or cascade policy at budget 0.3")

    by_k = _diagnostics(path, policies, edge, cloud, weights)
    for row in methods:
        row.update(by_k[row["matched_k"]])
        row.update(delta_random=row["method_t2i"] - row["random_mean"],
                   delta_exact=row["method_t2i"] - row["exact_mean"],
                   fixed_observed_k=True, ci_low=None, ci_high=None)

    # Keep the original inclusion probability K/N for every resampled group.
    # Neither the strategy's calls nor the random allocation are re-fitted.
    differences = []
    for row, values in primary.values():
        rate = row["cloud_rate"]
        differences.append((1 - rate) * (values - edge) + rate * (values - cloud))
    bounds, groups = summary.paired_bootstrap(np.column_stack(differences), categories,
                                              [key[3] for key in keys], DRAWS, SEED)
    for i, (row, _) in enumerate(primary.values()):
        row.update(ci_low=float(bounds[None][0, i]), ci_high=float(bounds[None][1, i]))
    metadata = dict(metric="macro_t2i", sampling="uniform global K of N without replacement",
                    weighted_gain="(cloud - edge) / (category_count * requests_in_category)",
                    mean_error="random_mean - exact_mean", delta="method minus reference",
                    theoretical_se_20="exact_std / sqrt(20), assuming independent allocations",
                    sensitivity="Paired 95% percentile CI for delta_exact at fixed observed K and N",
                    stratification=summary.STRATIFICATION, draws=DRAWS, seed=SEED, **groups)
    return dict(metadata=metadata, by_k=[by_k[k] for k in sorted(by_k)], methods=methods,
                primary=[row for row, _ in primary.values()])


def check(out):
    out = Path(out)
    report = compute(out / "replay")
    dest = out / "results"
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        table = Path(tmp) / "random_check.csv"
        record = Path(tmp) / "random_check.json"
        with table.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report["methods"][0]))
            writer.writeheader()
            writer.writerows(report["methods"])
        record.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        for file in (table, record):
            file.replace(dest / file.name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Experiment root containing replay/")
    args = parser.parse_args(argv)
    try:
        report = check(args.out)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Checked {len(report['by_k'])} observed K values in {args.out / 'results'}")


if __name__ == "__main__":
    main()
