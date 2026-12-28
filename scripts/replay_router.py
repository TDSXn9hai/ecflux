"""Calibrate once, then replay the frozen policies on paired test requests.

python scripts/replay_router.py calibrate --predictions pred.jsonl --pairs pairs.jsonl --out run
python scripts/replay_router.py replay --predictions pred.jsonl --pairs pairs.jsonl --out run

Inputs can contain multiple splits or just the requested split. Read policies.jsonl
for per-policy counts. iter_routes(run) streams request logs including the random
baselines. Random masks index the zero-based edge rows of routes.jsonl.gz in
sorted (prompt_id, seed) order, shared by all policies with the same test count.
"""

import argparse
import gzip
import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.policies import (  # noqa: E402
    CASCADE_BANDS, budget_limit, cascade_grid, decide, direct_threshold, random_mask, resolve,
)

PRIMARY = ("bce", "emb+struct", 42)
DEFAULT_BUDGETS = (0.1, 0.2, 0.3, 0.5)
METRICS = ("score", "hps", "clip")
PAIR_FIELDS = ("prompt_id", "prompt", "category", "group_id", "split", "seed")
MODEL_FIELDS = ("objective", "features", "train_seed")


def _jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            location = f"{path}:{line_no}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{location}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            yield location, row


def _rows(path, split):
    for location, row in _jsonl(path):
        if row.get("split") not in ("train", "dev", "calib", "test"):
            raise ValueError(f"{location}: invalid split")
        if row["split"] != split:
            continue
        pid = row.get("prompt_id")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError(f"{location}: invalid prompt_id")
        if row.get("status", "ok") != "ok" or row.get("error") or row.get("failed"):
            raise ValueError(f"{location}: failed request for {pid!r}")
        yield location, pid, row


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _model(row, location):
    objective, features, seed = (row.get(k) for k in MODEL_FIELDS)
    if (objective not in ("bce", "regression", "rule") or features not in ("emb+struct", "emb", "struct")
            or type(seed) is not int or seed not in ((0,) if objective == "rule" else (42, 43, 44))):
        raise ValueError(f"{location}: invalid objective, features or train_seed")
    return objective, features, seed


def _load_split(predictions, pairs, split):
    requests, identities, seeds = {}, {}, {}
    for loc, pid, row in _rows(pairs, split):
        seed = row.get("seed")
        if type(seed) is not int or seed < 0:
            raise ValueError(f"{loc}: invalid seed")
        if (pid, seed) in requests:
            raise ValueError(f"{loc}: duplicate pair {(pid, seed)!r}")
        for field in ("prompt", "category", "group_id"):
            value = row.get(field)
            if field == "group_id" and type(value) is int:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{loc}: invalid {field}")
        identity = row["prompt"], row["category"], row["group_id"]
        if identities.setdefault(pid, identity) != identity:
            raise ValueError(f"{loc}: inconsistent identity for {pid!r}")
        for side in ("edge", "cloud"):
            for metric in METRICS:
                field = f"{metric}_{side}"
                row[field] = _number(row.get(field), f"{loc}: {field}")
        requests[pid, seed] = row
        seeds.setdefault(pid, set()).add(seed)
    if not requests:
        raise ValueError(f"no {split} pairs")
    if len({frozenset(s) for s in seeds.values()}) != 1:
        raise ValueError(f"inconsistent generation seeds across {split} prompts")

    models = {}
    for loc, pid, row in _rows(predictions, split):
        key = _model(row, loc)
        scores = models.setdefault(key, {})
        if pid in scores:
            raise ValueError(f"{loc}: duplicate prediction for {key!r}, {pid!r}")
        score = _number(row.get("score"), f"{loc}: score")
        if key[0] == "bce" and not 0 <= score <= 1:
            raise ValueError(f"{loc}: expected BCE probability in [0, 1]")
        scores[pid] = score
    if PRIMARY not in models:
        raise ValueError(f"missing primary predictions for {split}: {PRIMARY}")
    ordered = [requests[k] for k in sorted(requests)]
    aligned = {}
    for model, scores in sorted(models.items()):
        if scores.keys() != identities.keys():
            missing = identities.keys() - scores.keys()
            extra = scores.keys() - identities.keys()
            raise ValueError(f"{split} prediction coverage mismatch for {model}: "
                             f"missing={sorted(missing)[:3]}, extra={sorted(extra)[:3]}")
        aligned[model] = [scores[row["prompt_id"]] for row in ordered]
    return ordered, aligned


def _calls(routes):
    n = sum(routes.values())
    cloud = routes["cloud"] + routes["cascade_cloud"]
    return dict(n=n, cloud_calls=cloud, cloud_rate=cloud / n, edge_calls=n - routes["cloud"],
                cascade_calls=routes["cascade_cloud"] + routes["cascade_edge"],
                direct_cloud_calls=routes["cloud"], cascade_cloud_calls=routes["cascade_cloud"])


def _policy_id(strategy, model, budget):
    return f"{strategy}-{model[0]}-{model[1]}-{model[2]}-{budget}"


def _route(policy, score, pair):
    action = decide(score, policy["tau"], policy["band"])
    return action, resolve(action, pair["hps_edge"], policy["hps_gate"])


def _calibrate_policy(strategy, model, budget, params, pairs, scores):
    tau, band, gate = params
    policy = dict(policy_id=_policy_id(strategy, model, budget), strategy=strategy,
                  **dict(zip(MODEL_FIELDS, model)), budget=budget, tau=tau, band=band, hps_gate=gate)
    routes, categories = Counter(), defaultdict(list)
    for pair, score in zip(pairs, scores):
        _, route = _route(policy, score, pair)
        routes[route] += 1
        side = "cloud" if route in ("cloud", "cascade_cloud") else "edge"
        categories[pair["category"]].append(pair[f"score_{side}"])
    calls = _calls(routes)
    limit = budget_limit(len(pairs), budget)
    if calls["cloud_calls"] > limit:
        raise ValueError(f"calibration budget exceeded for {policy['policy_id']}")
    macro = math.fsum(math.fsum(v) / len(v) for v in categories.values()) / len(categories)
    return dict(policy, calib_cloud_limit=limit, calib_macro_score=macro,
                **{f"calib_{k}": v for k, v in calls.items()})


def calibrate(predictions, pairs, out, budgets=DEFAULT_BUDGETS):
    """Fit only calib rows and atomically publish the frozen thresholds."""
    requests, models = _load_split(Path(predictions), Path(pairs), "calib")
    budgets = [_number(b, "budget") for b in budgets]
    if not budgets or len(set(budgets)) != len(budgets):
        raise ValueError("expected distinct nonempty budgets")
    grid = cascade_grid(models[PRIMARY], requests, budgets)
    policies = []
    for model, scores in models.items():
        for b in budgets:
            direct = (direct_threshold(scores, b), 0.0, None)
            policies.append(_calibrate_policy("direct", model, b, direct, requests, scores))
            if model == PRIMARY:
                policies.append(_calibrate_policy("cascade", model, b, grid[b], requests, scores))
    frozen = dict(version=1, split="calib", budgets=budgets, cascade_bands=CASCADE_BANDS,
                  calib_prompt_ids=sorted({r["prompt_id"] for r in requests}),
                  calib_group_ids=list(dict.fromkeys(r["group_id"] for r in requests)),
                  policies=policies)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / "thresholds.json"
        path.write_text(json.dumps(frozen, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        path.replace(out / path.name)
    return frozen


def _frozen_policies(path, requests, models):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(frozen, dict) or frozen.get("version") != 1 or frozen.get("split") != "calib":
        raise ValueError(f"{path}: expected frozen calib thresholds")
    for field in ("prompt_id", "group_id"):
        ids = frozen.get(f"calib_{field}s")
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"{path}: missing calib {field}s")
        common = set(ids).intersection(r[field] for r in requests)
        if common:
            raise ValueError(f"calib/test overlap in {field}: {next(iter(common))!r}")
    budgets = frozen.get("budgets")
    policies = frozen.get("policies")
    if not isinstance(budgets, list) or not budgets or not isinstance(policies, list):
        raise ValueError(f"{path}: missing budgets or policies")
    expected = {_policy_id("direct", key, b) for key in models for b in budgets}
    expected.update(_policy_id("cascade", PRIMARY, b) for b in budgets)
    for policy in policies:
        if not isinstance(policy, dict):
            raise ValueError(f"{path}: invalid policy")
        key = _model(policy, path)
        budget = _number(policy.get("budget"), "budget")
        strategy = policy.get("strategy")
        name = _policy_id(strategy, key, budget)
        if name not in expected or policy.get("policy_id") != name:
            raise ValueError(f"{path}: duplicate or unexpected policy {name}")
        expected.remove(name)
        _number(policy.get("tau"), "tau")
        band = _number(policy.get("band"), "band")
        if strategy == "cascade":
            _number(policy.get("hps_gate"), "hps_gate")
            if band <= 0:
                raise ValueError(f"{name}: invalid cascade band")
        elif band != 0 or "hps_gate" not in policy or policy["hps_gate"] is not None:
            raise ValueError(f"{name}: invalid direct thresholds")
        n, k = policy.get("calib_n"), policy.get("calib_cloud_calls")
        direct, cascaded = policy.get("calib_direct_cloud_calls"), policy.get("calib_cascade_cloud_calls")
        checks = policy.get("calib_cascade_calls")
        if (any(type(v) is not int or v < 0 for v in (n, k, direct, cascaded, checks))
                or not n or k > budget_limit(n, budget) or k != direct + cascaded
                or not cascaded <= checks <= n - direct or (strategy == "direct" and checks)
                or policy.get("calib_edge_calls") != n - direct or policy.get("calib_cloud_rate") != k / n
                or policy.get("calib_cloud_limit") != budget_limit(n, budget)):
            raise ValueError(f"{name}: inconsistent calibration budget")
    if expected:
        raise ValueError(f"{path}: missing frozen policy {min(expected)}")
    return policies


def _baseline(strategy, k=None, seed=None):
    name = strategy if seed is None else f"random-{k}-{seed}"
    return dict(policy_id=name, strategy=strategy, objective=None, features=None, train_seed=None,
                budget=None, random_seed=seed, tau=None, band=None, hps_gate=None,
                calib_n=None, calib_cloud_calls=None, calib_cloud_rate=None)


def _write(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def _route_record(meta, pair, score, decision, route):
    cloud = route in ("cloud", "cascade_cloud")
    side = "cloud" if cloud else "edge"
    return dict(meta, **{key: pair[key] for key in PAIR_FIELDS}, router_score=score, decision=decision,
                route=route, cloud_called=cloud, edge_called=route != "cloud", status="ok",
                hps_called=decision == "cascade", hps_edge=pair["hps_edge"] if decision == "cascade" else None,
                **{m: pair[f"{m}_{side}"] for m in METRICS})


def _replay_policy(stream, policy, requests, scores):
    meta = {k: v for k, v in policy.items() if not k.startswith("calib_")}
    counts = Counter()
    for i, pair in enumerate(requests):
        score = None if scores is None else scores[i]
        if scores is None:
            decision = route = policy["strategy"]
        else:
            decision, route = _route(policy, score, pair)
        counts[route] += 1
        _write(stream, _route_record(meta, pair, score, decision, route))
    calls = _calls(counts)
    drift = None if scores is None else calls["cloud_rate"] - policy["budget"]
    return dict(policy, **calls, budget_drift=drift)


def replay(predictions, pairs, out, thresholds=None, random_repeats=20):
    """Read frozen thresholds, measure test drift and match random by actual k."""
    if type(random_repeats) is not int or random_repeats <= 0:
        raise ValueError("random_repeats must be a positive integer")
    out = Path(out)
    requests, models = _load_split(Path(predictions), Path(pairs), "test")
    path = Path(thresholds) if thresholds is not None else out / "thresholds.json"
    policies = _frozen_policies(path, requests, models)
    n = len(requests)
    results, actual_counts = [], set()
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        routes = Path(tmp) / "routes.jsonl.gz"
        masks = Path(tmp) / "random_masks.jsonl"
        summary = Path(tmp) / "policies.jsonl"
        with gzip.GzipFile(routes, "wb", compresslevel=4, mtime=0) as gz, io.TextIOWrapper(gz, "utf-8") as log:
            for strategy in ("edge", "cloud"):
                results.append(_replay_policy(log, _baseline(strategy), requests, None))
            for policy in policies:
                scores = models[_model(policy, path)]
                result = _replay_policy(log, dict(policy, random_seed=None), requests, scores)
                results.append(result)
                actual_counts.add(result["cloud_calls"])
        with masks.open("w", encoding="utf-8") as stream:
            for k in sorted(actual_counts):
                for seed in range(random_repeats):
                    indices = [i for i, cloud in enumerate(random_mask(n, k, seed)) if cloud]
                    meta = _baseline("random", k, seed)
                    calls = _calls(Counter(cloud=k, edge=n - k))
                    results.append(dict(meta, **calls, budget_drift=None))
                    _write(stream, dict(policy_id=meta["policy_id"], n=n, cloud_calls=k,
                                        random_seed=seed, cloud_indices=indices))
        with summary.open("w", encoding="utf-8") as stream:
            for row in results:
                _write(stream, row)
        for file in (routes, masks, summary):
            file.replace(out / file.name)
    return results


def iter_routes(out, include_random=True):
    """Stream policy-major logs, retaining only the two baselines for expansion."""
    out = Path(out)
    edge, cloud = [], []
    for _, row in _jsonl(out / "routes.jsonl.gz"):
        if include_random and row["strategy"] in ("edge", "cloud"):
            (edge if row["strategy"] == "edge" else cloud).append(row.copy())
        yield row
    if not include_random:
        return
    if not edge or len(edge) != len(cloud) or any(
            (e["prompt_id"], e["seed"]) != (c["prompt_id"], c["seed"]) for e, c in zip(edge, cloud)):
        raise ValueError("inconsistent edge/cloud request order")
    for loc, mask in _jsonl(out / "random_masks.jsonl"):
        indices = mask["cloud_indices"]
        chosen = set(indices)
        if (mask["n"] != len(edge) or len(indices) != len(chosen) or len(chosen) != mask["cloud_calls"]
                or any(type(i) is not int or not 0 <= i < len(edge) for i in chosen)):
            raise ValueError(f"{loc}: invalid random mask")
        for i, row in enumerate(edge):
            yield dict(cloud[i] if i in chosen else row, strategy="random", policy_id=mask["policy_id"],
                       random_seed=mask["random_seed"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("calibrate", help="fit thresholds using calib only")
    test = commands.add_parser("replay", help="replay frozen policies on test only")
    for command in (fit, test):
        command.add_argument("--predictions", required=True, type=Path)
        command.add_argument("--pairs", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
    fit.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS)
    test.add_argument("--thresholds", type=Path, help="defaults to OUT/thresholds.json")
    test.add_argument("--random-repeats", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        if args.command == "calibrate":
            frozen = calibrate(args.predictions, args.pairs, args.out, args.budgets)
            print(f"Froze {len(frozen['policies'])} policies in {args.out / 'thresholds.json'}")
        else:
            results = replay(args.predictions, args.pairs, args.out, args.thresholds, args.random_repeats)
            print(f"Replayed {len(results)} policies on {results[0]['n']} requests in {args.out}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
