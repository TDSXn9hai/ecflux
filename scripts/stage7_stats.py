"""Summarize complete paired evaluations, keeping generation seeds together."""

import argparse
import json
from pathlib import Path
import numpy as np

from stage7_train import OUT


def scores(path, metric):
    raw = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if metric == "geneval":
            p = Path(r["filename"])
            key = (r["tag"], int(p.parents[1].name), int(p.stem))
            value = float(r["correct"])
        else:
            key = (r.get("category", "holdout"), r["prompt_id"], r.get("seed", 42))
            value = float(r[metric])
        if key in raw or not np.isfinite(value):
            raise ValueError(f"Duplicate or non-finite: {path}, {key}")
        raw[key] = (r["prompt"], value)
    return raw


def strata(values, reference, samples):
    if reference is not None and (values.keys() != reference.keys()
                                  or any(values[k][0] != reference[k][0] for k in values)):
        raise ValueError("evaluations are not paired")
    groups = {}
    for key, (_, score) in sorted(values.items()):
        cat, prompt, seed = key
        groups.setdefault(cat, {}).setdefault(prompt, []).append(score - (reference[key][1] if reference else 0))
    if any(len(x) != samples for g in groups.values() for x in g.values()):
        raise ValueError("unexpected number of samples in a prompt")
    return {c: np.array(list(g.values())).mean(axis=1) for c, g in groups.items()}


def estimate(groups, rng, draws):
    sub = {name: float(v.mean()) for name, v in groups.items()}
    samples = np.zeros(draws)
    for values in groups.values():
        for i in range(0, draws, 500):
            idx = rng.integers(0, len(values), (min(500, draws-i), len(values)))
            samples[i:i+len(idx)] += values[idx].mean(axis=1) / len(groups)
    return dict(macro=float(np.mean(list(sub.values()))),
                ci95=np.quantile(samples, [.025, .975]).tolist(), categories=sub)


def evaluate(names, pairs, folder, metric, n, samples, draws):
    filename = "results.jsonl" if metric == "geneval" else "aux.jsonl"
    results, inputs = {}, {}
    for name in names:
        path = folder / name / filename
        if path.exists():
            inputs[name] = scores(path, metric)
            if len(inputs[name]) != n*samples:
                raise ValueError(f"incomplete {path}")
            results[name] = estimate(strata(inputs[name], None, samples), np.random.default_rng(7241), draws)
    for left, right in pairs:
        if left in inputs and right in inputs:
            groups = strata(inputs[left], inputs[right], samples)
            results[left + "-" + right] = estimate(groups, np.random.default_rng(7241), draws)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seeds", type=int, nargs="+", default=[681, 682])
    p.add_argument("--samples", type=int, default=2)
    args = p.parse_args()
    base = ["base", "pruned", "full", "cloud"]
    bpairs = [("full", "pruned"), ("full", "base"), ("pruned", "base"), ("cloud", "full")]
    results = {}
    for metric in ("hps", "clip"):
        results["structure_" + metric] = evaluate(base, bpairs, OUT/"structure", metric, 120, 2, args.draws)
    results["gen4"] = evaluate(base, bpairs, OUT/"geneval_4", "geneval", 553, 4, args.draws)
    arms = ["vel", "rf", "vh", "va", "legacy", "new", "v4", "n4",
            "vel_mix", "new_mix", "v4_mix", "n4_mix", "rf_mix"]
    pairs = [("new", "vel"), ("new", "legacy"), ("new", "vh"), ("new", "va"),
             ("vel", "rf"), ("legacy", "vel"), ("new_mix", "vel_mix"),
             ("new_mix", "new"), ("vel_mix", "vel"), ("n4", "v4"), ("n4_mix", "v4_mix"),
             ("n4_mix", "n4"), ("v4_mix", "v4"), ("n4_mix", "new_mix"), ("new_mix", "rf_mix")]
    for seed in args.seeds:
        names = {x: f"{x}_s{seed}_{args.steps}" for x in arms}
        comps = [(names[x], names[y]) for x, y in pairs]
        for metric, directory, n, samples in [("hps", "holdout", 200, 1), ("clip", "holdout", 200, 1),
                                               ("geneval", f"geneval_{args.samples}", 553, args.samples)]:
            results[f"{metric}_{seed}"] = evaluate(names.values(), comps, OUT/directory,
                                                    metric, n, samples, args.draws)
    path = OUT / f"statistics_{args.steps}_{args.samples}.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False))
    for metric, table in results.items():
        if table:
            print(metric, ", ".join(f"{k} {v['macro']:.5f}" for k, v in table.items()))


if __name__ == "__main__":
    main()
