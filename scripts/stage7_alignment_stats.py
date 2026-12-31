"""Prompt-paired alignment estimates on held-out real images, conditioned on the chosen runs."""

import argparse
import json
from pathlib import Path

import numpy as np

from stage7_images import read, write
from stage7_train import OUT, ROOT


FIELDS = ("vel_mse", "rf_mse", "hid_sum", "attn_sum")
TIMES = (0.2, 0.5, 0.8)
META = ("source_sha256", "cache_manifest_sha256", "teacher_sha256", "teacher_hidden",
        "batch", "query_stride", "device", "dtype")


def values(folder, name, originals, shared):
    rows = read(folder / f"{name}.jsonl")
    n = len(originals)
    if len(rows) != n * len(TIMES):
        raise ValueError(f"{name} has incomplete records")
    model = rows[0]["model_sha256"]
    for j, row in enumerate(rows):
        i, t = divmod(j, len(TIMES))
        ident = (name, model, i, f"holdout-{i:03}", TIMES[t], i + 740000, originals[i]["image_sha256"],
                 n, int(folder.name[1:]))
        if ident != tuple(row[k] for k in ("model", "model_sha256", "sample_index", "prompt_id", "t",
                                           "noise_seed", "image_sha256", "n", "teacher")):
            raise ValueError(f"unpaired input {name}:{j}")
        for k in META:
            if shared.setdefault(k, row[k]) != row[k]:
                raise ValueError(f"changed {k} at {name}:{j}")
        if shared.setdefault(i, row["cache_sha256"]) != row["cache_sha256"]:
            raise ValueError(f"changed cache at {name}:{j}")
        for term in ("hid", "attn"):
            if sum(row[term + "_layers"].values()) != row[term + "_sum"]:
                raise ValueError(f"invalid {term} sum")
    v = np.array([[r[k] for k in FIELDS] for r in rows], dtype=np.float64)
    if not np.isfinite(v).all() or (v < 0).any():
        raise ValueError("invalid loss")
    return v.reshape(n, len(TIMES), -1)


def paired(candidate, reference, draws=10000):
    # A model list contains the same arms at different training seeds.
    if candidate.shape != reference.shape or candidate.ndim != 4:
        raise ValueError("unaligned seed or input axes")
    delta = candidate - reference
    per_image = delta.mean(axis=(0, 2))
    rng = np.random.default_rng(73211)
    n = len(per_image)
    boot = np.concatenate([per_image[rng.integers(n, size=(min(250, draws-i), n))].mean(axis=1)
                           for i in range(0, draws, 250)])
    means = delta.mean(axis=(0, 1, 2))
    ci = np.quantile(boot, [.025, .975], axis=0)
    return {field: dict(reference=float(reference[..., k].mean()), candidate=float(candidate[..., k].mean()),
                        delta=float(means[k]), ci95=ci[:, k].tolist(),
                        by_seed=delta[..., k].mean(axis=(1, 2)).tolist(),
                        by_time=delta[..., k].mean(axis=(0, 1)).tolist())
            for k, field in enumerate(FIELDS)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher", type=int, choices=[4, 9], required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seeds", type=int, nargs="+", default=[681, 682])
    p.add_argument("--pairs", nargs="+", required=True, help="candidate-reference, e.g. new-vel full-pruned")
    args = p.parse_args()
    original = read(ROOT / "data/composition_followup/hps_holdout.jsonl")
    if len(original) != 200 or len(set(args.seeds)) != len(args.seeds):
        p.error("invalid holdout or duplicate seeds")
    folder = OUT / "alignment" / f"t{args.teacher}"
    shared, cache = {}, {}

    def load(arm):
        batch = []
        for seed in args.seeds:
            name = arm if arm in ("full", "pruned") else f"{arm}_s{seed}_{args.steps}"
            if name not in cache:
                cache[name] = values(folder, name, original, shared)
            batch.append(cache[name])
        return np.stack(batch)

    for pair in args.pairs:
        left, right = pair.split("-")
        historical = {left, right} <= {"full", "pruned"}
        if historical:
            result = paired(load(left)[:1], load(right)[:1])
        else:
            result = paired(load(left), load(right))
        label = "historical" if historical else f"{args.steps}_" + "_".join(map(str, args.seeds))
        data = dict(pair=pair, teacher=args.teacher, seeds=[] if historical else args.seeds, t=TIMES,
                    n=len(original), draws=10000, bootstrap_seed=73211, results=result)
        write(folder / f"{pair}_{label}.json", json.dumps(data, indent=2, allow_nan=False))
        print(pair, {k: round(v["delta"], 7) for k, v in result.items()})


if __name__ == "__main__":
    main()
