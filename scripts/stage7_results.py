"""Join audited GenEval, preference and structure coverage by checkpoint name.

Run stage7_audit.py and both HPS summary commands before exporting this table.
Only aggregate scores and counts leave the raw experiment directory.
"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import fmean

if __package__:
    from . import stage7_images as images
else:
    import stage7_images as images


ROOT = images.OUT.parent
TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def load(path):
    return json.loads(path.read_bytes())


def preference_scores(summary, size):
    """Index macro scores only for complete runs. Reused images retain their original source."""
    scores = {}
    for name, info in summary["runs"].items():
        if not info["complete"]:
            continue
        row = {}
        for metric in ("hps", "clip"):
            data = summary["metrics"][metric]
            if name in data["historical"]:
                result = data["historical"][name]
            else:
                arm, seed, steps = name.rsplit("_", 2)
                if size == 3185:
                    if steps != "2400":
                        raise ValueError(f"unexpected long run {name}")
                    result = data["arms"][arm]["by_seed"][seed[1:]]
                else:
                    label = arm.removesuffix("_mix")
                    group, = [k for k, g in summary["groups"].items() if label in g["arms"]
                              and g["steps"] == int(steps) and int(seed[1:]) in g["seeds"]]
                    result = data["groups"][group]["models"][label]["by_seed"][seed[1:]]
            if len(result["categories"]) != 4 or not math.isclose(
                    result["macro"], fmean(result["categories"].values()), abs_tol=1e-10):
                raise ValueError(f"{name}: inconsistent {metric} score")
            row[f"{metric}_{size}"] = result["macro"]
        scores[name] = row
    return scores


def structure_counts(root):
    manifest, hashes, reviews = {}, set(), Counter()
    for path in sorted((root / "structure").glob("*/aux.jsonl")):
        name = path.parent.name
        rows = images.read(path)
        expected = {(p["prompt_id"], s) for p in images.prompts() for s in images.SEEDS}
        model = {}
        for row in rows:
            key = row["prompt_id"], row["seed"]
            sha = row["image_sha256"]
            if row["model"] != name or key in model or sha in hashes:
                raise ValueError(f"{name}: duplicate image or mismatched name")
            model[key] = sha
            hashes.add(sha)
        if set(model) != expected:
            raise ValueError(f"{name}: incomplete structure grid")
        manifest[name] = model

    # Repeat spot checks have a separate protocol and are counted separately.
    for path in [root / "ai_review/observations.jsonl", *sorted(root.glob("*/report/observations.jsonl"))]:
        checked = set()
        for row in images.read(path):
            name, key = row["model"], (row["prompt_id"], row["seed"])
            if (row["human"] is not False or row["ai_severity"] not in ("0", "1", "2", "3", "NA")
                    or row["image_sha256"] != manifest[name][key] or (name, key) in checked):
                raise ValueError(f"{path}: unmatched, duplicate or invalid AI rating")
            checked.add((name, key))
            reviews[name] += 1
        for name in {n for n, _ in checked}:
            if any((name, k) not in checked for k in manifest[name]):
                raise ValueError(f"{path}: partial observations for {name}")
    return {name: (len(records), reviews[name]) for name, records in manifest.items()}


def collect(root):
    audit = load(root / "audit.json")
    hashes = load(root / "audit_hash.json")["train"]
    expected = set(audit["train"]) | {"base", "cloud", "full", "pruned", "prune_P", "prune_F", "prune_D", "prune_P31"}
    if (set(hashes) != set(audit["train"]) or set(audit["holdout"]) != expected
            or len(audit["geneval"]) != len(expected)
            or {Path(k).name for k in audit["geneval"]} != expected):
        raise ValueError("rerun the audits after completing all evaluations")
    for name, info in audit["train"].items():
        if not hashes[name]["hash_rechecked"] or dict(info, hash_rechecked=True) != hashes[name]:
            raise ValueError(f"unverified training run {name}")
    long = preference_scores(load(root / "hpsv2_filtered/summary.json"), 3185)
    subset = preference_scores(load(root / "hpsv2_subset/summary.json"), 1024)
    structure = structure_counts(root)
    if not set(long) <= set(subset) <= expected or not set(structure) <= expected:
        raise ValueError("unexpected or missing reference models")
    rows = []
    for key, record in sorted(audit["geneval"].items()):
        path = root / key
        name = path.name
        samples = int(path.parent.name.split("_")[1])
        metrics = load(path / "scores.json")
        aux = root / "holdout" / name / "aux.jsonl"
        holdout = images.read(aux)
        if (samples not in (2, 4) or record["records"] != 553 * samples
                or record["sha256"] != images.digest(path / "results.jsonl")
                or not math.isclose(metrics["macro"], fmean(metrics[k] for k in TAGS), abs_tol=1e-10)
                or len(holdout) != 200 or audit["holdout"][name]["sha256"] != images.digest(aux)):
            raise ValueError(f"{name}: check scores and audit freshness")
        n, observations = structure.get(name, (0, 0))
        rows.append(dict(name=name, geneval_samples_per_prompt=samples, geneval_macro=metrics["macro"],
                         **{k: metrics[k] for k in TAGS},
                         **{f"{k}_200": fmean(r[k] for r in holdout) for k in ("hps", "clip")},
                         **{f"{k}_{s}": data.get(name, {}).get(f"{k}_{s}")
                            for k in ("hps", "clip") for s, data in [(3185, long), (1024, subset)]},
                         structure_images=n, structure_ai_observations=observations))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True, help="new CSV file")
    args = parser.parse_args()
    table = collect(args.root)
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print(args.out, len(table), "runs")
