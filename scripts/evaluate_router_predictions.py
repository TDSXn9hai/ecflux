"""Evaluate frozen router scores against test-only labels, without fitting thresholds.

python scripts/evaluate_router_predictions.py --predictions predictions.jsonl \
    --labels test_labels.jsonl --out outputs/router/test_metrics
"""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.labels import finite_score  # noqa: E402
from ecflux.router.pairs import SPLITS, sha256_file  # noqa: E402
from ecflux.router.train import classification_metrics, spearman  # noqa: E402

THRESHOLDS = {"bce": 0.5, "regression": 0.0, "rule": 0.5}
METRICS = ("auroc", "accuracy", "precision", "recall", "f1", "specificity", "spearman")
RULE_NOTE = "Fixed structural heuristic with uncalibrated scores. Threshold 0.5 is diagnostic only. No training seeds."


def records(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:{line_no}"
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("prompt_id"), str) or not row["prompt_id"].strip():
                raise ValueError(f"{location}: invalid prompt_id")
            yield location, row["prompt_id"], row


def read_test_labels(path):
    targets = {}
    for loc, pid, row in records(path):
        if row.get("split") != "test":
            raise ValueError(f"{loc}: expected test-only labels")
        if pid in targets:
            raise ValueError(f"{loc}: duplicate test label {pid!r}")
        if type(row.get("label")) not in (int, float) or row["label"] not in (0, 1):
            raise ValueError(f"{loc}: invalid binary label")
        targets[pid] = (row["label"], finite_score(row.get("gap"), f"{loc} gap"))
    if not targets:
        raise ValueError("no test labels")
    return targets


def read_predictions(path, targets):
    models = defaultdict(dict)
    for loc, pid, row in records(path):
        objective, features, seed = row.get("objective"), row.get("features"), row.get("train_seed")
        if (objective not in THRESHOLDS or features not in ("emb", "emb+struct", "struct")
                or type(seed) is not int or seed < 0 or (objective == "rule" and (features, seed) != ("struct", 0))):
            raise ValueError(f"{loc}: invalid objective, features or train_seed")
        scores = models[objective, features, seed]
        if row.get("split") not in SPLITS:
            raise ValueError(f"{loc}: invalid split")
        if row["split"] != "test":
            if pid in targets:
                raise ValueError(f"{loc}: split mismatch for test prompt {pid!r}")
            continue
        if pid not in targets:
            raise ValueError(f"{loc}: unexpected test prediction {pid!r}")
        if pid in scores:
            raise ValueError(f"{loc}: duplicate test prediction {pid!r}")
        score = finite_score(row.get("score"), f"{loc} score")
        if objective in ("bce", "rule") and not 0 <= score <= 1:
            raise ValueError(f"{loc}: {objective} score outside [0, 1]")
        scores[pid] = score
    if not models:
        raise ValueError("no predictions")
    for key, scores in models.items():
        missing = targets.keys() - scores.keys()
        if missing:
            raise ValueError(f"{key}: missing {len(missing)} test predictions, including {min(missing)!r}")
    return models


def seed_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["objective"] != "rule":
            groups[row["objective"], row["features"]].append(row)
    summary = []
    for (objective, features), group in groups.items():
        entry = {"objective": objective, "features": features, "n_seeds": len(group),
                 "train_seeds": [row["train_seed"] for row in group]}
        for metric in METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            entry[metric + "_n"] = len(values)
            entry[metric + "_mean"] = statistics.mean(values) if values else None
            entry[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(entry)
    return summary


def evaluate(predictions, labels):
    targets = read_test_labels(labels)
    models = read_predictions(predictions, targets)
    ids = sorted(targets)
    y, gap = np.array([targets[pid] for pid in ids], dtype=np.float64).T
    rows = []
    for (objective, features, seed), scores in sorted(models.items()):
        values = np.array([scores[pid] for pid in ids], dtype=np.float64)
        threshold = THRESHOLDS[objective]
        rows.append({"objective": objective, "features": features, "train_seed": seed,
                     "n_prompts": len(ids), "threshold": threshold,
                     **classification_metrics(y, values, threshold), "spearman": spearman(values, gap),
                     "note": RULE_NOTE if objective == "rule" else ""})
    return {
        "split": "test", "n_prompts": len(ids), "n_positive": int(y.sum()),
        "labels_sha256": sha256_file(labels), "predictions_sha256": sha256_file(predictions),
        "protocol": {"positive": "score >= threshold", "thresholds": THRESHOLDS, "rule": RULE_NOTE,
                     "spearman": "score vs gap, average ranks for ties",
                     "seeds": "Mean and sample standard deviation (ddof=1) over defined values per metric.",
                     "undefined": "Single-class AUROC, constant rank correlation and std with n < 2 are null."},
        "models": rows, "seed_summary": seed_summary(rows),
    }


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = evaluate(args.predictions, args.labels)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(args.out / "metrics.csv", report["models"], list(report["models"][0]))
    fields = ["objective", "features", "n_seeds", "train_seeds"]
    fields += [f"{metric}_{suffix}" for metric in METRICS for suffix in ("n", "mean", "std")]
    write_csv(args.out / "seed_summary.csv", report["seed_summary"], fields)
    print(f"{len(report['models'])} models, {report['n_prompts']} test prompts -> {args.out}")


if __name__ == "__main__":
    main()
