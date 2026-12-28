"""Merge per-category T2I-CompBench prompt scores for one model."""

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile


REQUIRED_FIELDS = {"prompt_id", "category", "prompt", "split", "model_id", "metric", "score"}


def _read_scores(path):
    with path.open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            location = f"{path}:{line_no}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{location}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            missing = REQUIRED_FIELDS - row.keys()
            if missing:
                raise ValueError(f"{location}: missing fields: {', '.join(sorted(missing))}")
            if row["metric"] != "t2icompbench":
                raise ValueError(f"{location}: expected metric 't2icompbench', got {row['metric']!r}")
            score = row["score"]
            try:
                valid_score = type(score) in (int, float) and math.isfinite(score)
            except OverflowError:
                valid_score = False
            if not valid_score:
                raise ValueError(f"{location}: expected a finite numeric score, got {score!r}")
            if not isinstance(row["category"], str):
                raise ValueError(f"{location}: expected a string category")
            yield location, row


def merge_scores(inputs, out):
    """Write scores in input order and return the per-prompt summary."""
    output_path = out.resolve()
    if any(path.resolve() == output_path for path in inputs):
        raise ValueError(f"{out}: output must differ from the input files")

    seen = set()
    categories = defaultdict(list)
    scores = []
    model_id = None
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=out.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            for path in inputs:
                for location, row in _read_scores(path):
                    if not scores:
                        model_id = row["model_id"]
                    elif row["model_id"] != model_id:
                        raise ValueError(f"{location}: expected model_id {model_id!r}, got {row['model_id']!r}")

                    prompt_id = row["prompt_id"]
                    try:
                        duplicate = prompt_id in seen
                    except TypeError as exc:
                        raise ValueError(f"{location}: expected a scalar prompt_id") from exc
                    if duplicate:
                        raise ValueError(f"{location}: duplicate prompt_id {prompt_id!r}")
                    seen.add(prompt_id)
                    scores.append(row["score"])
                    categories[row["category"]].append(row["score"])
                    try:
                        temp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    except ValueError as exc:
                        raise ValueError(f"{location}: cannot write JSON: {exc}") from exc

        if not scores:
            raise ValueError("input files contain no prompt scores")
        summary = {
            "model_id": model_id,
            "n_inputs": len(inputs),
            "n_prompts": len(scores),
            "categories": {name: mean(values) for name, values in categories.items()},
            "mean_score": mean(scores),
        }
        os.replace(temp_path, out)
        temp_path = None
        return summary
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", metavar="PATH", required=True)
    parser.add_argument("--out", type=Path, metavar="PATH", required=True, help="Output JSONL file")
    args = parser.parse_args(argv)
    try:
        summary = merge_scores(args.inputs, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
