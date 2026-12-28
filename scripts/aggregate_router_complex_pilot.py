"""Aggregate T2I-CompBench component scores for a router complex pilot."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import mean


DEFAULT_DATA_PATH = (Path(__file__).resolve().parents[1]
                     / "data/benchmarks/T2I-CompBench/examples/dataset")
COMPONENT_FILES = {
    "attribute": "annotation_blip/vqa_result.json",
    "spatial": "labels/annotation_obj_detection_2d/vqa_result.json",
    "action": "annotation_clip/vqa_result.json",
}


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"{path}: cannot read input: {exc}") from exc


def _parse_json(text: str, location: str):
    try:
        return json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{location}: invalid JSON: {exc}") from exc


def _question_id(row, seen: dict, location: str) -> int:
    if not isinstance(row, dict):
        raise ValueError(f"{location}: expected a JSON object")
    qid = row.get("question_id")
    if type(qid) is not int or qid < 0:
        raise ValueError(f"{location}: question_id must be a nonnegative integer")
    if qid in seen:
        raise ValueError(f"{location}: duplicate question_id {qid}")
    return qid


def _normalize(prompt: str) -> str:
    return prompt.strip().split(".")[0].lower()


def _read_mapping(path: Path) -> dict:
    prompts = {}
    for line_no, line in enumerate(_read_text(path).split("\n"), 1):
        if not line.strip():
            continue
        location = f"{path}:{line_no}"
        row = _parse_json(line, location)
        qid = _question_id(row, prompts, location)
        if row.get("category") != "complex":
            raise ValueError(f"{location}: question_id {qid}: category must be 'complex'")
        prompt = row.get("prompt")
        normalized = _normalize(prompt) if isinstance(prompt, str) else ""
        if not normalized:
            raise ValueError(f"{location}: question_id {qid}: expected a nonempty prompt")
        prompts[qid] = normalized
    if not prompts:
        raise ValueError(f"{path}: mapping must contain at least one image")
    expected = set(range(len(prompts)))
    if prompts.keys() != expected:
        raise ValueError(f"{path}: mapping question_id values must be continuous from 0: "
                         f"missing {sorted(expected - prompts.keys())}, "
                         f"extra {sorted(prompts.keys() - expected)}")
    return prompts


def _read_scores(path: Path, mapping: dict) -> dict:
    rows = _parse_json(_read_text(path), str(path))
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a JSON array of scores")
    scores = {}
    for index, row in enumerate(rows):
        location = f"{path}: record {index}"
        qid = _question_id(row, scores, location)
        if qid not in mapping:
            raise ValueError(f"{location}: extra question_id {qid}")
        answer = row.get("answer")
        error = f"{location}: question_id {qid}: answer must be a finite number or numeric string"
        if type(answer) not in (int, float, str) or (isinstance(answer, str) and "_" in answer):
            raise ValueError(error)
        try:
            score = float(answer)
        except (ValueError, OverflowError) as exc:
            raise ValueError(error) from exc
        if not math.isfinite(score):
            raise ValueError(error)
        scores[qid] = score
    missing = mapping.keys() - scores.keys()
    if missing:
        raise ValueError(f"{path}: missing question_id values {sorted(missing)}")
    return scores


def _read_prompts(path: Path) -> set:
    return {_normalize(line) for line in _read_text(path).splitlines() if line.strip()}


def _average(scores) -> float:
    average = sum(scores) / len(scores)
    # Avoid intermediate float overflow while keeping the official formula for ordinary scores.
    return average if math.isfinite(average) else mean(scores)


def complex_groups(data_path: Path, source: str, prompts: dict) -> dict:
    """The development split comes from official train, the test split from val."""
    if source not in ("train", "val"):
        raise ValueError(f"invalid complex source {source!r}")
    groups = {}
    for group in ("spatial", "action", "spatialaction"):
        for text in _read_prompts(data_path / f"complex_{source}_{group}.txt"):
            if text in groups:
                raise ValueError(f"ambiguous complex_{source} prompt: {text!r}")
            groups[text] = group
    result = {}
    for qid, prompt in prompts.items():
        normalized = _normalize(prompt)
        if normalized not in groups:
            raise ValueError(f"question_id {qid}: unknown complex_{source} prompt {prompt!r}")
        result[qid] = groups[normalized]
    return result


def complex_score(group: str, attribute: float, spatial: float, action: float) -> float:
    if group == "spatial":
        return _average((spatial, attribute))
    if group == "action":
        return _average((action, attribute))
    if group == "spatialaction":
        return _average((attribute, spatial, action))
    raise ValueError(f"invalid complex group {group!r}")


def _atomic_write(path: Path, text: str) -> None:
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False)
    temp_path = Path(stream.name)
    try:
        with stream:
            stream.write(text)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def aggregate(outpath: Path, data_path: Path, mapping_path: Path) -> dict:
    mapping = _read_mapping(mapping_path)
    component_paths = {name: outpath / filename for name, filename in COMPONENT_FILES.items()}
    scores = {name: _read_scores(path, mapping) for name, path in component_paths.items()}
    spatial_path = data_path / "complex_val_spatial.txt"
    action_path = data_path / "complex_val_action.txt"
    val_path = data_path / "complex_val.txt"
    spatial_prompts = _read_prompts(spatial_path)
    action_prompts = _read_prompts(action_path)
    val_prompts = _read_prompts(val_path)

    results = []
    for qid in range(len(mapping)):
        prompt = mapping[qid]
        # Preserve the original val-only pilot protocol. The full runner uses
        # complex_groups to validate membership in the appropriate source.
        group = ("spatial" if prompt in spatial_prompts else
                 "action" if prompt in action_prompts else "spatialaction")
        score = complex_score(group, **{name: values[qid] for name, values in scores.items()})
        results.append({"question_id": qid, "answer": score})

    score_avg = _average([row["answer"] for row in results])
    output_dir = outpath / "annotation_3_in_1"
    result_path = output_dir / "vqa_result.json"
    score_path = output_dir / "vqa_score.txt"
    manifest_path = outpath / "complex_pilot_manifest.json"
    summary = {
        "complete_official_val": False,
        "n_images": len(results),
        "mean_score": score_avg,
        "result_path": str(result_path),
        "score_path": str(score_path),
        "manifest_path": str(manifest_path),
    }
    manifest = {
        **summary,
        "components": {name: str(path) for name, path in component_paths.items()},
        "mapping_path": str(mapping_path),
        "data_path": str(data_path),
        "n_unique_official_val_prompts": len(val_prompts),
        "n_images_with_official_val_prompt": sum(prompt in val_prompts for prompt in mapping.values()),
        "prompt_normalization": "strip().split('.')[0].lower()",
        "formula_order": ["spatial", "action", "otherwise"],
        "formulas": {
            "spatial": "(spatial + attribute) / 2",
            "action": "(action + attribute) / 2",
            "otherwise": "(attribute + spatial + action) / 3",
        },
    }
    outputs = {
        result_path: json.dumps(results, allow_nan=False) + "\n",
        score_path: f"score avg:{score_avg}\n",
        manifest_path: json.dumps(manifest, indent=2, allow_nan=False) + "\n",
    }
    inputs = [mapping_path, *component_paths.values(), spatial_path, action_path, val_path]
    # Check both directory entries and symlink targets before publishing any output.
    protected = {candidate for path in inputs
                 for candidate in (path.parent.resolve() / path.name, path.resolve())}
    for path in outputs:
        if path.parent.resolve() / path.name in protected or path.resolve() in protected:
            raise ValueError(f"{path}: output would overwrite an input")
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, text in outputs.items():
        _atomic_write(path, text)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outpath", required=True, type=Path, help="pilot component output directory")
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH,
                        help="T2I-CompBench dataset directory (default: %(default)s)")
    parser.add_argument("--mapping", type=Path, help="pilot mapping JSONL (default: <outpath>/mapping.jsonl)")
    args = parser.parse_args()
    summary = aggregate(args.outpath, args.data_path, args.mapping or args.outpath / "mapping.jsonl")
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
