"""Stage router pairs for T2I-CompBench and attach scores to their original keys."""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = ("edge", "cloud")
SPLITS = ("train", "dev", "calib", "test")
PAIR_FIELDS = ("prompt_id", "seed", "category", "prompt", "split", "model_id",
               "image_path", "image_sha256")
MAPPING_FIELDS = ("question_id", *PAIR_FIELDS, "sample_path")
PROMPT_FIELDS = ("prompt_id", "category", "prompt", "split", "model_id", "metric")


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            location = f"{path}:{line_no}"
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{location}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{location}: expected a JSON object")
            yield location, row


def _json(data) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def _jsonl(rows) -> str:
    return "".join(_json(row) + "\n" for row in rows)


def _atomic_write(path: Path, text: str) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w",
                                     suffix=".tmp", delete=False) as stream:
        temp_path = Path(stream.name)
        try:
            with stream:
                stream.write(text)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def _protect_inputs(destinations, inputs) -> None:
    # Check both the directory entries and their resolved targets. Inputs may be symlinks.
    protected = {candidate for path in inputs
                 for candidate in (path.parent.resolve() / path.name, path.resolve())}
    for path in destinations:
        if path.parent.resolve() / path.name in protected or path.resolve() in protected:
            raise ValueError(f"output would overwrite an input: {path}")


def _safe_component(value: str, field: str) -> None:
    if not value.strip() or value in (".", "..") or any(c in value for c in "/\\\0"):
        raise ValueError(f"unsafe {field} {value!r}")


def sample_name(prompt: str, question_id: int) -> str:
    # UniDet splits the basename at the *first* underscore, including for numeracy.
    _safe_component(prompt, "prompt")
    name = f"{prompt}_{question_id:06d}.png"
    if any(c in prompt for c in "_\r\n") or len(os.fsencode(name)) > 255:
        raise ValueError(f"unsafe prompt for T2I-CompBench filename: {prompt!r}")
    return name


def image_source(index: Path, location: str, row: dict) -> Path:
    from ecflux.router.pairs import sha256_file

    image_path = row.get("image_path")
    if not isinstance(image_path, str) or not image_path or "\0" in image_path:
        raise ValueError(f"{location}: invalid image_path")
    source = (index.parent / image_path).resolve()
    if not source.is_file():
        raise ValueError(f"{location}: missing image {source}")
    if sha256_file(source) != row.get("image_sha256"):
        raise ValueError(f"{location}: image SHA256 mismatch for {source}")
    return source


def _index_records(indexes, prompts, expected, model_id, split, pilot_only, categories):
    seen = set()
    records = {}
    for index in indexes:
        for location, row in _read_jsonl(index):
            prompt_id, seed, model = (row.get(field) for field in ("prompt_id", "seed", "model_id"))
            if not isinstance(prompt_id, str) or type(seed) is not int or not isinstance(model, str):
                raise ValueError(f"{location}: invalid pair key")
            key = (prompt_id, seed, model)
            if key in seen:
                raise ValueError(f"{location}: duplicate pair key {key!r}")
            seen.add(key)
            prompt = prompts.get(prompt_id)
            # The manifest determines split, category and pilot membership for known IDs.
            if prompt is None:
                if row.get("split") == split and (categories is None or row.get("category") in categories):
                    raise ValueError(f"{location}: extra task with unknown prompt_id {prompt_id!r}")
                continue
            if (prompt["split"] != split
                    or (categories is not None and prompt["category"] not in categories)
                    or (pilot_only and prompt.get("pilot") is not True)):
                continue
            for field in ("category", "prompt", "split", "model_id"):
                value = model_id if field == "model_id" else prompt[field]
                if row.get(field) != value:
                    raise ValueError(f"{location}: {field} mismatch for {key!r}")
            if key not in expected:
                raise ValueError(f"{location}: extra task (seed mismatch) for {key!r}")
            records[key] = (index, location, row)
    missing = expected - records.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} tasks, including {min(missing)!r}")
    return records


def stage(*, prompts: Path, pairs_root: Path, out: Path, model_id: str, split: str,
          seeds: list[int], pilot_only: bool = False, category: list[str] | None = None) -> dict:
    """Build per-category samples and mappings from the selected shard records."""
    from ecflux.router.pairs import build_jobs, read_prompt_jsonl, sha256_file

    if model_id not in MODELS:
        raise ValueError(f"invalid model_id {model_id!r}")
    rows = read_prompt_jsonl(prompts)
    jobs = build_jobs(rows, split, seeds, pilot_only, shard_id=0, num_shards=1)
    grouped = {}
    for job in jobs:
        grouped.setdefault(job.category, []).append(job)
    categories = list(dict.fromkeys(category)) if category is not None else list(grouped)
    if not categories:
        raise ValueError("no categories contain tasks for the requested selection")
    for name in categories:
        _safe_component(name, "category")
        if not grouped.get(name):
            raise ValueError(f"category {name!r} contains no tasks for the requested selection")
        for job in grouped[name]:
            sample_name(job.prompt, 0)

    expected = {(job.prompt_id, job.seed, model_id) for name in categories for job in grouped[name]}
    indexes = sorted((pairs_root / model_id).glob("shard-*/index.jsonl"))
    records = _index_records(indexes, {row["prompt_id"]: row for row in rows}, expected,
                             model_id, split, pilot_only, categories if category is not None else None)
    out = out.resolve()
    model_dir = out / model_id
    mappings = {}
    for name in categories:
        directory = model_dir / name
        samples = directory / "samples"
        for path in (model_dir, directory, samples):
            if path.is_symlink() or (path.exists() and not path.is_dir()):
                raise ValueError(f"expected a real staging directory: {path}")
        mapping = []
        links = {}
        # Each category retains prompt-major, seed-minor ordering from build_jobs.
        for question_id, job in enumerate(grouped[name]):
            index, location, row = records[(job.prompt_id, job.seed, model_id)]
            source = image_source(index, location, row)
            sample = samples / sample_name(job.prompt, question_id)
            if sample.is_symlink():
                if sample.resolve() != source:
                    raise ValueError(f"sample already exists with a different target: {sample}")
            elif sample.exists():
                raise ValueError(f"sample already exists and is not a symlink: {sample}")
            links[sample] = source
            mapping.append({"question_id": question_id, **{field: row[field] for field in PAIR_FIELDS},
                            "sample_path": str(sample)})
        if samples.exists():
            extras = set(samples.iterdir()) - links.keys()
            if extras:
                raise ValueError(f"unexpected existing sample: {min(extras)}")
        mappings[name] = (directory, mapping, links)

    destinations = [directory / filename for directory, _, _ in mappings.values()
                    for filename in ("mapping.jsonl", "stage_manifest.json")]
    sources = {source for _, _, links in mappings.values() for source in links.values()}
    _protect_inputs(destinations, [prompts, *indexes, *sources])
    summary = {"model_id": model_id, "split": split, "seeds": list(seeds), "pilot_only": pilot_only,
               "format": "t2icompbench", "categories": {}}
    for name, (directory, mapping, links) in mappings.items():
        (directory / "samples").mkdir(parents=True, exist_ok=True)
        for sample, source in links.items():
            if sample.is_symlink() and sample.resolve() == source:
                continue
            try:
                sample.symlink_to(source)
            except FileExistsError:
                if not sample.is_symlink() or sample.resolve() != source:
                    raise
        mapping_path = directory / "mapping.jsonl"
        _atomic_write(mapping_path, _jsonl(mapping))
        info = {"directory": str(directory), "count": len(mapping),
                "mapping_sha256": sha256_file(mapping_path)}
        manifest = {key: value for key, value in summary.items() if key != "categories"}
        _atomic_write(directory / "stage_manifest.json", _json({**manifest, "category": name, **info}) + "\n")
        summary["categories"][name] = info
    return summary


def _mapping_by_id(path: Path) -> dict:
    rows = {}
    for location, row in _read_jsonl(path):
        for field in MAPPING_FIELDS:
            if field not in row:
                raise ValueError(f"{location}: missing mapping field {field}")
            value = row[field]
            if field in ("question_id", "seed"):
                if type(value) is not int or value < 0:
                    raise ValueError(f"{location}: {field} must be a nonnegative integer")
            elif not isinstance(value, str) or not value.strip():
                raise ValueError(f"{location}: {field} must be a nonempty string")
        question_id = row["question_id"]
        if question_id in rows:
            raise ValueError(f"{location}: duplicate mapping question_id {question_id}")
        rows[question_id] = row
    if not rows or rows.keys() != set(range(len(rows))):
        raise ValueError(f"{path}: mapping must have question_id values continuous from 0 (and be nonempty)")
    return rows


def _scores_by_id(path: Path, mapping: dict) -> dict:
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if isinstance(data, dict):
        lists = [value for value in data.values() if isinstance(value, list)]
        if len(lists) != 1:
            raise ValueError(f"{path}: expected an object containing a single score list")
        data = lists[0]
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a score list")
    scores = {}
    for position, record in enumerate(data):
        location = f"{path}: score record {position}"
        if not isinstance(record, dict) or type(record.get("question_id")) is not int:
            raise ValueError(f"{location}: question_id must be an integer")
        question_id = record["question_id"]
        if question_id in scores:
            raise ValueError(f"{location}: duplicate score question_id {question_id}")
        if question_id not in mapping:
            raise ValueError(f"{location}: extra score question_id {question_id}")
        answer = record.get("answer")
        error = f"{location}: answer must be a finite number"
        if type(answer) not in (int, float, str):
            raise ValueError(error)
        # float() also accepts underscores, which are not part of decimal scores.
        if isinstance(answer, str) and "_" in answer:
            raise ValueError(error)
        try:
            score = float(answer)
        except (ValueError, OverflowError) as exc:
            raise ValueError(error) from exc
        if not math.isfinite(score):
            raise ValueError(error)
        scores[question_id] = (score, record)
    missing = mapping.keys() - scores.keys()
    if missing:
        raise ValueError(f"{path}: missing score question_id values {sorted(missing)}")
    return scores


def joined_scores(mapping_rows: dict, score_rows: dict, metric: str) -> tuple[list, list, dict]:
    """Join validated records in question order and aggregate by the original keys."""
    per_image = []
    seen = set()
    for qid in range(len(mapping_rows)):
        key = tuple(mapping_rows[qid][field] for field in ("prompt_id", "seed", "model_id"))
        if key in seen:
            raise ValueError(f"duplicate mapping pair key {key!r}")
        seen.add(key)
        score, record = score_rows[qid]
        for field in (*PAIR_FIELDS, "official_idx"):
            if field in record and field in mapping_rows[qid] and record[field] != mapping_rows[qid][field]:
                raise ValueError(f"score question_id {qid}: {field} mismatch")
        per_image.append(dict(mapping_rows[qid], metric=metric, score=score, raw_score=record))
    model_id = per_image[0]["model_id"]
    prompts = {}
    categories = {}
    for row in per_image:
        prompt_id = row["prompt_id"]
        metadata = {field: row[field] for field in PROMPT_FIELDS}
        prior, values = prompts.setdefault(prompt_id, (metadata, []))
        if prior != metadata:
            raise ValueError(f"inconsistent mapping metadata for prompt_id {prompt_id!r}")
        if row["model_id"] != model_id:
            raise ValueError("mapping must contain a single model_id")
        values.append(row["score"])
        categories.setdefault(row["category"], []).append(row["score"])

    # Keep manifest first-occurrence order even if its lines were reordered by the caller.
    prompt_order = dict.fromkeys(row["prompt_id"] for row in mapping_rows.values())
    per_prompt = [dict(prompts[pid][0], n_images=len(prompts[pid][1]), score=mean(prompts[pid][1]))
                  for pid in prompt_order]
    summary = {"metric": metric, "model_id": model_id, "n_images": len(per_image),
               "n_prompts": len(per_prompt), "mean_score": mean(row["score"] for row in per_image),
               "categories": {name: mean(values) for name, values in categories.items()}}
    return per_image, per_prompt, summary


def attach(*, mapping: Path, scores: Path, out: Path, metric: str) -> dict:
    """Join score records and write image, prompt and category aggregates."""
    mapping_rows = _mapping_by_id(mapping)
    per_image, per_prompt, summary = joined_scores(mapping_rows, _scores_by_id(scores, mapping_rows), metric)
    outputs = {out / "per_image.jsonl": _jsonl(per_image), out / "per_prompt.jsonl": _jsonl(per_prompt),
               out / "summary.json": _json(summary) + "\n"}
    _protect_inputs(outputs, (mapping, scores))
    out.mkdir(parents=True, exist_ok=True)
    for path, text in outputs.items():
        _atomic_write(path, text)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage_parser = commands.add_parser("stage", help="Stage per-category samples and mappings")
    for name in ("prompts", "pairs-root", "out"):
        stage_parser.add_argument(f"--{name}", type=Path, required=True)
    stage_parser.add_argument("--model-id", choices=MODELS, required=True)
    stage_parser.add_argument("--split", choices=SPLITS, required=True)
    stage_parser.add_argument("--seeds", type=int, nargs="+", required=True)
    stage_parser.add_argument("--pilot-only", action="store_true")
    stage_parser.add_argument("--category", action="append")
    attach_parser = commands.add_parser("attach", help="Attach benchmark scores to a mapping")
    for name in ("mapping", "scores", "out"):
        attach_parser.add_argument(f"--{name}", type=Path, required=True)
    attach_parser.add_argument("--metric", required=True)

    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "stage":
            summary = stage(**args)
            for name, info in summary["categories"].items():
                print(f"{name}: {info['directory']} ({info['count']} samples)")
        else:
            summary = attach(**args)
        print(_json(summary))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
