"""Stable jobs and resumable image indexes for the router pilot."""

import fcntl
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

from PIL import Image

SPLITS = ("train", "dev", "calib", "test")
PROMPT_FIELDS = ("prompt_id", "category", "prompt", "split")


class PairJob(NamedTuple):
    prompt_id: str
    seed: int
    category: str
    prompt: str
    split: str


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_object(line: str, location: str) -> dict:
    try:
        row = json.loads(line)
    except ValueError as exc:
        raise ValueError(f"{location}: invalid JSON: {exc}") from exc
    if not isinstance(row, dict):
        raise ValueError(f"{location}: expected a JSON object")
    return row


def read_prompt_jsonl(path: str | Path) -> list[dict]:
    """Read and validate the prompt manifest, preserving line order."""
    rows = []
    seen = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            location = f"{path}:{line_no}"
            row = _json_object(line, location)
            for field in PROMPT_FIELDS:
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{location}: {field} must be a nonempty string")
            if row["split"] not in SPLITS:
                raise ValueError(f"{location}: invalid split {row['split']!r}")
            if row["prompt_id"] in seen:
                raise ValueError(f"{location}: duplicate prompt_id {row['prompt_id']!r}")
            seen.add(row["prompt_id"])
            rows.append(row)
    return rows


def _check_shard(shard_id: int, num_shards: int) -> None:
    if type(shard_id) is not int or type(num_shards) is not int or not 0 <= shard_id < num_shards:
        raise ValueError("require 0 <= shard_id < num_shards with integer shard values")


def build_jobs(rows: Iterable[dict], split: str, seeds: Iterable[int], pilot_only: bool,
               shard_id: int, num_shards: int) -> list[PairJob]:
    """Build prompt-major, seed-minor jobs from validated prompt rows."""
    if split not in SPLITS:
        raise ValueError(f"invalid split {split!r}")
    _check_shard(shard_id, num_shards)
    seeds = tuple(seeds)
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("seeds must be a nonempty sequence of nonnegative integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not contain duplicates")
    jobs = [
        PairJob(row["prompt_id"], seed, row["category"], row["prompt"], row["split"])
        for row in rows
        if row["split"] == split and (not pilot_only or row.get("pilot") is True)
        for seed in seeds
    ]
    return jobs[shard_id::num_shards]


def _shard_dir(out: str | Path, model_id: str, shard_id: int, num_shards: int) -> Path:
    _check_shard(shard_id, num_shards)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", model_id):
        raise ValueError(f"unsafe model_id {model_id!r}")
    return Path(out).resolve() / model_id / f"shard-{shard_id:05d}-of-{num_shards:05d}"


def _expected_records(jobs: Iterable[PairJob], shard_dir: Path, model_id: str,
                      model_fingerprint: str, generation_config: dict) -> dict:
    # Snapshot the caller's config in the same JSON representation used by the index.
    generation_config = json.loads(json.dumps(generation_config, allow_nan=False))
    expected = {}
    for job in jobs:
        key = (job.prompt_id, job.seed, model_id)
        if key in expected:
            raise ValueError(f"duplicate job key {key!r}")
        stem = re.sub(r"[^A-Za-z0-9_-]", "_", job.prompt_id)[:48]
        digest = hashlib.sha256(job.prompt_id.encode("utf-8")).hexdigest()
        image_path = shard_dir / "images" / f"{stem}-{digest}-{job.seed}.png"
        expected[key] = {
            **job._asdict(),
            "model_id": model_id,
            "model_fingerprint": model_fingerprint,
            "generation_config": generation_config,
            "image_path": str(image_path),
            "status": "ok",
        }
    return expected


def _check_index(stream, index_path: Path, expected: dict) -> tuple[set, bool]:
    seen = set()
    needs_newline = False
    for line_no, line in enumerate(stream, 1):
        location = f"{index_path}:{line_no}"
        record = _json_object(line, location)
        prompt_id, seed, model_id = (record.get(k) for k in ("prompt_id", "seed", "model_id"))
        if not isinstance(prompt_id, str) or type(seed) is not int or not isinstance(model_id, str):
            raise ValueError(f"{location}: invalid pair key")
        key = (prompt_id, seed, model_id)
        if key in seen:
            raise ValueError(f"{location}: duplicate pair key {key!r}")
        seen.add(key)
        if key not in expected:
            raise ValueError(f"{location}: unexpected pair key {key!r}")
        for field, value in expected[key].items():
            actual = record.get(field)
            if field == "generation_config":
                # Compare JSON types too (Python considers True == 1 == 1.0).
                matches = json.dumps(actual, sort_keys=True) == json.dumps(value, sort_keys=True)
            else:
                matches = actual == value
            if not matches:
                raise ValueError(f"{location}: {field} mismatch for {key!r}")
        image_path = Path(record["image_path"])
        if not image_path.is_file():
            raise ValueError(f"{location}: missing image {image_path}")
        if sha256_file(image_path) != record.get("image_sha256"):
            raise ValueError(f"{location}: image SHA256 mismatch for {image_path}")
        needs_newline = not line.endswith("\n")
    return seen, needs_newline


def validate_pair_index(jobs: Iterable[PairJob], *, out: str | Path, model_id: str,
                        model_fingerprint: str, generation_config: dict, shard_id: int = 0,
                        num_shards: int = 1) -> int:
    """Validate exact job coverage, metadata and image contents. Return the record count."""
    shard_dir = _shard_dir(out, model_id, shard_id, num_shards)
    index_path = shard_dir / "index.jsonl"
    expected = _expected_records(jobs, shard_dir, model_id, model_fingerprint, generation_config)
    try:
        stream = index_path.open(encoding="utf-8")
    except FileNotFoundError as exc:
        if expected:
            raise ValueError(f"{index_path}: missing index for {len(expected)} jobs") from exc
        return 0
    with stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        seen, _ = _check_index(stream, index_path, expected)
    missing = expected.keys() - seen
    if missing:
        raise ValueError(f"{index_path}: missing {len(missing)} pairs, including {min(missing)!r}")
    return len(seen)


def _write_image(image: Image.Image, image_path: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=image_path.parent, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            with temp:
                image.save(temp, format="PNG")
            os.replace(temp_path, image_path)
        finally:
            temp_path.unlink(missing_ok=True)


def run_pair_shard(jobs: Iterable[PairJob], generate_one: Callable[[str, int], Image.Image], *,
                   out: str | Path, model_id: str, model_fingerprint: str, generation_config: dict,
                   shard_id: int = 0, num_shards: int = 1, record_timing: bool = False) -> tuple[int, int]:
    """Generate pending jobs and return (generated, skipped). One writer per index."""
    shard_dir = _shard_dir(out, model_id, shard_id, num_shards)
    index_path = shard_dir / "index.jsonl"
    expected = _expected_records(jobs, shard_dir, model_id, model_fingerprint, generation_config)
    shard_dir.mkdir(parents=True, exist_ok=True)
    with index_path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        seen, needs_newline = _check_index(stream, index_path, expected)
        generated = 0
        for key, record in expected.items():
            if key in seen:
                continue
            image_path = Path(record["image_path"])
            image_path.parent.mkdir(exist_ok=True)
            if record_timing:
                image, record["runtime"] = generate_one(record["prompt"], record["seed"],
                                                        prompt_id=record["prompt_id"])
            else:
                image = generate_one(record["prompt"], record["seed"])
            if not isinstance(image, Image.Image):
                raise TypeError(f"generate_one must return a PIL.Image.Image for {key!r}")
            _write_image(image, image_path)
            record["image_sha256"] = sha256_file(image_path)
            stream.write(("\n" if needs_newline else "") + json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            needs_newline = False
            generated += 1
    return generated, len(seen)
