"""Score one model/category from a development or test pair directory.

CUDA_VISIBLE_DEVICES=7 .venv/bin/python scripts/run_router_bench.py \
    --pairs RUN/development/pairs --prompts RUN/prompts.jsonl --out RUN/development/bench \
    --model-id edge --category complex --seeds 701 702 703 704

Repeat the command to verify and reuse completed components. Use a separate
output root for test. Only a verified task publishes per_image.jsonl.
"""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import _router_bench_eval as evaluator, score_router_pairs as bridge  # noqa: E402
from scripts.aggregate_router_complex_pilot import COMPONENT_FILES, complex_groups  # noqa: E402

DEVELOPMENT = ("train", "dev", "calib")
RESERVED = {"question_id", "sample_path", "metric", "score", "raw_score", "raw_components",
            "complex_group", "index_path"}


def _selection(pairs, prompts, model_id, category, seeds, directory):
    from ecflux.router.pairs import read_prompt_jsonl

    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    inventory = {r["prompt_id"]: r for r in read_prompt_jsonl(prompts)}
    records = {}
    seen = set()
    sources = set()
    protocol = None
    for index in sorted((pairs / model_id).glob("shard-*/index.jsonl")):
        for location, row in bridge._read_jsonl(index):
            pid, seed = row.get("prompt_id"), row.get("seed")
            if not isinstance(pid, str) or type(seed) is not int or row.get("model_id") != model_id:
                raise ValueError(f"{location}: invalid pair key or model_id")
            key = (pid, seed, model_id)
            if key in seen:
                raise ValueError(f"{location}: duplicate pair key {key!r}")
            seen.add(key)
            prompt = inventory.get(pid)
            if prompt is None:
                raise ValueError(f"{location}: unknown prompt_id {pid!r}")
            for field in ("category", "split", "prompt"):
                if row.get(field) != prompt[field]:
                    raise ValueError(f"{location}: {field} mismatch for {key!r}")
            sources.add("val" if prompt["split"] == "test" else "train")
            if prompt["category"] != category:
                continue
            if seed not in seeds or row.get("status", "ok") != "ok":
                raise ValueError(f"{location}: unexpected seed or failed generation for {key!r}")
            identity = json.dumps([row.get("model_fingerprint"), row.get("generation_config")],
                                  sort_keys=True, allow_nan=False)
            if protocol is not None and identity != protocol:
                raise ValueError(f"{location}: inconsistent model_fingerprint or generation_config")
            protocol = identity
            for field in prompt.keys() & row.keys():
                if row[field] != prompt[field]:
                    raise ValueError(f"{location}: {field} mismatch for {key!r}")
            if RESERVED.intersection(prompt) or RESERVED.intersection(row):
                raise ValueError(f"{location}: reserved scoring field in input for {key!r}")
            records[key] = (index, location, row)
    if len(sources) != 1:
        raise ValueError(f"{pairs / model_id}: empty index or mixed development and test splits")
    source = sources.pop()
    splits = ("test",) if source == "val" else DEVELOPMENT
    selected = [r for split in splits for r in inventory.values()
                if r["category"] == category and r["split"] == split]
    if not selected:
        raise ValueError(f"no prompts for {category} in {splits}")
    if any("official_idx" in r for r in selected):
        lines = (evaluator.DATA / f"{category}_{source}.txt").read_text(encoding="utf-8").splitlines()
        indices = set()
        for r in selected:
            idx = r.get("official_idx")
            if (type(idx) is not int or not 0 <= idx < len(lines) or idx in indices
                    or lines[idx].strip() != r["prompt"]):
                raise ValueError(f"{r['prompt_id']}: official_idx or {source} prompt mismatch")
            indices.add(idx)
        if source == "val":
            selected.sort(key=lambda r: r["official_idx"])

    mapping, links = {}, {}
    for prompt in selected:
        for seed in seeds:
            key = (prompt["prompt_id"], seed, model_id)
            if key not in records:
                raise ValueError(f"{pairs}: missing pair {key!r}")
            index, location, row = records[key]
            qid = len(mapping)
            sample = directory / "samples" / bridge.sample_name(prompt["prompt"], qid)
            links[sample] = bridge.image_source(index, location, row)
            mapping[qid] = dict({**prompt, **row}, question_id=qid, index_path=str(index),
                                sample_path=str(sample))
    return source, mapping, links


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ensure(path, text):
    """An existing file is reusable only when its contents still match exactly."""
    if path.is_symlink() or (path.exists() and path.read_bytes() != text.encode("utf-8")):
        raise ValueError(f"refusing to overwrite incompatible output: {path}")
    if not path.exists():
        bridge._atomic_write(path, text)


def _stage(directory, manifest, mapping_text, links):
    manifest_path = directory / "run_manifest.json"
    if not manifest_path.exists() and any(directory.iterdir()):
        raise ValueError(f"refusing to overwrite existing task without a run manifest: {directory}")
    _ensure(manifest_path, bridge._json(manifest) + "\n")
    _ensure(directory / "mapping.jsonl", mapping_text)
    samples = directory / "samples"
    for path in (samples, directory / "raw"):
        if path.is_symlink():
            raise ValueError(f"unexpected symlink: {path}")
        path.mkdir(exist_ok=True)
    extras = set(samples.iterdir()) - links.keys()
    if extras:
        raise ValueError(f"unexpected sample: {min(extras)}")
    for path, target in links.items():
        if path.is_symlink() and path.resolve() == target:
            continue
        if path.is_symlink() or path.exists():
            raise ValueError(f"sample collision: {path}")
        path.symlink_to(target)


def _component(directory, name, manifest, mapping, components, groups):
    from ecflux.router.pairs import sha256_file

    raw = directory / "raw"
    checkpoint = raw / f"{name}.json"
    if checkpoint.is_symlink():
        raise ValueError(f"unexpected symlink: {checkpoint}")
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        attempt = raw / saved["attempt"]
        if attempt.is_symlink() or attempt.resolve().parent != raw or not attempt.name.startswith(name + "-"):
            raise ValueError(f"invalid component directory: {attempt}")
        seconds = saved["seconds"]
    else:
        # A killed 3D process can leave an incomplete depth directory. Never
        # expose an earlier attempt to an official evaluator, even on retry.
        attempt = Path(tempfile.mkdtemp(dir=raw, prefix=name + "-"))
        if name == "complex":
            evaluator.prepare_complex(attempt, mapping, components, manifest["source"], manifest["seeds"])
        else:
            (attempt / "samples").symlink_to(directory / "samples", target_is_directory=True)
        print(f"Running {name} on {len(mapping)} images, log {attempt / 'eval.log'}", flush=True)
        start = time.monotonic()
        evaluator.execute(name, manifest["category"], attempt, manifest["seeds"])
        seconds = time.monotonic() - start
    scores, audit = evaluator.verify(name, attempt, mapping)
    components[name] = scores
    if name == "complex":
        evaluator.check_complex(groups, components)
    audit.update(attempt=attempt.name, seconds=seconds, mapping_sha256=manifest["mapping_sha256"],
                 result_sha256=sha256_file(audit["result_path"]),
                 summary_sha256=sha256_file(audit["summary_path"]))
    _ensure(checkpoint, bridge._json(audit) + "\n")
    return audit


def run(*, pairs: Path, prompts: Path, out: Path, model_id: str, category: str,
        seeds: list[int], dry_run=False) -> dict:
    if model_id not in bridge.MODELS or category not in evaluator.TASKS:
        raise ValueError("invalid model_id or category")
    pairs, prompts, out = pairs.resolve(), prompts.resolve(), out.resolve()
    directory = out / model_id / category
    if (directory.is_symlink() or directory.parent.is_symlink() or directory.is_relative_to(pairs)
            or pairs.is_relative_to(directory) or prompts.is_relative_to(directory)):
        raise ValueError(f"unsafe task directory or input overlap: {directory}")
    source, mapping, links = _selection(pairs, prompts, model_id, category, seeds, directory)
    if any(path.is_relative_to(directory) for path in links.values()):
        raise ValueError("task directory contains an input image")
    mapping_text = bridge._jsonl(mapping.values())
    groups = {}
    if category == "complex":
        groups = complex_groups(evaluator.DATA, source, {q: r["prompt"] for q, r in mapping.items()})
    names = evaluator.TASKS[category]
    manifest = dict(model_id=model_id, category=category, seeds=seeds, source=source,
                    split_counts=dict(Counter(r["split"] for r in mapping.values())),
                    n_images=len(mapping), n_prompts=len(mapping) // len(seeds),
                    mapping_sha256=_digest(mapping_text), components=list(names),
                    complex_group_counts=dict(Counter(groups.values())))
    if dry_run:
        return manifest
    manifest["evaluator_sha256"] = evaluator.fingerprints(names, source)
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _stage(directory, manifest, mapping_text, links)
        components = {}
        checks = {name: _component(directory, name, manifest, mapping, components, groups) for name in names}
        images, per_prompt, summary = bridge.joined_scores(mapping, components[names[-1]], "t2icompbench")
        if groups:
            for row in images:
                qid = row["question_id"]
                row["complex_group"] = groups[qid]
                row["raw_components"] = {name: components[name][qid][1] for name in COMPONENT_FILES}
        image_text = bridge._jsonl(images)
        summary.update(manifest, checks=checks, official_mean=checks[names[-1]]["official_mean"],
                       verified=True, per_image_sha256=_digest(image_text))
        _ensure(directory / "per_prompt.jsonl", bridge._jsonl(per_prompt))
        _ensure(directory / "summary.json", bridge._json(summary) + "\n")
        _ensure(directory / "per_image.jsonl", image_text)
        return summary
    finally:
        os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "prompts", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--model-id", choices=bridge.MODELS, required=True)
    parser.add_argument("--category", choices=evaluator.TASKS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Check task coverage and images on CPU only")
    args = parser.parse_args()
    try:
        print(bridge._json(run(**vars(args))))
    except (OSError, ValueError, RuntimeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
