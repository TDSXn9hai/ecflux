"""Run the 64-prompt classic GenEval supplement after the composition pilot audit."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
from statistics import fmean
import subprocess
import sys
from tempfile import NamedTemporaryFile


CODE = Path(__file__).resolve().parents[1]
GENEVAL = Path("data/benchmarks/geneval")
SOURCE = GENEVAL / "prompts/evaluation_metadata.jsonl"
SOURCE_SHA256 = "5c48e0813e812e3c373fa5c8ed07a8f0a483be30272b4427b0559c8048e67c13"
CLIP_SHA256 = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
DETECTOR = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth"
TAGS = ("counting", "position", "two_object", "color_attr")
PER_TAG, PROTOCOL_SEED = 16, 2026121104
TRAIN_SEEDS = (451, 452)
GENERATION = {
    "format": "geneval", "batch_size": 4, "n_per_prompt": 4, "seed": 29101,
    "height": 512, "width": 512, "steps": 20, "guidance_scale": 4.0,
    "device": "cuda", "dtype": "bf16", "max_sequence_length": 512,
}
CPU_THREADS = 4
DEFAULT_DEADLINE = "2026-12-13T22:00Z"
SCOPE = (
    "Independent composition-pilot supplement using upstream GenEval scoring on a 64-prompt "
    "slice. The slice covers four of the six tags in the 553-prompt classic benchmark."
)
METRIC = "Category scores are fractions of correct images across all four draws. Macro averages the four category scores equally."
DELTA_METRIC = "C−B pairs the same prompt index and draw within each training seed. The descriptive C−B weights seeds 451 and 452 equally."


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object at {path} line {number}")
        rows.append(row)
    return rows


def write_atomic(path, data):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen input differs at {path}")
    else:
        write_atomic(path, data)
    return sha256(data)


def prepare(repo, out):
    raw = (repo / SOURCE).read_bytes()
    source_hash = sha256(raw)
    if source_hash != SOURCE_SHA256:
        raise ValueError(f"Classic GenEval source checksum mismatch at {repo / SOURCE}")
    lines = raw.splitlines(keepends=True)
    prompts = [json.loads(line) for line in lines]

    def rank(index):
        key = json.dumps([index, PROTOCOL_SEED, source_hash], separators=(",", ":"))
        return sha256(key.encode("utf-8")), index

    selected = []
    for tag in TAGS:
        candidates = [index for index, row in enumerate(prompts) if row["tag"] == tag]
        if len(candidates) < PER_TAG:
            raise ValueError(f"Expected at least {PER_TAG} prompts for {tag} in {SOURCE}")
        selected.extend(sorted(candidates, key=rank)[:PER_TAG])
    selected.sort()
    indices = [{"idx": idx, "source_index": source, "tag": prompts[source]["tag"]}
               for idx, source in enumerate(selected)]
    protocol_hash = freeze(out / "prompt_protocol.json", json_bytes({
        "source": str(SOURCE), "source_sha256": source_hash, "protocol_seed": PROTOCOL_SEED,
        "ranking": "Within each tag, sort ascending by SHA256 of UTF-8 compact JSON "
                   "[zero_based_source_index,protocol_seed,source_sha256], breaking ties by source index.",
        "output_order": "Ascending original source index",
        "tags": list(TAGS), "prompts_per_tag": PER_TAG,
        "selected_indices_sha256": freeze(out / "selected_indices.json", json_bytes(indices)),
        "prompts_sha256": freeze(out / "prompts.jsonl", b"".join(lines[index] for index in selected)),
    }))
    return [prompts[index] for index in selected], protocol_hash


def remaining(deadline):
    seconds = (deadline - datetime.now(timezone.utc)).total_seconds()
    if seconds <= 0:
        raise TimeoutError(f"GenEval supplement reached its deadline {deadline.isoformat()}")
    return seconds


def run_child(command, log, env, deadline):
    print(f"Running child with log at {log}", flush=True)
    with log.open("a", encoding="utf-8") as stream:
        timeout = remaining(deadline)
        process = subprocess.Popen(command, cwd=CODE, env=env, stdout=stream, stderr=stream,
                                   start_new_session=True)
        try:
            status = process.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired) as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise RuntimeError(f"GenEval child interrupted; see {log} ({exc})") from exc
    if status:
        raise RuntimeError(f"GenEval child exited with status {status}; see {log}")


def indexed_images(images, prompts):
    index = images / "index.jsonl"
    draws = GENERATION["n_per_prompt"]
    expected = {(idx, k): images / f"{idx:05d}" / "samples" / f"{k:04d}.png"
                for idx in range(len(prompts)) for k in range(draws)}
    try:
        found = {}
        for row in jsonl(index):
            idx, k = row["idx"], row["k"]
            key = (idx, k)
            if (type(idx) is not int or type(k) is not int or key not in expected or key in found
                    or row["prompt"] != prompts[idx]["prompt"] or row["path"] != str(expected[key])):
                raise ValueError(f"Invalid or duplicate index row {row}")
            found[key] = expected[key]
        if found.keys() != expected.keys():
            raise ValueError(f"Expected {len(expected)} unique image IDs, found {len(found)}")
        prompt_dirs = {folder for folder in images.iterdir() if folder.name.isdigit() and folder.is_dir()}
        if prompt_dirs != {path.parent.parent for path in expected.values()}:
            raise ValueError("Numeric prompt directories differ from the index")
        for idx, metadata in enumerate(prompts):
            folder = images / f"{idx:05d}"
            paths = {expected[idx, k] for k in range(draws)}
            if (jsonl(folder / "metadata.jsonl") != [metadata]
                    or set((folder / "samples").iterdir()) != paths):
                raise ValueError(f"Metadata or sample paths differ at {folder}")
            for path in paths:
                if path.resolve() != path or not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Missing, aliased or empty image {path}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Incomplete or incompatible generation at {images}. Review existing files and "
                         f"{images.parent / 'generate.log'}. {exc}") from exc
    return expected


def scored_images(scores, images, prompts):
    by_path = {str(path): key for key, path in images.items()}
    found = {}
    try:
        for row in jsonl(scores):
            key = by_path[row["filename"]]
            metadata = prompts[key[0]]
            if (key in found or type(row["correct"]) is not bool
                    or row["tag"] != metadata["tag"] or row["prompt"] != metadata["prompt"]
                    or json.loads(row["metadata"]) != metadata):
                raise ValueError(f"Invalid or duplicate score for {row['filename']}")
            found[key] = row["correct"]
        if found.keys() != images.keys():
            raise ValueError(f"Expected {len(images)} scored image IDs, found {len(found)}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Incomplete or incompatible scores at {scores}. Review existing files and "
                         f"{scores.parent / 'score.log'}. {exc}") from exc
    return found


def metrics(values, prompts):
    categories = {tag: fmean(value for (idx, _), value in values.items() if prompts[idx]["tag"] == tag)
                  for tag in TAGS}
    return {"macro": fmean(categories.values()), "categories": categories}


def evaluate(repo, root, out, audit, audit_hash, prompts, prompt_hash, deadline):
    assets = root / "geneval-assets"
    scorer = assets / "run_cpu.py"
    # The CPU wrapper resolves its upstream checkout from its own file location.
    evaluator = scorer.resolve(strict=True).parents[3] / GENEVAL / "evaluation"
    cpu_python = CODE / ".venv-composition-geneval/bin/python"
    pipeline = repo / "weights/FLUX.2-klein-base-4B"
    generator = CODE / "scripts/generate.py"
    if not cpu_python.is_file() or not pipeline.is_dir():
        raise FileNotFoundError(f"Need the existing CPU Python at {cpu_python} and pipeline at {pipeline}")
    if hash_file(assets / "clip/ViT-L-14.pt") != CLIP_SHA256:
        raise ValueError(f"OpenAI CLIP checksum mismatch in the local cache at {assets / 'clip'}")
    scoring = {
        "python": str(cpu_python), "cpu_threads": CPU_THREADS, "cuda_visible_devices": "",
        "wrapper_sha256": hash_file(scorer), "evaluator_sha256": hash_file(evaluator / "evaluate_images.py"),
        "object_names_sha256": hash_file(evaluator / "object_names.txt"),
        "clip_sha256": CLIP_SHA256, "detector_sha256": hash_file(assets / DETECTOR),
    }
    students = {}
    for seed in TRAIN_SEEDS:
        for arm in ("B", "C"):
            remaining(deadline)
            key = f"{arm}/{seed}"
            final = root / "runs" / arm / f"seed_{seed}" / "training/final"
            checkpoint = final / "model.safetensors"
            digest = audit["runs"][key]["sha256"]
            if hash_file(checkpoint) != digest:
                raise ValueError(f"Checkpoint checksum disagrees with audit.json for {key} at {checkpoint}")
            students[key] = {"checkpoint": str(checkpoint), "checkpoint_sha256": digest,
                             "prune_spec_sha256": hash_file(final / "prune_spec.json")}
    remaining(deadline)
    protocol_path = out / "protocol.json"
    if not protocol_path.exists() and (out / "runs").exists():
        raise ValueError(f"Existing runs under {out} require their frozen protocol.json")
    protocol_hash = freeze(protocol_path, json_bytes({
        "schema_version": 1, "scope": SCOPE, "prompt_protocol_sha256": prompt_hash,
        "audit_sha256": audit_hash, "students": students, "pipeline": str(pipeline),
        "generator_sha256": hash_file(generator), "generation": GENERATION, "scoring": scoring,
    }))

    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    cpu_env = dict(env, CUDA_VISIBLE_DEVICES="", MPLCONFIGDIR=str(out / "matplotlib"))
    for var in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        cpu_env[var] = str(CPU_THREADS)
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))[:CPU_THREADS]))
    cpu_command = ["taskset", "-c", cpus, str(cpu_python), "-B", str(scorer)]

    indexes = {}
    for key, student in students.items():
        remaining(deadline)
        arm, seed = key.split("/")
        run = out / "runs" / arm / f"seed_{seed}"
        images = run / "images"
        if not images.exists():
            run.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, str(generator), "--pipeline", str(pipeline), "--transformer",
                       str(Path(student["checkpoint"]).parent), "--prompts", str(out / "prompts.jsonl"),
                       "--out", str(images)]
            for option, value in GENERATION.items():
                command.extend((f"--{option}", str(value)))
            run_child(command, run / "generate.log", env, deadline)
        indexes[key] = images, indexed_images(images, prompts)

    unique_paths = {path for _, index in indexes.values() for path in index.values()}
    total = len(students) * len(prompts) * GENERATION["n_per_prompt"]
    if len(unique_paths) != total:
        raise ValueError(f"Expected {total} unique image paths across students, found {len(unique_paths)}")

    absolute, outcomes = {}, {}
    for key, (images, index) in indexes.items():
        remaining(deadline)
        run = images.parent
        scores = run / "scores.jsonl"
        score_inputs = run / "score_inputs.json"
        if scores.exists() and not score_inputs.is_file():
            raise ValueError(f"Existing scores at {scores} require their frozen score_inputs.json")
        index_hash = hash_file(images / "index.jsonl")
        score_inputs_hash = freeze(score_inputs, json_bytes({
            "protocol_sha256": protocol_hash, "index_sha256": index_hash,
            "image_set_sha256": sha256(json_bytes([hash_file(index[pair]) for pair in sorted(index)])),
        }))
        if not scores.exists():
            run_child([*cpu_command, str(images), "--outfile", str(scores)], run / "score.log", cpu_env, deadline)
        outcomes[key] = scored_images(scores, index, prompts)
        absolute[key] = {
            "checkpoint_sha256": students[key]["checkpoint_sha256"],
            "index_sha256": index_hash, "score_inputs_sha256": score_inputs_hash,
            "scores_sha256": hash_file(scores), **metrics(outcomes[key], prompts),
        }

    paired = {}
    for seed in TRAIN_SEEDS:
        b_key, c_key = f"B/{seed}", f"C/{seed}"
        b, c = outcomes[b_key], outcomes[c_key]
        paired[str(seed)] = {"B": b_key, "C": c_key, "matched_images": len(b),
                             "delta_C_minus_B": metrics({key: c[key] - b[key] for key in b}, prompts)}
    deltas = [value["delta_C_minus_B"] for value in paired.values()]
    result = {
        "schema_version": 1, "status": "complete", "scope": SCOPE, "metric": METRIC, "delta_metric": DELTA_METRIC,
        "protocol_sha256": protocol_hash,
        "coverage": {"prompts": len(prompts), "prompts_per_tag": PER_TAG, "students": len(students),
                     "draws_per_prompt": GENERATION["n_per_prompt"], "images_per_student": total // len(students),
                     "images_total": total},
        "runs": absolute, "paired_by_training_seed": paired,
        "descriptive_delta_C_minus_B": {
            "macro": fmean(delta["macro"] for delta in deltas),
            "categories": {tag: fmean(delta["categories"][tag] for delta in deltas) for tag in TAGS},
        },
    }
    remaining(deadline)
    notes = (
        f"# Composition pilot GenEval supplement\n\n{SCOPE}\n\n{METRIC}\n\n{DELTA_METRIC}\n\n"
        f"The SHA-256 of `protocol.json` is `{protocol_hash}`. `results.json` records the trained "
        "checkpoint hashes verified against `audit.json`, alongside the input, index and score hashes.\n"
    )
    write_atomic(out / "NOTES.md", notes.encode("utf-8"))
    write_atomic(out / "results.json", json_bytes(result))
    print(f"Wrote {out / 'results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True, help="repository with benchmark and pipeline assets")
    parser.add_argument("--root", type=Path, required=True, help="composition pilot OUTPUT directory")
    parser.add_argument("--prepare-only", action="store_true", help="write the frozen prompt slice without running children")
    parser.add_argument("--deadline", default=DEFAULT_DEADLINE,
                        help=f"supplement deadline as ISO 8601 with timezone (default {DEFAULT_DEADLINE})")
    args = parser.parse_args()
    repo, root = args.repo_root.resolve(), args.root.resolve()
    out = root / "geneval"
    try:
        deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
        if deadline.tzinfo is None:
            raise ValueError("--deadline requires a timezone")
        if not args.prepare_only:
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
                raise ValueError("GenEval requires CUDA_VISIBLE_DEVICES=4 after the core pilot finishes")
            remaining(deadline)
            audit_data = (root / "audit.json").read_bytes()
            audit = json.loads(audit_data)
            if not isinstance(audit, dict) or audit.get("status") != "verified":
                raise ValueError(f"The core pilot audit must have status verified at {root / 'audit.json'}")

        out.mkdir(parents=True, exist_ok=True)
        directory = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another supplement invocation holds the lock at {out}") from exc
            prompts, prompt_hash = prepare(repo, out)
            if args.prepare_only:
                print(f"Prepared {len(prompts)} prompts in {out}")
            else:
                evaluate(repo, root, out, audit, sha256(audit_data), prompts, prompt_hash, deadline)
        finally:
            os.close(directory)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"GenEval supplement failed. {exc}\n")


if __name__ == "__main__":
    main()
