"""Generate one model's images for a resumable pilot or formal router shard."""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.pairs import SPLITS, build_jobs, read_prompt_jsonl, run_pair_shard, sha256_file  # noqa: E402

RECEIPT = ROOT / "weights" / "router-models-receipt.json"
DEFAULT_EDGE_TRANSFORMER = ROOT / "outputs" / "stage5_apra" / "main_long" / "final"
DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def _receipt_component(receipt: dict, key: str, directory: Path, required_file: str) -> dict:
    entry = receipt.get(key)
    if not isinstance(entry, dict) or not isinstance(entry.get("files"), dict):
        raise ValueError(f"{RECEIPT}: missing {key}.files for {directory}")
    revision = entry.get("revision")
    if not isinstance(revision, str) or not revision:
        raise ValueError(f"{RECEIPT}: missing {key}.revision")
    try:
        prefix = directory.relative_to(RECEIPT.parent.resolve()).as_posix() + "/"
    except ValueError as exc:
        raise ValueError(f"{RECEIPT}: {directory} is outside the receipt's weights directory") from exc
    files = entry["files"]
    if prefix + required_file not in files:
        raise ValueError(f"{RECEIPT}: missing {key}.files[{prefix + required_file!r}] for {directory}")
    hashes = {}
    for name, metadata in files.items():
        if not name.startswith(prefix):
            continue
        digest = metadata.get("sha256") if isinstance(metadata, dict) else None
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"{RECEIPT}: invalid SHA256 for {key}.files[{name!r}]")
        local_file = RECEIPT.parent / name
        if not local_file.is_file():
            raise ValueError(f"{RECEIPT}: listed model file is missing: {local_file}")
        if "size" in metadata and local_file.stat().st_size != metadata["size"]:
            raise ValueError(f"{RECEIPT}: size mismatch for listed model file {local_file}")
        digest = digest.lower()
        if sha256_file(local_file) != digest:
            raise ValueError(f"{RECEIPT}: SHA256 mismatch for listed model file {local_file}")
        hashes[name] = digest
    return {"revision": revision, "files": hashes}


def model_fingerprint(model_id: str, pipeline: Path, transformer: Path | None, generation_config: dict) -> str:
    """Hash receipt-backed model identities, local edge metadata and generation configuration."""
    with RECEIPT.open(encoding="utf-8") as stream:
        receipt = json.load(stream)
    if not isinstance(receipt, dict):
        raise ValueError(f"{RECEIPT}: expected a JSON object")
    payload = {"model_id": model_id, "generation_config": generation_config}
    if model_id == "edge":
        payload["pipeline"] = _receipt_component(receipt, "4b", pipeline, "model_index.json")
        payload["transformer"] = _receipt_component(receipt, "stage5", transformer, "model.safetensors")
        payload["edge_metadata"] = {
            name: sha256_file(transformer / name)
            for name in ("prune_spec.json", "run_config.json")
            if (transformer / name).exists()
        }
    else:
        payload["pipeline"] = _receipt_component(receipt, "9b", pipeline, "model_index.json")
        if transformer is not None and transformer != pipeline:
            payload["transformer"] = _receipt_component(receipt, "9b", transformer, "config.json")
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-id", choices=("edge", "cloud"), required=True)
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--transformer", type=Path, help="默认 edge 使用 Stage 5 final，cloud 使用管线内的 DiT")
    parser.add_argument("--split", choices=(*SPLITS, "development"), default="train")
    parser.add_argument("--reuse-pilot", type=Path, help="Read verified matching pilot images from this pair root")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in ("steps", "height", "width", "max_sequence_length"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not math.isfinite(args.guidance_scale) or args.guidance_scale < 0:
        parser.error("--guidance-scale must be finite and nonnegative")
    return parser, args


def pilot_sources(root, jobs, model, fingerprint, config):
    """Only reuse fully identified candidates, even if prompt text occurs multiple times."""
    expected = {(j.prompt_id, j.seed): j for j in jobs}
    sources = {}
    for index in sorted((root / model).glob("shard-*/index.jsonl")):
        with index.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["prompt_id"], row["seed"])
                if key not in expected:
                    continue
                job = expected[key]
                required = dict(job._asdict(), model_id=model, model_fingerprint=fingerprint,
                                generation_config=config, status="ok")
                if key in sources or any(row.get(k) != v for k, v in required.items()):
                    raise ValueError(f"{index}: duplicate or incompatible pilot image {key}")
                path = Path(row["image_path"])
                if sha256_file(path) != row["image_sha256"]:
                    raise ValueError(f"{path}: invalid pilot checksum")
                sources[key] = path
    return sources


def main() -> None:
    parser, args = _parse_args()
    pipeline = args.pipeline.resolve()
    transformer = args.transformer
    if transformer is None and args.model_id == "edge":
        transformer = DEFAULT_EDGE_TRANSFORMER
    if transformer is not None:
        transformer = transformer.resolve()
    sampling = {name: getattr(args, name) for name in ("height", "width", "steps", "guidance_scale")}
    generation_config = {
        **sampling,
        "device": args.device,
        "dtype": args.dtype,
        "max_sequence_length": args.max_sequence_length,
    }
    try:
        rows = read_prompt_jsonl(args.prompts)
        splits = ("train", "dev", "calib") if args.split == "development" else (args.split,)
        jobs = [job for split in splits for job in build_jobs(rows, split, args.seeds, args.pilot_only, 0, 1)]
        if not 0 <= args.shard_id < args.num_shards:
            raise ValueError("require 0 <= shard_id < num_shards")
        jobs = jobs[args.shard_id::args.num_shards]
        fingerprint = model_fingerprint(args.model_id, pipeline, transformer, generation_config)
        sources = (pilot_sources(args.reuse_pilot, jobs, args.model_id, fingerprint, generation_config)
                   if args.reuse_pilot else {})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if args.dry_run:
        print(json.dumps({
            "job_count": len(jobs),
            "model_fingerprint": fingerprint,
            "first_job": jobs[0]._asdict() if jobs else None,
            "last_job": jobs[-1]._asdict() if jobs else None,
        }, ensure_ascii=False))
        return

    generator = None

    def generate_one(prompt: str, seed: int, *, prompt_id: str):
        nonlocal generator
        key = prompt_id, seed
        if key in sources:
            from PIL import Image
            with Image.open(sources[key]) as image:
                if image.size != (args.width, args.height):
                    raise ValueError(f"pilot size mismatch for {key}")
                return image.copy(), {"reused_from": str(sources[key])}
        import torch
        cold = generator is None
        start = time.perf_counter()
        if generator is None:
            from ecflux.generation import T2IGenerator

            generator = T2IGenerator(
                str(pipeline), str(transformer) if transformer is not None else None,
                device=args.device, dtype=getattr(torch, DTYPES[args.dtype]),
                max_sequence_length=args.max_sequence_length,
            )
        loaded = time.perf_counter()
        image = generator([prompt], seed=seed, **sampling)[0]
        timing = {"seconds": time.perf_counter() - loaded, "cold": cold,
                  "load_s": loaded - start if cold else 0.0, "gpu": os.getenv("CUDA_VISIBLE_DEVICES")}
        if args.device.startswith("cuda"):
            timing["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            timing["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        return image, timing

    generated, skipped = run_pair_shard(
        jobs, generate_one, out=args.out, model_id=args.model_id, model_fingerprint=fingerprint,
        generation_config=generation_config, shard_id=args.shard_id, num_shards=args.num_shards, record_timing=True,
    )
    print(f"{args.model_id} shard {args.shard_id}/{args.num_shards}: generated={generated}, skipped={skipped}")


if __name__ == "__main__":
    main()
