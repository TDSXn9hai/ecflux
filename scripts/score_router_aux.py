"""Score indexed router images offline with the CLIP and HPSv2.1 scorers from evaluate.py.

python scripts/score_router_aux.py --pairs outputs/router_pairs_20261221 \
    --model-id edge --out outputs/router_20261225/aux_pilot
"""

import argparse
import hashlib
import io
import os
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.labels import finite_score, image_key  # noqa: E402
from scripts.score_router_pairs import (  # noqa: E402
    MODELS, PAIR_FIELDS, SPLITS, _atomic_write, _jsonl, _protect_inputs, _read_jsonl,
)


def indexed_images(pairs, model_id):
    images = []
    seen = set()
    identities = {}
    for index in sorted((pairs / model_id).glob("shard-*/index.jsonl")):
        for location, row in _read_jsonl(index):
            key = image_key(row, model_id, location)
            if key in seen:
                raise ValueError(f"{location}: duplicate pair key {key!r}")
            seen.add(key)
            for field in ("prompt", "category", "image_path", "image_sha256"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{location}: invalid {field} for {key!r}")
            if row.get("split") not in SPLITS:
                raise ValueError(f"{location}: invalid split for {key!r}")
            identity = row["prompt"], row["category"], row["split"]
            if identities.setdefault(row["prompt_id"], identity) != identity:
                raise ValueError(f"{location}: inconsistent prompt metadata for {key!r}")
            source = index.parent / row["image_path"]
            if not source.is_file():
                raise ValueError(f"{location}: missing image {source}")
            images.append((source, {field: row[field] for field in PAIR_FIELDS}))
    if not images:
        raise ValueError(f"no indexed images in {pairs / model_id}/shard-*/index.jsonl")
    return images


def load_rgb(source, row):
    # Decode the exact bytes whose hash we checked, including for symlinked inputs.
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"image SHA256 mismatch for {source}")
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def load_scorers(device, batch_size):
    os.environ.setdefault("HF_HOME", str(ROOT / "weights/hf_home"))
    os.environ.setdefault("TORCH_HOME", str(ROOT / "weights/torch_home"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from ecflux.metrics import ClipScorer, HPSv2Scorer

    return {"clip": ClipScorer(device=device),
            "hps": HPSv2Scorer(version="v2.1", device=device, batch_size=batch_size)}


def score(*, pairs: Path, model_id: str, out: Path, device="cuda", batch_size=16):
    if model_id not in MODELS or batch_size <= 0:
        raise ValueError("expected model_id edge or cloud and a positive batch_size")
    images = indexed_images(pairs, model_id)
    output = out / model_id / "per_image.jsonl"
    _protect_inputs([output], [source for source, _ in images])
    scorers = load_scorers(device, batch_size)
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        rgb = [load_rgb(source, row) for source, row in batch]
        prompts = [row["prompt"] for _, row in batch]
        for metric, scorer in scorers.items():
            values = scorer(rgb, prompts)
            if len(values) != len(batch):
                raise ValueError(f"{metric}: expected {len(batch)} scores, got {len(values)}")
            for (source, row), value in zip(batch, values):
                row[metric] = finite_score(value, f"{source}: {metric}")
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(output, _jsonl(row for _, row in images))
    return len(images)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--model-id", choices=MODELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    start = time.monotonic()
    count = score(**vars(args))
    summary = f"{args.model_id}: {count} images in {time.monotonic() - start:.2f}s"
    if args.device.startswith("cuda"):
        import torch

        summary += f", peak allocated {torch.cuda.max_memory_allocated(args.device) / 1024**3:.2f} GiB"
    print(f"{summary} -> {args.out / args.model_id / 'per_image.jsonl'}")


if __name__ == "__main__":
    main()
