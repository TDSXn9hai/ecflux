"""Verify exact shard coverage and report measured generation costs for a formal batch."""

import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ecflux.router.pairs import build_jobs, read_prompt_jsonl, sha256_file, validate_pair_index  # noqa: E402


def audit(root, split, side):
    batch = root / split
    inventory = root / "data_v3/prompts.jsonl"
    meta = json.loads((batch / f"generation_{side}.json").read_text())
    if meta["input_sha256"] != sha256_file(inventory):
        raise ValueError("Inventory changed during generation")
    rows = read_prompt_jsonl(inventory)
    splits = ("test",) if split == "test" else ("train", "dev", "calib")
    jobs = [job for s in splits for job in build_jobs(rows, s, meta["seeds"], False, 0, 1)]
    directory = batch / "pairs"
    shards = meta["shards"]
    paths = sorted((directory / side).glob("shard-*/index.jsonl"))
    if len(paths) != shards or len(jobs) != meta["expected"]:
        raise ValueError(f"Incorrect shard count or requested coverage for {side}")
    first = json.loads(paths[0].open().readline())
    config = first["generation_config"]
    fingerprint = first["model_fingerprint"]
    if split == "test":
        dev = json.loads((root / "development" / f"audit_{side}.json").read_text())
        if dev["model_fingerprint"] != fingerprint or dev["generation_config"] != config:
            raise ValueError("Test protocol differs from development")
    new, reused, indexes = [], 0, {}
    for i, path in enumerate(paths):
        validate_pair_index(jobs[i::shards], out=directory, model_id=side, model_fingerprint=fingerprint,
                            generation_config=config, shard_id=i, num_shards=shards)
        indexes[str(path.relative_to(batch))] = sha256_file(path)
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                with Image.open(row["image_path"]) as image:
                    if image.size != (config["width"], config["height"]) or image.format != "PNG":
                        raise ValueError(row["image_path"])
                    image.verify()
                timing = row["runtime"]
                if "reused_from" in timing:
                    if sha256_file(timing["reused_from"]) != row["image_sha256"]:
                        raise ValueError(f"Reused PNG differs from pilot: {row['prompt_id']}")
                    reused += 1
                else:
                    new.append(timing)
    warm = [r["seconds"] for r in new if not r["cold"]]
    report = dict(side=side, split=split, generation_config=config, model_fingerprint=fingerprint,
                  n=len(jobs), new=len(new), reused=reused, input_sha256=meta["input_sha256"],
                  observed_gpus=sorted({r["gpu"] for r in new}), index_sha256=indexes,
                  peak_allocated_bytes=max((r["peak_allocated_bytes"] for r in new), default=0),
                  peak_reserved_bytes=max((r["peak_reserved_bytes"] for r in new), default=0),
                  load_seconds=sum(r["load_s"] for r in new),
                  generation_seconds=sum(r["seconds"] for r in new),
                  warm_mean_s=mean(warm) if warm else None, warm_median_s=median(warm) if warm else None)
    dest = batch / f"audit_{side}.json"
    data = json.dumps(report, indent=2, allow_nan=False)
    dest.write_text(data + "\n")
    print(data)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "test"), required=True)
    parser.add_argument("--model-id", choices=("edge", "cloud"), required=True)
    args = parser.parse_args()
    audit(args.out, args.split, args.model_id)
