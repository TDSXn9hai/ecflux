"""Generate the teacher training pool once, with one predetermined seed per prompt."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from _common import ROOT
from ecflux.generation import T2IGenerator

OUT = Path(ROOT) / "outputs/stage7_20261228/synthetic"


def check(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int)
    p.add_argument("--shards", type=int, default=2)
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    prompts = [json.loads(s) for s in (OUT / "prompts.jsonl").read_text().splitlines()]
    assert len(prompts) == len({r["prompt_id"] for r in prompts}) == 1024
    gen = None
    if not args.merge:
        assert 0 <= args.shard < args.shards
        gen = T2IGenerator("weights/FLUX.2-klein-base-9B")
    records = []
    for i, r in enumerate(prompts):
        if not args.merge and i % args.shards != args.shard:
            continue
        path = OUT / f"teacher_{i:04d}.png"
        meta = path.with_suffix(".json")
        item = {**r, "caption": r["prompt"], "image": path.name}
        if path.exists() and meta.exists():
            assert json.loads(meta.read_text()) == dict(item, image_sha256=check(path))
        elif args.merge:
            raise FileNotFoundError(path)
        else:
            img = gen([r["prompt"]], seed=r["seed"], height=512, width=512, steps=20, guidance_scale=4.0)[0]
            assert any(hi > lo for lo, hi in img.getextrema())
            tmp = path.with_suffix(".tmp")
            img.save(tmp, format="PNG")
            os.replace(tmp, path)
            meta.write_text(json.dumps(dict(item, image_sha256=check(path)), ensure_ascii=False))
        records.append(json.loads(meta.read_text()))
        if len(records) % 20 == 0:
            print("completed", len(records), flush=True)
    if args.merge:
        assert len({r["image_sha256"] for r in records}) == 1024
        (OUT / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


if __name__ == "__main__":
    run()
