"""Build paired training features in one pass, including valid token masks."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import torch
from _common import ROOT
from torch.utils.data import DataLoader, Subset

from ecflux.data import ImageTextDataset, build_train_data
from ecflux.utils import load_config


def save_batch(cpu, captions, indices, paths):
    if not all(torch.isfinite(x).all() for x in cpu.values()):
        raise ValueError(f"nonfinite cache near row {indices[0]}")
    for j, (caption, i) in enumerate(zip(captions, indices, strict=True)):
        path = paths[i]
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {k: x[j].clone() for k, x in cpu.items()}
        record.update(caption=caption, sample_index=i)
        tmp = path.with_suffix(".tmp")
        torch.save(record, tmp)
        os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="data/composition_followup/train_A.jsonl")
    p.add_argument("--out", default="data/cache/stage7_A")
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    assert 0 <= a.shard < a.shards
    cfg = load_config(str(Path(ROOT) / "configs/distill.yaml"))
    cfg["data"].update(mode="online", sources=[a.source], max_samples=a.limit)
    meta = Path(a.source)
    sha = hashlib.sha256(meta.read_bytes()).hexdigest()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "source.sha256"
    try:
        with marker.open("x") as f:
            f.write(sha)
    except FileExistsError:
        if marker.read_text() != sha:
            raise RuntimeError("cache source mismatch")
    data, encoder, collate = build_train_data(cfg, "cuda", torch.bfloat16, cfg["paths"]["teacher_pipeline"])
    assert isinstance(data, ImageTextDataset)
    paths = {i: out / f"{i//1000:05}" / f"{i:08}.pt" for i in range(a.shard, len(data), a.shards)}
    todo = [i for i, path in paths.items() if not path.exists()]
    loader = DataLoader(Subset(data, todo), batch_size=a.batch, num_workers=2, collate_fn=collate)
    done = 0
    print(f"shard={a.shard}/{a.shards}, source_sha256={sha}, pending={len(todo)}", flush=True)
    pending = deque()
    with ThreadPoolExecutor(max_workers=2) as writers:
        for batch in loader:
            features = encoder(batch)
            captions = batch["caption"]
            mask = encoder.tte.attention_mask(captions)
            if not torch.equal(mask, features["txt_mask"].cpu()):
                raise ValueError(f"teacher/student masks differ near row {todo[done]}")
            cpu = {k: x.cpu() for k, x in features.items() if torch.is_tensor(x)}
            indices = todo[done:done + len(captions)]
            pending.append(writers.submit(save_batch, cpu, captions, indices, paths))
            done += len(captions)
            if len(pending) >= 4:
                pending.popleft().result()
            if done % (a.batch * 20) == 0 or done == len(todo):
                print(f"encoded {done}/{len(todo)}", flush=True)
        for job in pending:
            job.result()
    assert all(path.exists() for path in paths.values())
    (out / f"shard-{a.shard}-of-{a.shards}.json").write_text(json.dumps(
        {"n": len(paths), "source_sha256": sha, "batch_size": a.batch, "source": a.source}))


if __name__ == "__main__":
    main()
