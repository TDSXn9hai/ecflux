"""Paired, restartable generation and validation for the structural integrity set."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/stage7_20261228/structure"
SOURCE = ROOT / "data/structure_20261228.jsonl"
SEEDS = (812, 813)
CHECKPOINTS = dict(base=None, pruned="outputs/stage5_apra/main/pruned",
                   full="outputs/stage5_apra/main_long/final", cloud=None)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(data)
    os.replace(tmp, path)


def prompts():
    rows = read(SOURCE)
    counts = Counter((r["category"], r["difficulty"]) for r in rows)
    expected = {(cat, lev): 20 for cat in ("people", "objects", "scenes") for lev in ("standard", "hard")}
    assert counts == expected, counts
    assert len({r["prompt"].casefold().strip() for r in rows}) == len(rows)
    assert {r["prompt_id"] for r in rows} == {f"{cat}-{i:03}" for cat, _ in expected for i in range(1, 41)}
    return rows


def jobs(rows, model):
    for prompt in rows:
        for seed in SEEDS:
            dest = OUT / model / f"{prompt['prompt_id']}_{seed}.png"
            yield dest, dict(prompt, model=model, seed=seed, image_path=str(dest.relative_to(ROOT)))


def generate(model, ckpt, reconcile=False):
    import sys
    sys.path.insert(0, str(ROOT))
    from scripts.stage7_disk import check_write
    import torch
    from ecflux.generation import T2IGenerator
    rows = prompts()
    pipe = f"weights/FLUX.2-klein-base-{'9B' if model == 'cloud' else '4B'}"
    folder = OUT / model
    folder.mkdir(exist_ok=True, parents=True)
    run = dict(model=model, transformer=ckpt, pipeline=pipe, steps=20, cfg=4.0, seeds=SEEDS,
               side=512, batch=1, dtype="bf16", prompts_sha256=digest(SOURCE))
    config = folder / "settings.json"
    raw = json.dumps(run, sort_keys=True, indent=2)
    if config.exists() and config.read_text() != raw:
        original = json.loads(config.read_text())
        target = json.loads(raw)
        old_sha = original["prompts_sha256"]
        if not reconcile or dict(original, prompts_sha256=target["prompts_sha256"]) != target:
            raise ValueError(f"{folder} has different settings")
        archive = OUT.parent / "superseded" / old_sha / model
        archive.mkdir(parents=True, exist_ok=True)
        write(archive / "settings.json", config.read_text())
        for path, row in jobs(rows, model):
            previous = path.with_suffix(".json")
            if previous.exists() and json.loads(previous.read_text()) != dict(row, image_sha256=digest(path)):
                print("superseded", path.name)
                path.rename(archive / path.name)
                previous.rename(archive / previous.name)
    write(config, raw)
    gen = T2IGenerator(pipe, ckpt, device="cuda", dtype=torch.bfloat16, max_sequence_length=512)
    for i, (path, row) in enumerate(jobs(rows, model), 1):
        check_write(OUT)
        result = path.with_suffix(".json")
        if result.exists() and path.exists() and json.loads(result.read_text()) == dict(row, image_sha256=digest(path)):
            continue
        image = gen([row["prompt"]], seed=row["seed"], height=512, width=512, steps=20, guidance_scale=4.0)[0]
        tmp = path.with_suffix(".tmp")
        image.save(tmp, format="PNG")
        os.replace(tmp, path)
        write(result, json.dumps(dict(row, image_sha256=digest(path)), ensure_ascii=False))
        if i % 10 == 0:
            print(f"{model} {i}/{len(rows)*len(SEEDS)}", flush=True)
    validate([model], folder / "manifest.jsonl")


def validate(models, output):
    rows, records = prompts(), []
    for model in models:
        settings = json.loads((OUT / model / "settings.json").read_text())
        assert settings["prompts_sha256"] == digest(SOURCE)
        for path, row in jobs(rows, model):
            record = json.loads(path.with_suffix(".json").read_text())
            assert record == dict(row, image_sha256=digest(path)), path
            with Image.open(path) as image:
                assert image.size == (512, 512) and image.mode == "RGB"
                assert any(high > low for low, high in image.getextrema()), path
            records.append(record)
    assert len({r["image_sha256"] for r in records}) == len(records), "duplicate images"
    write(output, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    print(f"verified {len(records)} images, {output}, sha256={digest(output)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model")
    parser.add_argument("--checkpoint")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--reconcile", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.audit:
        validate(list(CHECKPOINTS), OUT / "manifest.jsonl")
    else:
        if args.model in CHECKPOINTS:
            assert args.checkpoint is None
            args.checkpoint = CHECKPOINTS[args.model]
        elif not args.checkpoint or not args.model or not args.model.replace("_", "").isalnum():
            parser.error("use a known model or provide a name and --checkpoint")
        generate(args.model, args.checkpoint, args.reconcile)
