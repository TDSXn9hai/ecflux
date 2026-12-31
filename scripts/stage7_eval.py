"""Paired 512-pixel GenEval generation and scoring. Also score the structural set."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image

from stage7_train import ROOT, OUT, STOP, time
from stage7_disk import check_write
from stage7_images import CHECKPOINTS, read, write

sys.path.insert(0, str(ROOT))


def image_scores(rows, path):
    from scripts.score_router_aux import load_scorers
    scorers = load_scorers("cuda", 16)
    for i in range(0, len(rows), 16):
        batch = rows[i:i+16]
        images = []
        for row in batch:
            p = ROOT / row["image_path"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != row["image_sha256"]:
                raise ValueError(p)
            images.append(Image.open(p).convert("RGB"))
        for key, scorer in scorers.items():
            for row, score in zip(batch, scorer(images, [r["prompt"] for r in batch]), strict=True):
                row[key] = float(score)
    write(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def generate(name, dest, meta, n):
    from ecflux.generation import T2IGenerator
    pipe = f"weights/FLUX.2-klein-base-{'9B' if name == 'cloud' else '4B'}"
    ckpt = CHECKPOINTS.get(name)
    if name in {"prune_P", "prune_D", "prune_F", "prune_P31"}:
        folder = OUT / "pruning/full/s681_m4" / name.removeprefix("prune_")
        if not (folder / "complete.json").is_file():
            raise ValueError(f"incomplete pruning run {name}")
        ckpt = str(folder / "final")
    elif name not in CHECKPOINTS:
        ckpt = str(OUT / "train" / name / "final")
        assert (Path(ckpt).parent / "complete.json").is_file()
    gen = T2IGenerator(pipe, ckpt)
    for i in range(0, len(meta), 4):
        check_write(OUT)
        batch = meta[i:i+4]
        for offset, row in enumerate(batch):
            directory = dest / f"{i+offset:05d}"
            (directory / "samples").mkdir(parents=True, exist_ok=True)
            write(directory / "metadata.jsonl", json.dumps(row) + "\n")
        for j in range(n):
            if time.time() >= STOP:
                raise TimeoutError("generation cutoff")
            files = [dest / f"{i+k:05d}/samples/{j:04d}.png" for k in range(len(batch))]
            if all(path.exists() for path in files):
                continue
            images = gen([r["prompt"] for r in batch], seed=42+j, height=512, width=512,
                         steps=20, guidance_scale=4.0)
            for path, image in zip(files, images, strict=True):
                tmp = path.with_suffix(".tmp")
                image.save(tmp, format="PNG")
                tmp.replace(path)
        if i % 40 == 0:
            print(name, "generated", i+len(batch), "prompts", flush=True)


def score_geneval(dest, n):
    model_root = ROOT / "weights/benchmark_eval"
    home = OUT / "eval_home"
    (home / ".cache").mkdir(exist_ok=True, parents=True)
    cache = home / ".cache/clip"
    if not cache.exists():
        cache.symlink_to(ROOT / "weights/clip_cache", target_is_directory=True)
    res = dest / "results.jsonl"
    if not res.exists():
        tmp = dest / "results.tmp"
        subprocess.run([ROOT / ".venv-eval/bin/python", "evaluation/evaluate_images.py", dest,
                        "--outfile", tmp, "--model-path", model_root],
                       cwd=ROOT / "data/benchmarks/geneval", env=dict(os.environ, HOME=str(home)),
                       check=True, timeout=max(1, STOP-time.time()))
        tmp.replace(res)
    rows = read(res)
    expected = {(i, j) for i in range(553) for j in range(n)}
    actual = {(int(Path(r["filename"]).parents[1].name), int(Path(r["filename"]).stem)) for r in rows}
    if len(rows) != len(expected) or actual != expected:
        raise ValueError(f"GenEval rows not aligned: {len(rows)}")
    tags = sorted({r["tag"] for r in rows})
    assert len(tags) == 6
    from statistics import mean
    summary = {tag: mean(int(r["correct"]) for r in rows if r["tag"] == tag) for tag in tags}
    summary["macro"] = mean(summary.values())
    print(summary)
    write(dest / "scores.json", json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.chdir(ROOT)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4",
                      HF_HOME=str(ROOT / "weights/hf_home"), TORCH_HOME=str(ROOT / "weights/torch_home"),
                      TOKENIZERS_PARALLELISM="false")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--mode", choices=["geneval", "score", "generate", "structure", "holdout"], default="geneval")
    p.add_argument("--samples", type=int, default=4, choices=[1, 2, 4])
    a = p.parse_args()
    if a.mode == "structure":
        folder = OUT / "structure" / a.model
        image_scores(read(folder / "manifest.jsonl"), folder / "aux.jsonl")
    elif a.mode == "holdout":
        folder = OUT / "holdout" / a.model
        inputs = read(ROOT / "data/composition_followup/hps_holdout.jsonl")
        meta = [{"prompt": r["caption"]} for r in inputs]
        generate(a.model, folder, meta, 1)
        for i, r in enumerate(meta):
            path = folder / f"{i:05d}/samples/0000.png"
            r.update(prompt_id=f"holdout-{i:03}", seed=42, batch_index=i % 4,
                     image_path=str(path.relative_to(ROOT)),
                     image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        image_scores(meta, folder / "aux.jsonl")
    else:
        folder = OUT / f"geneval_{a.samples}" / a.model
        meta = read(ROOT / "data/benchmarks/geneval/prompts/evaluation_metadata.jsonl")
        assert len(meta) == 553
        if a.mode != "score":
            generate(a.model, folder, meta, a.samples)
        if a.mode != "generate":
            score_geneval(folder, a.samples)
