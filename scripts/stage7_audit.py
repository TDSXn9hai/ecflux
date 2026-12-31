"""Validate completed stage 7 runs and their paired evaluation records."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re

from safetensors import safe_open

from stage7_images import read, write
from stage7_train import ROOT, OUT, ARMS, PRUNED_STUDENTS


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def shapes(path):
    with safe_open(path, framework="pt", device="cpu") as f:
        return {key: f.get_slice(key).get_shape() for key in f.keys()}


def check_training(path, reference, with_hash):
    meta = json.loads((path / "complete.json").read_text())
    config = json.loads((path / "run_config.json").read_text())["config"]
    weights = path / "final/model.safetensors"
    arm, seed, steps = path.name.rsplit("_", 2)
    assert arm.removesuffix("_mix") in ARMS
    assert int(seed[1:]) == config["seed"] and int(steps) == config["train"]["max_steps"]
    assert config["train"]["paired_order"] and config["train"]["global_batch_size"] == 64
    assert config["distill"]["robust"] is False
    assert arm.endswith("_mix") == (config["data"].get("fixed_mix_seed") == 20261228)
    assert f"step={int(steps)-1} " in meta["last_step"]
    assert not re.search(r"=(?:[-+]?inf|nan)\b", meta["last_step"], re.I)
    base_arm = arm.removesuffix("_mix")
    if base_arm in PRUNED_STUDENTS:
        source = PRUNED_STUDENTS[base_arm]
        assert Path(config["student"]) == source
        protocol = json.loads((path / "protocol.json").read_text())
        assert checksum(source / "prune_spec.json") == protocol["spec_sha256"]
        if with_hash:
            assert checksum(source / "model.safetensors") == protocol["source_sha256"]
        reference = shapes(source / "model.safetensors")
    else:
        assert config["student"] == "outputs/stage5_apra/main/pruned"
    assert shapes(weights) == reference
    if with_hash:
        assert checksum(weights) == meta["sha256"]
    rows = read(path / "grad_diagnostics.jsonl")
    expected = config["distill"]["grad_diagnostics"]["steps"]
    assert set(r["step"] for r in rows) == set(expected)
    for row in rows:
        for k, w in row["weights"].items():
            if w:
                assert row["status"][k] == "ok", (row["step"], k, row["status"][k])
                assert math.isfinite(row["norm"][k]) and row["norm"][k] > 0
    return dict(diagnostics=len(rows), sha256=meta["sha256"], hash_rechecked=with_hash,
                max_step=int(steps), seed=config["seed"])


def check_geneval(path, samples, metadata):
    vals = read(path / "results.jsonl")
    seen = set()
    for r in vals:
        p = Path(r["filename"])
        key = i, j = int(p.parents[1].name), int(p.stem)
        assert (path / f"{i:05}/samples/{j:04}.png").resolve() == p.resolve()
        assert p.stat().st_size > 0 and key not in seen
        assert r["tag"] == metadata[i]["tag"] and r["prompt"] == metadata[i]["prompt"]
        assert json.loads(r["metadata"]) == metadata[i]
        assert r["correct"] in (0, 1)
        seen.add(key)
    assert seen == {(i, j) for i in range(len(metadata)) for j in range(samples)}
    summary = json.loads((path / "scores.json").read_text())
    tags = Counter(r["tag"] for r in vals)
    assert len(tags) == 6
    for tag, n in tags.items():
        actual = sum(int(r["correct"]) for r in vals if r["tag"] == tag) / n
        assert abs(summary[tag] - actual) < 1e-10
    assert abs(sum(summary[t] for t in tags)/len(tags) - summary["macro"]) < 1e-10
    return {"records": len(vals), "tags": tags, "sha256": checksum(path / "results.jsonl")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hash", action="store_true")
    a = p.parse_args()
    os.chdir(ROOT)
    data = {"train": {}, "geneval": {}, "holdout": {}}
    metadata = read(Path("data/benchmarks/geneval/prompts/evaluation_metadata.jsonl"))
    reference = shapes(Path("outputs/stage5_apra/main/pruned/model.safetensors"))
    for mark in sorted(OUT.glob("train/*/complete.json")):
        data["train"][mark.parent.name] = check_training(mark.parent, reference, a.hash)
    for mark in sorted(OUT.glob("geneval_*/*/scores.json")):
        samples = int(mark.parents[1].name.split("_")[1])
        data["geneval"][str(mark.parent.relative_to(OUT))] = check_geneval(mark.parent, samples, metadata)
    holdout = read(Path("data/composition_followup/hps_holdout.jsonl"))
    for mark in sorted(OUT.glob("holdout/*/aux.jsonl")):
        vals = read(mark)
        for i, (r, original) in enumerate(zip(vals, holdout, strict=True)):
            assert r["prompt_id"] == f"holdout-{i:03}" and r["prompt"] == original["caption"]
            assert r["seed"] == 42 and r["batch_index"] == i % 4
            assert all(math.isfinite(r[k]) for k in ("clip", "hps"))
            assert Path(r["image_path"]).resolve() == (mark.parent / f"{i:05}/samples/0000.png").resolve()
            assert checksum(Path(r["image_path"])) == r["image_sha256"]
        data["holdout"][mark.parent.name] = {"n": len(vals), "sha256": checksum(mark)}
    write(OUT / ("audit_hash.json" if a.hash else "audit.json"), json.dumps(data, indent=2))
    print("passed", {k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    main()
