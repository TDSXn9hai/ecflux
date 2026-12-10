"""Independent read-only verification of actual frozen teacher experiment splits."""
import hashlib
import itertools
import json
from pathlib import Path
import sys
sys.path.insert(0, "/root/paddlejob/workspace/env_run/ecflux/ecflux_distill_worktree")
from ecflux.distill.stochastic import StochasticPlan
from scripts.prepare_teacher_alignment import sha, normalized

repo = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_repo")
root = repo / "outputs/teacher_align_20261207"
manifest = json.loads((root / "data_manifest.json").read_text())
for name, digest in manifest["files"].items():
    assert sha(root / "data" / name) == digest
load = lambda p: [json.loads(line) for line in p.open()]
splits = {name: load(root / f"data/{name}.jsonl") for name in ("train", "fit", "feature_val", "confirmation")}
for a, b in itertools.combinations(splits.values(), 2):
    assert not {r["image_sha256"] for r in a} & {r["image_sha256"] for r in b}
    assert not {normalized(r["caption"]) for r in a} & {normalized(r["caption"]) for r in b}
source = load(repo / "data/pexels_aes/index_train.jsonl")
seen = set()
for seed in (42, 43):
    plan = StochasticPlan(seed, len(source), 64, 1, 2)
    for step in range(800):
        for micro in range(64):
            seen.update(plan.batch_indices(step, micro))
diagpath = repo / "outputs/task1_20261204/prepared_verified/manifest.json"
diag = {r["image_sha256"] for r in json.loads(diagpath.read_text())["diagnostics"]}
seen.update(i for i, r in enumerate(source) if r["image_sha256"] in diag)
seen_hashes = {source[i]["image_sha256"] for i in seen}
for name in ("fit", "feature_val", "confirmation"):
    assert not seen_hashes & {r["image_sha256"] for r in splits[name]}
    for row in splits[name]:
        assert Path(row["image"]).is_absolute()
        assert sha(Path(row["image"])) == row["image_sha256"]
assert hashlib.sha256(json.dumps(sorted(seen)).encode()).hexdigest() == manifest["old_seen_index_set_sha256"]
composition = load(root / "data/composition_confirmation.jsonl")
old = {normalized(r["prompt"]) for name in ("selection", "confirmation")
       for r in load(repo / f"outputs/task1_20261204/composition_calibration/{name}.jsonl")}
assert len(composition) == len({r["id"] for r in composition}) == len({normalized(r["prompt"]) for r in composition}) == 128
assert not {normalized(r["prompt"]) for r in composition} & old
assert not {normalized(r["prompt"]) for r in composition} & {normalized(r["caption"]) for r in source}
assert all(sum(r["category"] == cat for r in composition) == 32
           for cat in ("counting", "position", "attribute_binding", "multi_object"))
print("PASS actual image/caption split intersections, old-seen replay, heldout PNG checksums, composition 4x32 and no old prompt overlap")
