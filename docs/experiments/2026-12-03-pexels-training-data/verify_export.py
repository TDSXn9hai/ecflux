"""Read-only independent acceptance of the exported Pexels dataset."""
import hashlib
import json
from pathlib import Path
from PIL import Image

root = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/data/pexels_aes")
meta = json.loads((root / "metadata.json").read_text())

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

subsets = {}
for name, expected in meta["index_hashes"].items():
    assert digest(root / name) == expected, f"index hash mismatch {name}"
    with (root / name).open() as stream:
        subsets[name] = [json.loads(line) for line in stream]
all_rows = subsets["index.jsonl"]
train = subsets["index_train.jsonl"]
calib = subsets["index_calibration.jsonl"]
assert (len(all_rows), len(train), len(calib)) == (150000, 149000, 1000)
identity = lambda rows: {(r["shard"], r["offset"], r["image_sha256"]) for r in rows}
assert len(identity(all_rows)) == 150000
assert not identity(train) & identity(calib)
assert identity(train) | identity(calib) == identity(all_rows)
assert len({r["pixel_sha256"] for r in all_rows}) == 150000
assert len(meta["shard_validation"]) == 128
assert sum(r["records"] for r in meta["shard_validation"].values()) == 1000000
assert sum(r["invalid"] for r in meta["shard_validation"].values()) == 0
for index, row in enumerate(all_rows, 1):
    path = root / row["image"]
    assert path.resolve().is_relative_to(root.resolve())
    assert digest(path) == row["image_sha256"], f"image hash mismatch {path}"
    assert row["caption"].strip()
    with Image.open(path) as image:
        assert image.size == (512, 512) and image.mode == "RGB"
        image.load()
        assert hashlib.sha256(image.tobytes()).hexdigest() == row["pixel_sha256"]
    if index % 25000 == 0:
        print(f"verified_images={index}/150000", flush=True)
scores = [r["aesthetic"] for r in all_rows]
print(json.dumps({"status": "PASS", "selected": len(all_rows), "train": len(train),
                  "calibration": len(calib), "unique_pixel_hashes": 150000,
                  "shards": 128, "scored_candidates": 1000000,
                  "aesthetic_min": min(scores), "aesthetic_max": max(scores),
                  "duplicate_candidates_removed": meta["selection"]["duplicates"],
                  "heldout_candidates_removed": meta["selection"]["heldout"],
                  "old_source_caption_matches": meta["exclusion_coverage"]["old_source_caption_matches"]},
                 ensure_ascii=False), flush=True)
