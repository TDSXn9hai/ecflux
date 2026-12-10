"""Encode frozen fit512 + feature-val128; 640 is sample count, not resolution."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import prepare_task1 as task


def build_manifest(fit_rows, val_rows, base_config, source_hash):
    if (len(fit_rows), len(val_rows)) != (512, 128):
        raise ValueError("expected fit512/feature_val128")
    if base_config.get("resolution") != 512 or base_config.get("max_length") != 512:
        raise ValueError("original 512 tensor configuration required")
    rows, captions = [], set()
    for role, subset in (("fit", fit_rows), ("feature_val", val_rows)):
        for row in subset:
            if any(not isinstance(row.get(k), str) or not row[k] for k in ("image", "caption", "source", "image_sha256")):
                raise ValueError("missing feature source fields")
            caption = " ".join(row["caption"].casefold().split())
            if caption in captions:
                raise ValueError("fit/validation caption overlap")
            captions.add(caption)
            rows.append(dict(copy.deepcopy(row), role=role))
    task.unique(rows)
    config = dict(copy.deepcopy(base_config), feature_roles={"fit": 512, "feature_val": 128}, version=2)
    return {"diagnostics": rows, "diagnostics_hash": task.digest(rows), "config": config,
            "config_hash": task.digest(config), "source_hash": source_hash, "counts": {"diagnostics": 640}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    root, out = args.root, args.out
    if not root.is_absolute() or not out.is_absolute() or out != root / "alignment_features" or out.is_symlink():
        raise ValueError("approved root/alignment_features output required")
    source = root / "data_manifest.json"
    data = json.loads(source.read_text())
    old = root.parent / "task1_20261204/prepared_verified/manifest.json"
    if task.sha_file(old) != data["diagnostics_manifest_sha256"]:
        raise ValueError("original manifest checksum mismatch")
    base = json.loads(old.read_text())
    if task.digest(base["config"]) != base["config_hash"] or task.digest(base["diagnostics"]) != base["diagnostics_hash"]:
        raise ValueError("original manifest content mismatch")
    for group in ("model_configs", "dependency_hashes"):
        for path, expected in base["config"][group].items():
            if task.sha_file(path) != expected:
                raise ValueError("encoding dependency checksum mismatch")
    if task.sha_file(Path(task.__file__)) != base["config"]["code"]:
        raise ValueError("encoding implementation changed")
    subsets = []
    for role in ("fit", "feature_val"):
        path = root / f"data/{role}.jsonl"
        if task.sha_file(path) != data["files"][path.name]:
            raise ValueError("feature source checksum mismatch")
        subsets.append(task.read_rows(path))
    manifest = build_manifest(*subsets, base["config"], task.sha_file(source))
    identity = out / "manifest.json"
    if out.exists():
        if not identity.is_file() or json.loads(identity.read_text()) != manifest:
            raise ValueError("unowned existing feature output")
    else:
        out.mkdir()
        with identity.open("x") as stream:
            json.dump(manifest, stream, indent=2)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    task.encode_existing(SimpleNamespace(out=out, device=args.device, batch_size=4), manifest)
    import torch
    for i, row in enumerate(manifest["diagnostics"]):
        path = out / f"{i:03d}.pt"
        if task.sha_file(path) != path.with_suffix(".pt.sha256").read_text().strip():
            raise ValueError("feature cache checksum mismatch")
        sample = torch.load(path, map_location="cpu", weights_only=True)
        task.validate_sample(sample)
        if sample["role"] != row["role"] or sample["config_hash"] != manifest["config_hash"]:
            raise ValueError("feature role/config mismatch")
    with (out / "progress.json").open("w") as stream:
        json.dump({"status": "completed", "count": 640, "source_hash": manifest["source_hash"]}, stream)


if __name__ == "__main__":
    main()
