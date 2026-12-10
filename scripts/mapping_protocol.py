"""Strict consumption checks for fit-only CKA layer mappings and frozen feature roles."""
import json
from pathlib import Path
from scripts.prepare_task1 import digest, sha_file


def validate_layers(layers):
    try:
        kinds, indices = zip(*(value.split(":") for value in layers))
        indices = tuple(int(i) for i in indices)
    except (ValueError, TypeError):
        raise ValueError("invalid layer names")
    if tuple(kinds) != ("double", "double", "single") or not 0 <= indices[0] < indices[1] < 8 or not 0 <= indices[2] < 24:
        raise ValueError("teacher layers must be monotonic Double0..7 and Single0..23")
    return list(layers)


def validate_feature_origin(root):
    cache = root / "alignment_features"
    manifest = json.loads((cache / "manifest.json").read_text())
    progress = json.loads((cache / "progress.json").read_text())
    data = json.loads((root / "data_manifest.json").read_text())
    if progress["status"] != "completed" or progress["count"] != 640 or manifest["source_hash"] != sha_file(root / "data_manifest.json"):
        raise ValueError("feature source identity mismatch")
    rows = manifest["diagnostics"]
    if len(rows) != 640 or digest(rows) != manifest["diagnostics_hash"] or digest(manifest["config"]) != manifest["config_hash"]:
        raise ValueError("feature content mismatch")
    index = 0
    for role, count in (("fit", 512), ("feature_val", 128)):
        source = root / f"data/{role}.jsonl"
        if sha_file(source) != data["files"][source.name]:
            raise ValueError("feature split source mismatch")
        original = [json.loads(line) for line in source.open()]
        if len(original) != count:
            raise ValueError("feature role count mismatch")
        for original_row in original:
            actual = rows[index]
            if actual["role"] != role or any(actual.get(k) != original_row[k] for k in ("image", "caption", "source", "image_sha256")):
                raise ValueError("feature roles relabeled or content changed")
            index += 1
    return manifest


def validated_mapping(path, root):
    if path.resolve() != (root / "layer_selection_M_v2/summary.json").resolve():
        raise ValueError("approved CKA mapping summary required")
    summary = json.loads(path.read_text())
    manifest = json.loads(path.with_name("manifest.json").read_text())
    if summary["status"] != "completed" or manifest["selection_role"] != "fit" or manifest["validation_role"] != "diagnostic":
        raise ValueError("mapping role/status mismatch")
    validate_feature_origin(root)
    code = Path(__file__).resolve().parents[1]
    repo = root.parent.parent
    required = [root / "alignment_features/manifest.json",
                repo / "weights/hf_models/ecflux/stage5_main_pruned/model.safetensors",
                repo / "weights/hf_models/ecflux/stage5_main_pruned/prune_spec.json",
                repo / "weights/FLUX.2-klein-base-9B/transformer/config.json"]
    required += list((repo / "weights/FLUX.2-klein-base-9B/transformer").glob("*.safetensors"))
    required += [root / f"alignment_features/{i:03d}.pt" for i in range(640)]
    required += [code / name for name in ("scripts/select_hidden_layers.py", "scripts/fit_hidden_alignment.py",
                  "ecflux/distill/layer_matching.py", "ecflux/hooks.py", "ecflux/flux_utils.py",
                  "ecflux/pruning/prune_ops.py", "scripts/mapping_protocol.py")]
    if set(manifest["sources"]) != {str(p.resolve()) for p in required}:
        raise ValueError("mapping source manifest missing or unexpected dependencies")
    for source, expected in manifest["sources"].items():
        if sha_file(Path(source)) != expected:
            raise ValueError("mapping source checksum mismatch")
    from ecflux.distill.layer_matching import select_monotonic_layers
    scores = summary["scores"]["fit"]
    expected = select_monotonic_layers([scores["double:3"], scores["double:4"]], scores["single:11"])
    if expected != summary["teacher_layers"]:
        raise ValueError("mapping not selected from recorded fit-only scores")
    return validate_layers(expected)
