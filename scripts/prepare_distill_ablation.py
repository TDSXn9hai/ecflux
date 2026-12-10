"""准备本地五目标消融清单；不下载、不加载模型、不启动训练。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path


def forbidden(path):
    excluded = {"val_prompts", "test_prompts", "val_meta", "test_meta",
                "val_reference_images", "coco30k_images"}
    return any(part.lower().split(".")[0] in excluded
               for candidate in (path.absolute(), path.resolve())
               for part in candidate.parts)


def check_file(path, blockers):
    try:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError("missing, nonregular or empty file")
        with path.open("rb") as handle:
            handle.read(1)
        return {"path": str(path), "size_bytes": path.stat().st_size}
    except (OSError, ValueError) as exc:
        blockers.append(f"{path}: {exc}")
        return {"path": str(path), "size_bytes": None}


def check_json(path, blockers):
    info = check_file(path, blockers)
    try:
        raw = path.read_bytes()
        info["sha256"] = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        if not isinstance(data, dict) or not data:
            raise ValueError("expected nonempty JSON object")
        return info, data
    except (OSError, ValueError, UnicodeError) as exc:
        blockers.append(f"{path}: invalid JSON: {exc}")
        return info, {}


def check_weight_file(path, blockers):
    info = check_file(path, blockers)
    if info["size_bytes"] is None:
        return info
    try:
        if path.suffix != ".safetensors":
            raise ValueError("only safetensors can be verified without deserializing model tensors")
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            if not keys:
                raise ValueError("no tensors")
            info["tensor_keys"] = keys
            for key in keys:
                handle.get_slice(key).get_shape()
        info["format_verified"] = True
    except Exception as exc:
        blockers.append(f"{path}: weight format unverified: {exc}")
        info["format_verified"] = False
    return info


def check_weights(directory, blockers):
    names = ("model.safetensors", "diffusion_pytorch_model.safetensors",
             "pytorch_model.bin", "diffusion_pytorch_model.bin")
    for name in names:
        index = directory / (name + ".index.json")
        if not os.path.lexists(index):
            continue
        info, data = check_json(index, blockers)
        mapping = data.get("weight_map")
        files = []
        if not isinstance(mapping, dict) or not mapping:
            blockers.append(f"{index}: missing nonempty weight_map")
        else:
            shards = set()
            for shard in mapping.values():
                if not isinstance(shard, str) or not shard.strip():
                    blockers.append(f"{index}: invalid shard name {shard!r}")
                else:
                    shards.add(shard)
            for shard in sorted(shards):
                path = directory / shard
                if not path.resolve().is_relative_to(directory.resolve()):
                    blockers.append(f"{index}: shard escapes component: {shard}")
                else:
                    entry = check_weight_file(path, blockers)
                    files.append(entry)
                    expected = {key for key, target in mapping.items() if target == shard}
                    if set(entry.get("tensor_keys", [])) != expected:
                        blockers.append(f"{index}: tensor keys assigned to shard {shard} do not match")
            actual = {key for entry in files for key in entry.get("tensor_keys", [])}
            if actual != set(mapping):
                blockers.append(f"{index}: tensor keys do not match weight_map")
        return {"index": info, "files": files}
    for name in names:
        if os.path.lexists(directory / name):
            return {"files": [check_weight_file(directory / name, blockers)]}
    blockers.append(f"{directory}: missing actual model weights")
    return {"files": []}


def heldout_images(index, blockers):
    """Conservatively exclude known originals as well as copied validation images."""
    roots = {Path(__file__).resolve().parents[1] / "data", index.parent}
    excluded, sources = set(), []
    for root in sorted(roots):
        for name in ("val_meta.jsonl", "test_meta.jsonl", "coco30k_meta.jsonl"):
            path = root / name
            if not path.is_file():
                continue
            digest = hashlib.sha256()
            try:
                with path.open("rb") as stream:
                    for line in stream:
                        digest.update(line)
                        record = json.loads(line)
                        if not isinstance(record, dict):
                            raise ValueError("held-out record must be an object")
                        for key in ("image", "file", "coco_file"):
                            value = record.get(key)
                            if isinstance(value, str) and value:
                                excluded.add(Path(value).name)
                sources.append({"path": str(path), "sha256": digest.hexdigest()})
            except (OSError, ValueError) as exc:
                blockers.append(f"{path}: cannot verify held-out identity: {exc}")
    return excluded, sources


def check_training(index, blockers, excluded_images=None):
    info = {"path": str(index), "record_count": 0, "valid_record_count": 0,
            "sha256": None, "provenance": "caller-supplied train split; independence unverified"}
    if forbidden(index):
        blockers.append(f"{index}: forbidden validation/test source; not read")
        return info
    if index.suffix.lower() != ".jsonl":
        blockers.append(f"{index}: training index must be a real JSONL file")
        return info
    digest = hashlib.sha256()
    excluded_images = excluded_images or set()
    try:
        with index.open("rb") as handle:
            for number, raw in enumerate(handle, 1):
                digest.update(raw)
                info["record_count"] += 1
                before = len(blockers)
                try:
                    record = json.loads(raw)
                    if not isinstance(record, dict):
                        raise ValueError("expected JSON object")
                    caption, image = record.get("caption"), record.get("image")
                    if not isinstance(caption, str) or not caption.strip():
                        blockers.append(f"{index}:{number}: empty/invalid caption")
                    if not isinstance(image, str) or not image.strip():
                        blockers.append(f"{index}:{number}: empty/invalid image path")
                    else:
                        path = Path(image)
                        path = path if path.is_absolute() else index.parent / path
                        if path.name in excluded_images or path.resolve().name in excluded_images:
                            blockers.append(f"{index}:{number}: known held-out image {path}")
                        elif forbidden(path):
                            blockers.append(f"{index}:{number}: forbidden image source {path}")
                        else:
                            file_info = check_file(path, blockers)
                            if file_info["size_bytes"] is not None:
                                try:
                                    from PIL import Image
                                    with Image.open(path) as image_file:
                                        image_file.verify()
                                except Exception as exc:
                                    blockers.append(f"{index}:{number}: invalid image: {exc}")
                except (ValueError, UnicodeError) as exc:
                    blockers.append(f"{index}:{number}: invalid record: {exc}")
                info["valid_record_count"] += int(len(blockers) == before)
        info["sha256"] = digest.hexdigest()
        if not info["record_count"]:
            blockers.append(f"{index}: empty training index")
    except OSError as exc:
        blockers.append(f"{index}: cannot read training index: {exc}")
    return info


def build_manifest(*, train_index, student, teacher, output_root, seeds,
                   steps, batch_size, lambda_hid, lambda_attn):
    if any(type(v) is not int or v <= 0 for v in (steps, batch_size)):
        raise ValueError("steps and batch_size must be positive integers")
    seeds = list(seeds)
    if len(seeds) < 2 or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("at least two distinct nonnegative training seeds are required")
    for value in (lambda_hid, lambda_attn):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("loss weights must be finite and nonnegative")
    index, student, teacher, root = (
        Path(p).expanduser().absolute() for p in (train_index, student, teacher, output_root)
    )
    blockers = []
    excluded, heldout_sources = heldout_images(index, blockers)
    training = check_training(index, blockers, excluded)
    training["heldout_sources"] = heldout_sources
    training["known_excluded_basenames"] = len(excluded)
    spec, _ = check_json(student / "prune_spec.json", blockers)
    student_info = {"prune_spec": spec, "weights": check_weight_file(student / "model.safetensors", blockers),
                    "provenance": "original PruneOnly required; initialization provenance unverified"}
    teacher_info = {}
    for component in ("transformer", "text_encoder", "vae"):
        directory = teacher / component
        config, _ = check_json(directory / "config.json", blockers)
        teacher_info[component] = {"config": config, "weights": check_weights(directory, blockers)}
    tokenizer = teacher / "tokenizer"
    config, _ = check_json(tokenizer / "tokenizer_config.json", blockers)
    names = ("tokenizer.json",) if (tokenizer / "tokenizer.json").is_file() else ("vocab.json", "merges.txt")
    teacher_info["tokenizer"] = {"config": config, "files": [check_file(tokenizer / n, blockers) for n in names]}
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True, trust_remote_code=False)
        teacher_info["tokenizer"]["format_verified"] = True
    except Exception as exc:
        blockers.append(f"{tokenizer}: tokenizer format unverified: {exc}")
        teacher_info["tokenizer"]["format_verified"] = False
    runs = []
    for name, hid, attn in (("vel_only", False, False), ("vel_hid", True, False),
                            ("vel_attn", False, True), ("full", True, True), ("gt_rf", False, False)):
        for seed in seeds:
            out = root / name / f"seed_{seed}"
            if os.path.lexists(out):
                blockers.append(f"{out}: existing run path; resume/overwrite forbidden")
            for parent in (root, out.parent):
                if os.path.lexists(parent) and not parent.is_dir():
                    blockers.append(f"{parent}: output parent is not a directory")
            gt = name == "gt_rf"
            runs.append({"name": name, "seed": seed, "steps": steps, "batch_size": batch_size,
                         "total_samples": steps * batch_size, "out": str(out),
                         "student": str(student), "teacher": str(teacher), "train_index": str(index),
                         "distill": {"use_vel": not gt, "use_hid": hid, "use_attn": attn,
                                     "lambda_vel": 0.0 if gt else 1.0, "lambda_gt": 1.0 if gt else 0.0,
                                     "lambda_hid": float(lambda_hid) if hid else 0.0,
                                     "lambda_attn": float(lambda_attn) if attn else 0.0}})
    resource_blockers = list(dict.fromkeys(blockers))
    reasons = {"calibration": "real-training gradient calibration and candidate freezing incomplete",
               "quality": "independent split/protocol and composition/preference quality gate incomplete",
               "capacity": "free GPU memory, step time and equal-budget capacity gate incomplete; not probed",
               "student_pipeline": "4B text encoder/VAE pipeline and runtime config still need separate validation"}
    return {"status": "blocked" if resource_blockers else "prepared", "launch_allowed": False,
            "blockers": resource_blockers + [f"{k}: {v}" for k, v in reasons.items()],
            "resource_blockers": resource_blockers, "training_data": training,
            "student": student_info, "teacher": teacher_info, "runs": runs,
            "weights": {"lambda_hid": float(lambda_hid), "lambda_attn": float(lambda_attn),
                        "status": "recorded_candidates_not_selected"},
            "gates": {k: {"completed": False, "reason": v} for k, v in reasons.items()},
            "check_scope": "local file preflight only; no model load, scientific certification or launch"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train-index", "student", "teacher", "output-root", "out"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    for name in ("steps", "batch-size"):
        parser.add_argument(f"--{name}", type=int, required=True)
    for name in ("lambda-hid", "lambda-attn"):
        parser.add_argument(f"--{name}", type=float, required=True)
    args = vars(parser.parse_args(argv))
    out = Path(args.pop("out")).expanduser().absolute()
    try:
        manifest = build_manifest(**args)
        # Parent must already exist; creation of run directories is not preparation.
        with out.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{manifest['status']}: {len(manifest['runs'])} planned runs; launch_allowed=False -> {out}")


if __name__ == "__main__":
    main()
