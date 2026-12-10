"""Task1 local-only real batches; --no-encode selects, --encode-existing encodes."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def image_key(row):
    return row.get("image_sha256") or hashlib.sha256(row["image"].encode()).hexdigest()

def unique(rows):
    if len({image_key(r) for r in rows}) != len(rows) or len({r["image"] for r in rows}) != len(rows):
        raise ValueError("duplicate image identity/path")

def pick_diagnostics(rows, lengths, per_stratum=16):
    if len(rows) != len(lengths) or per_stratum < 1:
        raise ValueError("invalid lengths or stratum count")
    unique(rows)
    order = sorted(range(len(rows)), key=lambda i: (lengths[i], image_key(rows[i])))
    selected = []
    for s, label in enumerate(("short", "medium", "long")):
        group = order[s * len(rows) // 3:(s + 1) * len(rows) // 3]
        if len(group) < per_stratum:
            raise ValueError("insufficient stratum")
        for i in sorted(group, key=lambda i: image_key(rows[i]))[:per_stratum]:
            selected.append(dict(rows[i], length_stratum=label, valid_token_length=lengths[i]))
    return selected

def partition_calibration(rows, n_selection=400):
    if not 0 < n_selection < len(rows):
        raise ValueError("selection count out of bounds")
    unique(rows)
    ordered = [dict(r) for r in sorted(rows, key=image_key)]
    return ordered[:n_selection], ordered[n_selection:]

def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [{k: r[k] for k in ("image", "caption", "source", "image_sha256")}
                for r in (json.loads(line) for line in stream)]


def validate_sample(sample):
    import torch
    for key, shape in (("latents", (128, 32, 32)), ("prompt_embeds", (512, 7680)),
                       ("teacher_prompt_embeds", (512, 12288)), ("txt_mask", (512,)),
                       ("teacher_txt_mask", (512,))):
        tensor = sample.get(key)
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != shape or not torch.isfinite(tensor).all():
            raise ValueError(f"invalid sample tensor {key}")
    for key in ("txt_mask", "teacher_txt_mask"):
        mask = sample[key]
        if not ((mask == 0) | (mask == 1)).all() or mask.sum() == 0:
            raise ValueError(f"invalid effective text mask {key}")

def encode_existing(args, manifest):
    import fcntl
    import numpy as np
    import torch
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ecflux.flux_utils import TextEncoder, load_vae, encode_images
    todo = []
    with (args.out / ".encode.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i, row in enumerate(manifest["diagnostics"]):
            path = args.out / f"{i:03d}.pt"
            if sha_file(row["image"]) != row["image_sha256"]:
                raise ValueError("source image checksum mismatch")
            sample = dict(row, source_hash=manifest["source_hash"], config_hash=manifest["config_hash"])
            if path.is_symlink():
                raise ValueError("symlink sample not permitted")
            if path.is_file():
                checksum = path.with_suffix(".pt.sha256")
                if not checksum.is_file() or checksum.read_text().strip() != sha_file(path):
                    raise ValueError("cached sample checksum missing or mismatched")
                old = torch.load(path, map_location="cpu", weights_only=True)
                if any(old.get(k) != v for k, v in sample.items()):
                    raise ValueError("cached provenance mismatch")
                validate_sample(old)
                continue
            todo.append((path, sample))
        if not todo:
            return
        model = load_vae(manifest["config"]["student"], torch.float32, args.device)
        for _, sample in todo:
            with Image.open(sample["image"]) as im:
                im = im.convert("RGB")
                if im.size != (512, 512):
                    raise ValueError("expected original 512 RGB")
                x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1
            sample["latents"] = encode_images(model, x.unsqueeze(0))[0].detach().cpu().clone()
        del model
        gc.collect()
        torch.cuda.empty_cache()
        for pipeline, embkey, maskkey in ((manifest["config"]["student"], "prompt_embeds", "txt_mask"),
                                         (manifest["config"]["teacher"], "teacher_prompt_embeds", "teacher_txt_mask")):
            model = TextEncoder(pipeline, args.device, torch.bfloat16)
            for start in range(0, len(todo), args.batch_size):
                chunk = todo[start:start + args.batch_size]
                emb, mask = model.encode([sample["caption"] for _, sample in chunk], return_mask=True)
                for j, (path, sample) in enumerate(chunk):
                    sample[embkey], sample[maskkey] = emb[j].detach().cpu().clone(), mask[j].detach().cpu().clone()
                    if embkey == "teacher_prompt_embeds":
                        validate_sample(sample)
                        temp = path.with_suffix(".pt.tmp")
                        with temp.open("wb") as stream:
                            torch.save(sample, stream)
                        os.replace(temp, path)
                        path.with_suffix(".pt.sha256").write_text(sha_file(path) + "\n")
                del emb, mask
            del model
            gc.collect()
            torch.cuda.empty_cache()
        print(f"encoded_samples={len(todo)}", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--no-encode", action="store_true")
    flags.add_argument("--encode-existing", action="store_true")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    args.repo_root, args.out = args.repo_root.resolve(), args.out.resolve()
    data = args.repo_root / "data/pexels_aes"
    metadata = json.loads((data / "metadata.json").read_text())
    hashes = metadata["index_hashes"]
    for name in ("index_train.jsonl", "index_calibration.jsonl"):
        if sha_file(data / name) != hashes[name]:
            raise ValueError("metadata index hash mismatch")
    student, teacher = [args.repo_root / "weights" / f"FLUX.2-klein-base-{n}B" for n in (4, 9)]
    config = {"version": 1, "student": str(student), "teacher": str(teacher), "max_length": 512,
              "resolution": 512, "layers": [9, 18, 27], "vae_mode": True,
              "model_configs": {str(path): sha_file(path) for path in
                 [student / "text_encoder/config.json", student / "vae/config.json", teacher / "text_encoder/config.json"]},
              "code": sha_file(__file__),
              "software": {n: importlib.metadata.version(n) for n in ("torch", "transformers", "diffusers")}}
    dependencies = [Path(__file__).resolve().parents[1] / "ecflux/flux_utils.py"]
    for pipeline in (student, teacher):
        dependencies.extend(path for path in (pipeline / "tokenizer").glob("*") if path.is_file())
        for component in ("text_encoder", "vae"):
            dependencies.extend(path for path in (pipeline / component).glob("*.safetensors"))
    config["dependency_hashes"] = {str(path): sha_file(path) for path in dependencies}
    source_hash, config_hash = digest(hashes), digest(config)
    if args.encode_existing:
        manifest = json.loads((args.out / "manifest.json").read_text())
        if manifest["source_hash"] != source_hash or manifest["config_hash"] != config_hash:
            raise ValueError("manifest source/config mismatch")
        if digest(manifest["config"]) != config_hash or digest(manifest["diagnostics"]) != manifest["diagnostics_hash"]:
            raise ValueError("manifest content fingerprint mismatch")
        if len(manifest["diagnostics"]) != 48:
            raise ValueError("diagnostic sample count mismatch")
        unique(manifest["diagnostics"])
        encode_existing(args, manifest)
        return
    if args.out.exists():
        raise FileExistsError("preparation output already exists")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(student / "tokenizer"), local_files_only=True, trust_remote_code=False)
    train, calibration = read_rows(data / "index_train.jsonl"), read_rows(data / "index_calibration.jsonl")
    if (len(train), len(calibration)) != (149000, 1000):
        raise ValueError("unexpected split counts")
    lengths = []
    for row in train:
        text = tok.apply_chat_template([{"role": "user", "content": row["caption"]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        lengths.append(min(512, len(tok(text)["input_ids"])))
    selected = pick_diagnostics(train, lengths)
    selection, confirmation = partition_calibration(calibration)
    for subset in (selected, selection, confirmation):
        for row in subset:
            row["image"] = str(data / row["image"])
    manifest = {"source_hash": source_hash, "config_hash": config_hash, "config": config,
                "diagnostics": selected, "diagnostics_hash": digest(selected),
                "counts": {"diagnostics": 48, "selection": 400, "confirmation": 600}}
    args.out.mkdir(parents=True)
    for name, value in (("manifest.json", manifest),):
        with (args.out / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    for name, rows in (("selection.jsonl", selection), ("confirmation.jsonl", confirmation)):
        with (args.out / name).open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(manifest["counts"]), flush=True)

if __name__ == "__main__":
    main()
