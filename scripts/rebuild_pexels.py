"""Pinned, resumable Pexels download -> aesthetic ranking -> isolated splits."""

import argparse
from contextlib import contextmanager, ExitStack
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import time
from urllib.parse import quote

REPO = "i1-datasets/i1-pexels-512-resolution-1m-tfrecord"
REVISION = "6e85331f2120898b6c0a37ba0b7745855622a3f6"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


@contextmanager
def resource_locks(directories):
    with ExitStack() as stack:
        for directory in sorted(set(Path(p).resolve() for p in directories)):
            lock = stack.enter_context((directory / ".pexels-rebuild.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def owned_build_directory(path, owner):
    path = Path(path)
    marker = path / ".owner.json"
    if path.is_symlink():
        raise ValueError("building directory must not be a symlink")
    if path.exists():
        if not marker.is_file() or marker.is_symlink():
            raise FileExistsError("unowned preexisting building directory")
        if json.loads(marker.read_text()) != owner:
            raise ValueError("building directory ownership mismatch")
        if any(item.is_symlink() for item in path.rglob("*")):
            raise ValueError("symlink in building directory")
    else:
        path.mkdir()
        atomic_json(marker, owner)
    return path


def normal_caption(value):
    return " ".join(value.casefold().split())


def select_rows(rows, num, excluded_hashes=None, excluded_captions=None, excluded_names=None):
    excluded_hashes, excluded_captions, excluded_names = (set(x or []) for x in
        (excluded_hashes, excluded_captions, excluded_names))
    stats = {"candidates": len(rows), "invalid": 0, "heldout": 0, "duplicates": 0}
    selected, seen = [], set()
    for row in sorted(rows, key=lambda r: (-r["aesthetic"], r["shard"], r["offset"])):
        caps = [c for c in row.get("captions", []) if c.strip()]
        if not caps or not math.isfinite(row["aesthetic"]):
            stats["invalid"] += 1
            continue
        digest = row.get("pixel_sha256") or row["image_sha256"]
        if (digest in excluded_hashes or row.get("image_sha256") in excluded_hashes
            or row.get("image_name") in excluded_names
            or any(normal_caption(c) in excluded_captions for c in caps)):
            stats["heldout"] += 1
            continue
        if digest in seen:
            stats["duplicates"] += 1
            continue
        seen.add(digest)
        if len(selected) < num:
            selected.append(row)
    if len(selected) != num:
        raise ValueError(f"only {len(selected)} valid unique candidates for requested {num}")
    return sorted(selected, key=lambda r: (r["shard"], r["offset"])), stats


def split_rows(rows, calibration_size, seed):
    if not 0 < calibration_size < len(rows):
        raise ValueError("calibration size must leave nonempty training data")
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    calibration = set(order[:calibration_size])
    return ([r for i, r in enumerate(rows) if i not in calibration],
            [r for i, r in enumerate(rows) if i in calibration])


def validate_content_range(value, start, end, total):
    if value != f"bytes {start}-{end}/{total}":
        raise ValueError(f"incorrect Content-Range: {value!r}")


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def session():
    import requests
    result = requests.Session()
    return result


def manifest(args):
    with session() as client:
        url = f"{args.endpoint}/api/datasets/{REPO}/tree/{args.revision}?recursive=true&expand=false&limit=1000"
        entries = []
        while url:
            response = client.get(url, timeout=(20, 120))
            response.raise_for_status()
            entries.extend(response.json())
            url = response.links.get("next", {}).get("url")
        files = [{"path": e["path"], "size": e["size"], "sha256": (e.get("lfs") or {}).get("oid")}
                 for e in entries if e.get("type") == "file"]
        shards = sorted([f for f in files if re.fullmatch(r"dataset-train.tfrecord-\d{5}-of-00128", f["path"])],
                        key=lambda f: f["path"])
        if len(shards) != 128 or any(not f["sha256"] for f in shards):
            raise ValueError("source manifest must contain 128 SHA256-described shards")
        info = client.get(f"{args.endpoint}/datasets/{REPO}/raw/{args.revision}/dataset_info.json", timeout=(20, 120))
        info.raise_for_status()
        counts = [int(n) for n in info.json()["splits"][0]["shardLengths"]]
        if len(counts) != 128 or sum(counts) != 1000000:
            raise ValueError("unexpected source candidate counts")
        for item, count in zip(shards, counts):
            item["records"] = count
    result = {"repo": REPO, "revision": args.revision, "files": files, "shards": shards,
              "candidate_count": sum(counts), "source_dataset_info": info.json()}
    atomic_json(args.status_dir / "dataset_manifest.json", result)
    return result


def download(item, args):
    destination = args.raw_dir / item["path"]
    if destination.is_file():
        if destination.stat().st_size == item["size"] and sha_file(destination) == item["sha256"]:
            return
        raise ValueError(f"existing complete shard fails checksum: {destination}")
    parts = Path(str(destination) + ".parts")
    parts.mkdir(exist_ok=True)
    size, chunk = item["size"], 4 << 20
    url = f"{args.endpoint}/datasets/{REPO}/resolve/{args.revision}/{quote(item['path'])}"

    def fetch(index):
        start, end = index * chunk, min((index + 1) * chunk, size) - 1
        path = parts / f"{index:05d}.part"
        for attempt in range(30):
            have = path.stat().st_size if path.exists() else 0
            if have == end - start + 1:
                return
            if have > end - start + 1:
                raise ValueError("oversized resumable part")
            try:
                with session() as client:
                    with client.get(url, headers={"Range": f"bytes={start + have}-{end}"},
                                    stream=True, timeout=(30, 120)) as response:
                        response.raise_for_status()
                        validate_content_range(response.headers.get("Content-Range"), start + have, end, size)
                        with path.open("ab") as stream:
                            received = have
                            for block in response.iter_content(1 << 20):
                                received += len(block)
                                if received > end - start + 1:
                                    raise ValueError("oversized response")
                                stream.write(block)
                if path.stat().st_size == end - start + 1:
                    return
            except Exception as exc:
                if attempt == 29:
                    raise RuntimeError(f"range failed for {item['path']} part {index}") from exc
                time.sleep(min(2 * (attempt + 1), 30))
        raise RuntimeError("short download part")

    count = (size + chunk - 1) // chunk
    with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
        for done, future in enumerate(as_completed([pool.submit(fetch, i) for i in range(count)]), 1):
            future.result()
            if done % 32 == 0 or done == count:
                print(f"[download] {item['path']} {done}/{count} parts", flush=True)
                atomic_json(args.status_dir / "status.json",
                            {"pid": os.getpid(), "stage": "download", "shard": item["path"],
                             "parts": done, "total_parts": count, "updated": time.time()})
    temporary = Path(str(destination) + ".tmp")
    with temporary.open("wb") as output:
        for index in range(count):
            with (parts / f"{index:05d}.part").open("rb") as source:
                shutil.copyfileobj(source, output)
    if temporary.stat().st_size != size or sha_file(temporary) != item["sha256"]:
        raise ValueError("assembled shard SHA256 mismatch; temporary and parts retained for diagnosis")
    os.replace(temporary, destination)
    # Only our validated, explicitly named part directory is removed.
    shutil.rmtree(parts)
    print(f"[verified] {item['path']} sha256={item['sha256']}", flush=True)


def records(path):
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            header = stream.read(12)
            if not header:
                return
            if len(header) != 12:
                raise ValueError("truncated TFRecord header")
            length = struct.unpack("<Q", header[:8])[0]
            if not 0 < length < (32 << 20):
                raise ValueError("invalid TFRecord length")
            payload, trailer = stream.read(length), stream.read(4)
            if len(payload) != length or len(trailer) != 4:
                raise ValueError("truncated TFRecord payload")
            yield offset, payload


def read_payload(path, offset):
    with Path(path).open("rb") as stream:
        if offset < 0 or offset + 16 > os.fstat(stream.fileno()).st_size:
            raise ValueError("record offset outside shard")
        stream.seek(offset)
        header = stream.read(12)
        length = struct.unpack("<Q", header[:8])[0]
        if not 0 < length < (32 << 20) or offset + length + 16 > os.fstat(stream.fileno()).st_size:
            raise ValueError("invalid record length at offset")
        payload = stream.read(length)
        if len(payload) != length or len(stream.read(4)) != 4:
            raise ValueError("truncated record")
        return payload


def scorer(args):
    import torch
    from transformers import CLIPModel
    prepare = module(args.repo_root / "data/prepare_pexels_aes.py", "pexels_prepare")
    clip_path = args.repo_root / "weights/clip-vit-large-patch14"
    mlp_path = args.repo_root / "weights/aesthetic/sac+logos+ava1-l14-linearMSE.pth"
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    clip = CLIPModel.from_pretrained(str(clip_path), local_files_only=True, torch_dtype=dtype).to(args.device).eval()
    mlp = prepare.AestheticMLP().to(args.device).eval()
    mlp.load_state_dict(torch.load(mlp_path, map_location="cpu", weights_only=True), strict=True)
    hashes = {"clip_sha256": sha_file(clip_path / "model.safetensors"), "mlp_sha256": sha_file(mlp_path),
              "prepare_code_sha256": sha_file(args.repo_root / "data/prepare_pexels_aes.py"),
              "runner_code_sha256": sha_file(__file__), "dtype": str(dtype),
              "clip_revision": CLIP_REVISION,
              "clip_config_sha256": sha_file(clip_path / "config.json"),
              "software": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "pillow")}}
    return prepare, clip, mlp, dtype, hashes


def score_shard(item, args, scoring):
    import numpy as np
    import torch
    from PIL import Image
    prepare, clip, mlp, dtype, hashes = scoring
    output = args.scores_dir / (item["path"] + ".jsonl")
    marker = Path(str(output) + ".complete.json")
    expected = {"input_sha256": item["sha256"], "scorer": hashes, "records": item["records"]}
    if marker.is_file() and output.is_file():
        old = json.loads(marker.read_text())
        if old["provenance"] != expected or old["output_sha256"] != sha_file(output):
            raise ValueError("score provenance/hash mismatch")
        return output
    temporary = Path(str(output) + ".tmp")
    stats, batch = {"records": 0, "valid": 0, "invalid": 0}, []

    def decode(entry):
        offset, payload = entry
        try:
            example = prepare.parse_example(payload)
            png = example["image"][0]
            with Image.open(io.BytesIO(png)) as image:
                image = image.convert("RGB")
                if image.size != (512, 512):
                    raise ValueError("unexpected image resolution")
                pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
            off, caps, tensor = prepare._decode((offset, payload))
            if not any(c.strip() for c in caps):
                raise ValueError("empty captions")
            return {"offset": off, "captions": caps, "tensor": tensor,
                    "image_name": example.get("image_name", [b""])[0].decode("utf-8"),
                    "image_sha256": hashlib.sha256(png).hexdigest(), "pixel_sha256": pixel_hash}
        except Exception:
            return None

    with temporary.open("w", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
        def flush():
            with torch.no_grad():
                x = torch.from_numpy(np.stack([row.pop("tensor") for row in batch])).to(args.device, dtype)
                embedding = clip.get_image_features(pixel_values=x)
                embedding = embedding.pooler_output if hasattr(embedding, "pooler_output") else embedding
                scores = mlp(torch.nn.functional.normalize(embedding.float(), dim=-1)).squeeze(1).cpu().tolist()
            for row, value in zip(batch, scores):
                if math.isfinite(value):
                    row.update(shard=item["path"], aesthetic=round(value, 4))
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    stats["valid"] += 1
                else:
                    stats["invalid"] += 1
            batch.clear()
        # Bounded chunks avoid Executor.map queuing the entire 2.4GB shard.
        pending = []
        for entry in records(args.raw_dir / item["path"]):
            pending.append(entry)
            if len(pending) == args.batch_size:
                for row in pool.map(decode, pending):
                    stats["records"] += 1
                    stats["invalid"] += int(row is None)
                    if row is not None:
                        batch.append(row)
                pending.clear()
                if batch:
                    flush()
        for row in pool.map(decode, pending):
            stats["records"] += 1
            stats["invalid"] += int(row is None)
            if row is not None:
                batch.append(row)
        if batch:
            flush()
    if stats["records"] != item["records"] or not stats["valid"]:
        raise ValueError(f"unexpected shard record counts: {stats}")
    os.replace(temporary, output)
    atomic_json(marker, {"provenance": expected, "output_sha256": sha_file(output), "stats": stats})
    print(f"[scored] {item['path']} {stats}", flush=True)
    return output


def exclusions(args, prepare):
    from PIL import Image
    hashes, captions, names, old_sources = set(), set(), set(), []
    for root in (args.repo_root, Path(__file__).resolve().parents[1]):
        for name in ("val_meta.jsonl", "coco30k_meta.jsonl"):
            path = root / "data" / name
            if path.is_file():
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        row = json.loads(line)
                        for caption in row.get("captions", []) + [row.get("caption", "")]:
                            if caption.strip():
                                captions.add(normal_caption(caption))
                        if row.get("source"):
                            old_sources.append(row["source"])
        if root == args.repo_root:
            for directory in ("val_reference_images", "coco30k_images"):
                for path in (root / "data" / directory).glob("*"):
                    if path.is_file():
                        with Image.open(path) as image:
                            hashes.add(hashlib.sha256(image.convert("RGB").tobytes()).hexdigest())
    # Old offsets are not guaranteed valid across versions; match caption before identity exclusion.
    matched_sources = 0
    for source in old_sources:
        match = re.search(r"(dataset-train.tfrecord-\d+-of-00128)@(\d+)", source)
        if match:
            try:
                example = prepare.parse_example(read_payload(args.raw_dir / match[1], int(match[2])))
                if any(normal_caption(c.decode("utf-8")) in captions for c in example.get("caption", [])):
                    names.add(example.get("image_name", [b""])[0].decode("utf-8"))
                    matched_sources += 1
            except Exception:
                pass
    return hashes, captions, names, {"excluded_pixel_hashes": len(hashes), "excluded_captions": len(captions),
                                    "old_source_probes": len(old_sources), "old_source_caption_matches": matched_sources,
                                    "note": "Offsets across source revisions are only used after matching known caption."}


def validate_existing_metadata(metadata, args, hashes, selection_sha256):
    if (metadata["revision"] != args.revision or metadata["scorer"] != hashes
        or metadata["seed"] != args.seed or metadata["num"] != args.num
        or metadata["calibration"] != args.calibration_size
        or metadata["training"] != args.num - args.calibration_size
        or metadata.get("selection_sha256") != selection_sha256):
        raise ValueError("existing dataset provenance, split, or current heldout selection mismatch")


def export(args, data, scoring):
    prepare, _, _, _, hashes = scoring
    rows = []
    for item in data["shards"]:
        path = args.scores_dir / (item["path"] + ".jsonl")
        rows.extend(json.loads(line) for line in path.open(encoding="utf-8"))
    heldout_hashes, heldout_caps, heldout_names, coverage = exclusions(args, prepare)
    selected, stats = select_rows(rows, args.num, heldout_hashes, heldout_caps, heldout_names)
    selection_sha256 = hashlib.sha256(json.dumps(
        [(row["shard"], row["offset"], row["image_sha256"]) for row in selected],
        separators=(",", ":")).encode()).hexdigest()
    if args.out_dir.exists():
        metadata_path = args.out_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileExistsError("unowned existing dataset")
        metadata = json.loads(metadata_path.read_text())
        validate_existing_metadata(metadata, args, hashes, selection_sha256)
        for name, digest in metadata["index_hashes"].items():
            if Path(name).name != name or sha_file(args.out_dir / name) != digest:
                raise ValueError("existing index checksum mismatch")
        with (args.out_dir / "index.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                path = args.out_dir / row["image"]
                if not path.resolve().is_relative_to(args.out_dir.resolve()) or sha_file(path) != row["image_sha256"]:
                    raise ValueError("existing image checksum mismatch")
        return metadata
    temporary = args.out_dir.with_name(args.out_dir.name + ".building")
    owner = {"repo": REPO, "revision": args.revision, "scorer": hashes, "num": args.num,
             "calibration_size": args.calibration_size, "seed": args.seed}
    owned_build_directory(temporary, owner)
    (temporary / "images").mkdir(exist_ok=True)
    exported = []
    for index, row in enumerate(selected):
        png = prepare.parse_example(read_payload(args.raw_dir / row["shard"], row["offset"]))["image"][0]
        if hashlib.sha256(png).hexdigest() != row["image_sha256"]:
            raise ValueError("export source mismatch")
        image = f"images/{index:06d}.png"
        (temporary / image).write_bytes(png)
        caps = [" ".join(c.split()) for c in row["captions"] if c.strip()]
        exported.append({k: v for k, v in row.items() if k != "captions"} | {
            "image": image, "caption": min(caps, key=len), "captions": caps,
            "source": f"i1-pexels-512:{row['shard']}@{row['offset']}", "source_revision": args.revision})
    train, calibration = split_rows(exported, args.calibration_size, args.seed)
    for name, subset in (("index.jsonl", exported), ("index_train.jsonl", train), ("index_calibration.jsonl", calibration)):
        with (temporary / name).open("w", encoding="utf-8") as stream:
            for row in subset:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    metadata = {"repo": REPO, "revision": args.revision, "scorer": hashes, "selection": stats,
                "exclusion_coverage": coverage, "selection_sha256": selection_sha256,
                "num": len(exported), "training": len(train),
                "calibration": len(calibration), "seed": args.seed, "rule": "global aesthetic top-N, stable shard/offset ties",
                "index_hashes": {path.name: sha_file(path) for path in temporary.glob("index*.jsonl")},
                "shard_validation": {item["path"]: json.loads(
                    (args.scores_dir / (item["path"] + ".jsonl.complete.json")).read_text())["stats"]
                    for item in data["shards"]}}
    atomic_json(temporary / "metadata.json", metadata)
    os.replace(temporary, args.out_dir)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "raw-dir", "scores-dir", "out-dir", "status-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--download-workers", type=int, default=24)
    parser.add_argument("--num", type=int, default=150000)
    parser.add_argument("--calibration-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if args.revision != REVISION or min(args.workers, args.download_workers, args.batch_size) <= 0:
        parser.error("fixed source revision and positive workers/batch are required")
    for path in (args.raw_dir, args.scores_dir, args.status_dir):
        path.mkdir(parents=True, exist_ok=True)
    with resource_locks([args.raw_dir, args.scores_dir, args.status_dir, args.out_dir.parent]):
        try:
            data = manifest(args)
            scoring = None if args.download_only else scorer(args)
            for number, item in enumerate(data["shards"], 1):
                atomic_json(args.status_dir / "status.json", {"pid": os.getpid(), "stage": "shard",
                            "number": number, "total": 128, "shard": item["path"], "updated": time.time()})
                download(item, args)
                if scoring:
                    atomic_json(args.status_dir / "status.json", {"pid": os.getpid(), "stage": "score",
                                "number": number, "total": 128, "shard": item["path"], "updated": time.time()})
                    score_shard(item, args, scoring)
            metadata = None if args.download_only else export(args, data, scoring)
            atomic_json(args.status_dir / "status.json", {"pid": os.getpid(), "stage":
                        "download_complete" if args.download_only else "complete", "metadata": metadata,
                        "updated": time.time()})
        except BaseException as exc:
            atomic_json(args.status_dir / "status.json", {"pid": os.getpid(), "stage": "failed",
                        "error_type": type(exc).__name__, "updated": time.time()})
            raise


if __name__ == "__main__":
    main()
