#!/usr/bin/env python3
"""Merge and verify ecflux-base64-shards-v1 artifacts."""

from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
import os
from pathlib import Path

FORMAT = "ecflux-base64-shards-v1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination of the merged file",
    )
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def load_manifest(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("format") != FORMAT:
        raise SystemExit(f"unsupported shard format: {manifest.get('format')!r}")
    if manifest.get("encoding") != "base64":
        raise SystemExit(f"unsupported encoding: {manifest.get('encoding')!r}")
    return manifest


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    if args.progress_every <= 0:
        raise SystemExit("--progress-every must be positive")
    parts_dir = args.manifest.parent
    parts = manifest["parts"]
    if len(parts) != manifest["part_count"]:
        raise SystemExit("manifest part count mismatch")

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    if temporary.exists():
        temporary.unlink()

    decoded_total = 0
    output_hash = hashlib.sha256()
    try:
        with temporary.open("wb") as dst:
            for expected_index, part in enumerate(parts):
                if part["index"] != expected_index:
                    raise SystemExit(f"unexpected part index at {expected_index}")
                filename = str(part["filename"])
                if Path(filename).name != filename:
                    raise SystemExit(f"unsafe shard filename: {filename!r}")
                encoded_path = parts_dir / filename
                encoded = encoded_path.read_bytes()
                if len(encoded) != part["encoded_size"]:
                    raise SystemExit(f"encoded size mismatch: {filename}")
                if sha256_bytes(encoded) != part["encoded_sha256"]:
                    raise SystemExit(f"encoded SHA256 mismatch: {filename}")
                try:
                    decoded = base64.b64decode(encoded, validate=True)
                except binascii.Error as exc:
                    raise SystemExit(f"invalid Base64 in {filename}: {exc}") from exc
                if len(decoded) != part["raw_size"]:
                    raise SystemExit(f"decoded size mismatch: {filename}")
                if sha256_bytes(decoded) != part["raw_sha256"]:
                    raise SystemExit(f"decoded SHA256 mismatch: {filename}")
                dst.write(decoded)
                output_hash.update(decoded)
                decoded_total += len(decoded)
                if expected_index % args.progress_every == 0:
                    print(
                        f"verified shards through {expected_index:04d}",
                        flush=True,
                    )
        if decoded_total != manifest["source_size"]:
            raise SystemExit(
                f"merged size mismatch: {decoded_total} != {manifest['source_size']}"
            )
        actual_sha256 = output_hash.hexdigest()
        if actual_sha256 != manifest["source_sha256"]:
            raise SystemExit(
                f"merged SHA256 mismatch: {actual_sha256} != "
                f"{manifest['source_sha256']}"
            )
        os.replace(temporary, output)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    print(
        json.dumps(
            {
                "output": str(output),
                "size": decoded_total,
                "sha256": manifest["source_sha256"],
                "manifest": str(args.manifest),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
