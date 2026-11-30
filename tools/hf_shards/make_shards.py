#!/usr/bin/env python3
"""Create deterministic Base64 text shards for network-restricted HF uploads."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

FORMAT = "ecflux-base64-shards-v1"
DEFAULT_CHUNK_SIZE = 7_499_000


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument(
        "--remote-path",
        required=True,
        help="Path the merged file will use, for example stage5_main_long/model.safetensors",
    )
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument(
        "--expected-sha256-prefix",
        default=None,
        help="Abort if the full source SHA256 does not start with this value",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    if not source.is_file():
        raise SystemExit(f"source is not a file: {source}")
    if args.chunk_size <= 0:
        raise SystemExit("--chunk-size must be positive")
    if args.progress_every <= 0:
        raise SystemExit("--progress-every must be positive")

    remote_path = args.remote_path.strip("/")
    shard_rel_dir = f"{remote_path}.shards"
    target_dir = args.output_root / shard_rel_dir
    manifest_path = target_dir / "manifest.json"
    if target_dir.exists() and any(target_dir.iterdir()):
        raise SystemExit(
            f"refusing to overwrite non-empty shard directory: {target_dir}"
        )
    target_dir.mkdir(parents=True, exist_ok=True)

    source_size = source.stat().st_size
    source_hash = hashlib.sha256()
    parts: list[dict[str, object]] = []
    encoded_total = 0

    with source.open("rb") as src:
        index = 0
        while True:
            chunk = src.read(args.chunk_size)
            if not chunk:
                break
            source_hash.update(chunk)
            encoded = base64.b64encode(chunk)
            filename = f"part-{index:04d}.b64.txt"
            part_path = target_dir / filename
            with part_path.open("wb") as dst:
                dst.write(encoded)
            encoded_size = len(encoded)
            encoded_total += encoded_size
            parts.append(
                {
                    "index": index,
                    "filename": filename,
                    "raw_size": len(chunk),
                    "raw_sha256": sha256_bytes(chunk),
                    "encoded_size": encoded_size,
                    "encoded_sha256": sha256_bytes(encoded),
                }
            )
            if index % args.progress_every == 0:
                print(
                    f"{remote_path}: generated parts through {index:04d}",
                    flush=True,
                )
            index += 1

    if not parts:
        raise SystemExit(f"source is empty: {source}")
    source_sha256 = source_hash.hexdigest()
    if args.expected_sha256_prefix and not source_sha256.startswith(
        args.expected_sha256_prefix
    ):
        raise SystemExit(
            f"source hash mismatch: expected prefix {args.expected_sha256_prefix}, "
            f"got {source_sha256}"
        )

    manifest = {
        "format": FORMAT,
        "remote_path": remote_path,
        "source_size": source_size,
        "source_sha256": source_sha256,
        "encoding": "base64",
        "chunk_size": args.chunk_size,
        "part_count": len(parts),
        "encoded_size_total": encoded_total,
        "parts": parts,
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "remote_path": remote_path,
                "source_size": source_size,
                "source_sha256": source_sha256,
                "part_count": len(parts),
                "encoded_size_total": encoded_total,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
