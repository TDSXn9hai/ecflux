#!/usr/bin/env python3
"""Sequentially download and hash-check ecflux Base64 shard files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

FORMAT = "ecflux-base64-shards-v1"
# Extra curl options for --proxy / --edge, set in main().
NET_ARGS: list[str] = []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--artifact", action="append", help="Repository path of a sharded artifact, repeatable")
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--proxy",
        default=os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or "",
        help="HTTP proxy for curl (default: $https_proxy; empty = direct)",
    )
    parser.add_argument(
        "--edge",
        default="",
        help="connect huggingface.co:443 to this CDN host instead "
        "(e.g. a0.awsstatic.com when a proxy resets the default edge)",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def curl_download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".download")
    command = [
        "curl",
        "-sS",
        "-L",
        "-C",
        "-",
        "--max-time",
        "600",
        "--retry",
        "30",
        "--retry-delay",
        "1",
        "--retry-all-errors",
        "--speed-limit",
        "20000",
        "--speed-time",
        "30",
        *NET_ARGS,
        "--output",
        str(temporary),
        url,
    ]
    completed = subprocess.run(command)
    if completed.returncode != 0:
        raise RuntimeError(f"curl failed with exit {completed.returncode}: {url}")
    os.replace(temporary, destination)


def curl_download_batch(items: list[tuple[str, Path]]) -> int:
    command = [
        "curl",
        "-sS",
        "-L",
        "-C",
        "-",
        "--fail",
        "--max-time",
        "600",
        "--retry",
        "30",
        "--retry-delay",
        "1",
        "--retry-all-errors",
        "--speed-limit",
        "20000",
        "--speed-time",
        "30",
        *NET_ARGS,
    ]
    for url, destination in items:
        destination.parent.mkdir(parents=True, exist_ok=True)
        command.extend(["--output", str(destination), url])
    return subprocess.run(command).returncode


def get_manifest(
    repo_id: str, revision: str, remote_path: str, output_root: Path
) -> tuple[Path, dict]:
    relative = Path(f"{remote_path}.shards/manifest.json")
    destination = output_root / relative
    url = (
        f"https://huggingface.co/{repo_id}/resolve/{quote(revision, safe='')}/"
        f"{quote(relative.as_posix(), safe='/')}"
    )
    if not destination.exists():
        curl_download(url, destination)
    with destination.open(encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("format") != FORMAT:
        raise RuntimeError(f"unsupported manifest format: {destination}")
    return destination, manifest


def main() -> None:
    args = parse_args()
    if args.progress_every <= 0:
        raise SystemExit("--progress-every must be positive")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")
    if args.proxy:
        NET_ARGS.extend(["--proxy", args.proxy])
    if args.edge:
        NET_ARGS.extend(["--connect-to", f"huggingface.co:443:{args.edge}:443"])
    args.output_root.mkdir(parents=True, exist_ok=True)

    artifacts = args.artifact or [
        "stage5_main_long/model.safetensors",
        "stage5_main_long/projectors.pt",
        "stage5_main_pruned/model.safetensors",
    ]
    manifests = []
    total_parts = 0
    for remote_path in artifacts:
        manifest_path, manifest = get_manifest(
            args.repo_id, args.revision, remote_path, args.output_root
        )
        manifests.append((manifest_path, manifest))
        total_parts += int(manifest["part_count"])
        print(
            f"MANIFEST {remote_path} parts={manifest['part_count']}",
            flush=True,
        )

    completed_parts = 0
    started = time.time()
    for manifest_path, manifest in manifests:
        print(f"ARTIFACT START {manifest['remote_path']}", flush=True)
        shard_dir = manifest_path.parent
        pending: list[tuple[str, Path, dict]] = []
        for expected_index, part in enumerate(manifest["parts"]):
            if part["index"] != expected_index:
                raise RuntimeError(f"bad manifest ordering in {manifest_path}")
            filename = str(part["filename"])
            destination = shard_dir / filename
            expected_size = int(part["encoded_size"])
            complete = False
            if destination.exists() and destination.stat().st_size == expected_size:
                complete = sha256_file(destination) == part["encoded_sha256"]
            if not complete:
                relative = destination.relative_to(args.output_root).as_posix()
                url = (
                    f"https://huggingface.co/{args.repo_id}/resolve/"
                    f"{quote(args.revision, safe='')}/{quote(relative, safe='/')}"
                )
                pending.append((url, destination, part))
            else:
                completed_parts += 1
                if completed_parts % args.progress_every == 0:
                    print(
                        f"PROGRESS {completed_parts}/{total_parts} "
                        f"elapsed={time.time()-started:.1f}s",
                        flush=True,
                    )

        offset = 0
        while offset < len(pending):
            batch = pending[offset : offset + args.batch_size]
            print(
                f"BATCH {manifest['remote_path']} {offset}/{len(pending)} "
                f"size={len(batch)}",
                flush=True,
            )
            return_code = curl_download_batch(
                [(url, destination) for url, destination, _ in batch]
            )
            remaining = []
            for url, destination, part in batch:
                expected_size = int(part["encoded_size"])
                if destination.exists() and destination.stat().st_size == expected_size:
                    actual_hash = sha256_file(destination)
                    if actual_hash == part["encoded_sha256"]:
                        completed_parts += 1
                        if completed_parts % args.progress_every == 0:
                            print(
                                f"PROGRESS {completed_parts}/{total_parts} "
                                f"elapsed={time.time()-started:.1f}s",
                                flush=True,
                            )
                        continue
                if destination.exists():
                    destination.unlink()
                remaining.append((url, destination, part))
            if remaining:
                print(
                    f"BATCH RETRY {manifest['remote_path']} "
                    f"failed={len(remaining)} curl_exit={return_code}",
                    flush=True,
                )
                pending[offset : offset + len(batch)] = remaining
                time.sleep(2)
                continue
            offset += len(batch)
    print(f"ALL SHARDS DOWNLOADED {completed_parts}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
