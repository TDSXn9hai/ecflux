#!/usr/bin/env python3
"""Upload generated Base64 shards to HF Hub sequentially as regular Git blobs."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub._commit_api import _fetch_upload_modes
from huggingface_hub.utils import build_hf_headers


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--shard-root", required=True, type=Path)
    parser.add_argument("--state-file", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--support-root", type=Path, default=None)
    return parser.parse_args()


def load_state(path: Path) -> dict:
    if path.exists():
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return {"completed": [], "commits": [], "batch_size": None}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
        f.write("\n")
    os.replace(temporary, path)


def load_manifests(root: Path) -> list[tuple[Path, dict]]:
    manifests = []
    for path in sorted(root.glob("**/*.shards/manifest.json")):
        with path.open(encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("format") != "ecflux-base64-shards-v1":
            raise SystemExit(f"unsupported manifest format: {path}")
        manifests.append((path, manifest))
    return manifests


def upload_support_files(
    api: HfApi,
    token: str,
    repo_id: str,
    support_root: Path,
    state: dict,
    state_file: Path,
) -> None:
    completed = set(state["completed"])
    for source in sorted(p for p in support_root.rglob("*") if p.is_file()):
        rel = source.relative_to(support_root).as_posix()
        if rel in completed:
            continue
        print(f"SUPPORT START {rel}", flush=True)
        result = api.upload_file(
            path_or_fileobj=str(source),
            path_in_repo=rel,
            repo_id=repo_id,
            repo_type="model",
            token=token,
            commit_message=f"Upload {rel}",
        )
        completed.add(rel)
        state["completed"] = sorted(completed)
        state["commits"].append({"files": [rel], "oid": result.oid})
        save_state(state_file, state)
        print(f"SUPPORT DONE {rel} {result.oid}", flush=True)


def main() -> None:
    args = parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is required")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    api = HfApi(token=token)
    state = load_state(args.state_file)
    if state.get("batch_size"):
        args.batch_size = min(args.batch_size, int(state["batch_size"]))

    if args.support_root is not None:
        upload_support_files(
            api, token, args.repo_id, args.support_root, state, args.state_file
        )

    manifests = load_manifests(args.shard_root)
    if not manifests:
        raise SystemExit(f"no shard manifests found under {args.shard_root}")

    work: list[tuple[str, Path]] = []
    for manifest_path, manifest in manifests:
        shard_dir = manifest_path.parent
        for part in manifest["parts"]:
            local = shard_dir / part["filename"]
            if not local.is_file():
                raise SystemExit(f"missing shard: {local}")
            if local.stat().st_size != part["encoded_size"]:
                raise SystemExit(f"local shard size mismatch: {local}")
            relative = local.relative_to(args.shard_root).as_posix()
            work.append((relative, local))

    completed = set(state["completed"])
    pending = [(rel, local) for rel, local in work if rel not in completed]
    print(
        f"UPLOAD PLAN total={len(work)} completed={len(work)-len(pending)} "
        f"pending={len(pending)} batch_size={args.batch_size}",
        flush=True,
    )

    headers = build_hf_headers(token=token)
    offset = 0
    while offset < len(pending):
        current_size = min(args.batch_size, len(pending) - offset)
        batch = pending[offset : offset + current_size]
        operations = [
            CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(local))
            for rel, local in batch
        ]
        try:
            _fetch_upload_modes(
                operations,
                repo_type="model",
                repo_id=args.repo_id,
                headers=headers,
                revision="main",
            )
            modes = {op.path_in_repo: op._upload_mode for op in operations}
            bad_modes = {path: mode for path, mode in modes.items() if mode != "regular"}
            if bad_modes:
                raise SystemExit(f"non-regular upload modes: {bad_modes}")
            print(
                f"BATCH START offset={offset} size={current_size} "
                f"first={batch[0][0]} last={batch[-1][0]}",
                flush=True,
            )
            result = api.create_commit(
                repo_id=args.repo_id,
                repo_type="model",
                operations=operations,
                commit_message=(
                    f"Upload Base64 shards {offset:04d}-"
                    f"{offset + current_size - 1:04d}"
                ),
                token=token,
                num_threads=1,
            )
        except (Exception, SystemExit) as exc:
            message = str(exc)
            if isinstance(exc, SystemExit):
                raise
            print(
                f"BATCH ERROR size={current_size} type={type(exc).__name__}: "
                f"{message[:500]}",
                flush=True,
            )
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if current_size > 1 and status in {400, 413, 422}:
                args.batch_size = max(1, current_size // 2)
                state["batch_size"] = args.batch_size
                save_state(args.state_file, state)
                print(f"BATCH SIZE REDUCED to {args.batch_size}", flush=True)
                continue
            if current_size == 1:
                raise
            args.batch_size = max(1, current_size // 2)
            state["batch_size"] = args.batch_size
            save_state(args.state_file, state)
            print(f"BATCH SIZE REDUCED to {args.batch_size}", flush=True)
            continue

        completed.update(rel for rel, _ in batch)
        state["completed"] = sorted(completed)
        state["commits"].append(
            {"files": [rel for rel, _ in batch], "oid": result.oid}
        )
        save_state(args.state_file, state)
        offset += current_size
        print(
            f"BATCH DONE {offset}/{len(pending)} commit={result.oid}",
            flush=True,
        )

    print("ALL SHARDS UPLOADED", flush=True)


if __name__ == "__main__":
    main()
