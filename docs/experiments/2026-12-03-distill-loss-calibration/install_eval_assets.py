"""Safely install pinned evaluation-only archive assets into the isolated env."""
import json
from pathlib import Path
import tarfile

workspace = Path("/root/paddlejob/workspace/env_run/ecflux")
code = workspace / "ecflux_distill_worktree"
assets = workspace / "ecflux_repo/weights/benchmark_eval"
site = code / ".venv-task1-eval/lib/python3.10/site-packages"
cache = code / ".task1-eval-hf/hub"
cache.mkdir(parents=True, exist_ok=True)
for name, target in (("detectron2.tar", site), ("en_core_web_sm.tar", site), ("models--bert-base-uncased.tar", cache)):
    with tarfile.open(assets / name) as archive:
        members = archive.getmembers()
        for member in members:
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or member.islnk() or member.isdev():
                raise ValueError(f"unsafe archive member in {name}: {member.name}")
            if not (target / path).resolve().is_relative_to(target.resolve()):
                raise ValueError("archive member escapes destination")
            if member.issym():
                if Path(member.linkname).is_absolute() or not (target / path.parent / member.linkname).resolve().is_relative_to(target.resolve()):
                    raise ValueError("archive symlink escapes isolated destination")
        archive.extractall(target, members=members)
    print(f"installed {name} into task-isolated directory")
