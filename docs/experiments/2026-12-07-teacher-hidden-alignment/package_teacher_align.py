"""Bounded local recovery archives for the teacher-alignment experiment. Local only."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

WS = Path("/root/paddlejob/workspace/env_run/ecflux")
ROOT = WS / "ecflux_repo/outputs/teacher_align_20261207"
CODE = WS / "ecflux_distill_worktree"
PLAN = WS / ".planning/2026-12-07-teacher-hidden-alignment"


class Reader:
    def __init__(self, stream):
        self.stream, self.digest = stream, hashlib.sha256()

    def read(self, size=-1):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def collect(mode):
    files = set()
    if mode == "evidence":
        for name in ("ecflux", "scripts", "configs", "tests", "docs"):
            files.update(p for p in (CODE / name).rglob("*") if p.is_file()
                         and "__pycache__" not in p.parts and p.suffix in (".py", ".sh", ".yaml", ".md"))
        files.update(CODE / n for n in ("README.md", "requirements.txt", "requirements.eval.lock.txt"))
        files.update(p for p in PLAN.iterdir() if p.suffix in (".md", ".py"))
        files.update(p for p in ROOT.rglob("*") if p.is_file()
                     and p.suffix in (".json", ".jsonl", ".yaml", ".log", ".png", ".sha256")
                     and "recovery" not in p.parts)
        files.update((ROOT / "alignment_features").glob("*.pt"))
        files.update((ROOT / "data").glob("*.jsonl"))
        files.update(ROOT / "data_manifest.json" for _ in [0] if (ROOT / "data_manifest.json").is_file())
    else:
        for group in ("stage1", "stage2_P", "stage2_MF", "confirmation"):
            for run in sorted((ROOT / group).glob("*")):
                if not run.is_dir():
                    continue
                for final in (run / "training/final",):
                    for name in ("model.safetensors", "prune_spec.json", "projectors.pt"):
                        if (final / name).is_file():
                            files.add(final / name)
                for nested in sorted(run.glob("seed_*")):
                    for name in ("model.safetensors", "prune_spec.json", "projectors.pt"):
                        if (nested / "training/final" / name).is_file():
                            files.add(nested / "training/final" / name)
    result = sorted(files)
    if any(not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(WS) for p in result):
        raise ValueError("missing, symlinked or out-of-workspace recovery source")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evidence", "models"))
    args = parser.parse_args()
    destination = ROOT / "recovery"
    destination.mkdir(exist_ok=True)
    archive = destination / f"teacher_align_{args.mode}.tar"
    receipt = destination / f"teacher_align_{args.mode}_receipt.json"
    if archive.exists() or receipt.exists():
        raise FileExistsError("recovery artifact already exists")
    files, entries = collect(args.mode), []
    with archive.open("xb") as output, tarfile.open(fileobj=output, mode="w|") as tar:
        for index, path in enumerate(files):
            info = tar.gettarinfo(str(path), arcname=str(path.relative_to(WS)))
            with path.open("rb") as stream:
                reader = Reader(stream)
                tar.addfile(info, reader)
            entries.append({"member": info.name, "source": str(path), "bytes": info.size,
                            "sha256": reader.digest.hexdigest()})
            if index % 200 == 0:
                print(f"packed={index + 1}/{len(files)}", flush=True)
    expected = {e["member"]: e for e in entries}
    with archive.open("rb") as source:
        outer = Reader(source)
        with tarfile.open(fileobj=outer, mode="r|") as tar:
            seen = set()
            for info in tar:
                if not info.isfile() or info.name not in expected or info.name in seen:
                    raise ValueError("unexpected archive member")
                stream = tar.extractfile(info)
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(8 << 20), b""):
                    digest.update(block)
                if digest.hexdigest() != expected[info.name]["sha256"] or info.size != expected[info.name]["bytes"]:
                    raise ValueError("archive member checksum mismatch")
                seen.add(info.name)
        while outer.read(8 << 20):
            pass
        archive_sha = outer.digest.hexdigest()
    if seen != set(expected):
        raise ValueError("missing archive members")
    result = {"status": "verified", "archive": str(archive), "archive_sha256": archive_sha,
              "bytes": archive.stat().st_size, "members": entries,
              "note": "Local only. Evidence holds code, configs, logs, diagnostics and evaluation images but no base "
                      "teacher/student weights or dataset shards; models hold final student checkpoints only, "
                      "no optimizer resume state. External recovery also needs base weights and the Pexels source."}
    with receipt.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "members"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
