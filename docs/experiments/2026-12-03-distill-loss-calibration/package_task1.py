"""Create bounded local task recovery archives; never upload, delete or overwrite."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path("/root/paddlejob/workspace/env_run/ecflux")
OUT = ROOT / "ecflux_repo/outputs/task1_20261204"
CODE = ROOT / "ecflux_distill_worktree"
PLAN = ROOT / ".planning/2026-12-03-distill-loss-calibration"


class DigestReader:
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
        files.update(CODE / name for name in ("README.md", "requirements.txt", "requirements.eval.lock.txt"))
        files.update(p for p in PLAN.iterdir() if p.suffix in (".md", ".py"))
        files.update(p for p in OUT.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl", ".yaml", ".log", ".png", ".sha256")
                     and not any(part in ("trial_full_2gpu", "recovery") for part in p.parts))
        # Prepared tensors and fixed dataset reconstruction evidence.
        files.update((OUT / "prepared_verified").glob("*.pt"))
        data = ROOT / "ecflux_repo/data/pexels_aes"
        files.update(data / name for name in ("metadata.json", "index_train.jsonl", "index_calibration.jsonl", "index.jsonl"))
        pexels_plan = ROOT / ".planning/2026-12-03-pexels-training-data"
        files.update(p for p in pexels_plan.iterdir() if p.suffix in (".md", ".py"))
    else:
        for cfg in ("V", "Legacy", "VH_low", "VH_high", "VA_low", "VA_high", "F"):
            for seed in (42, 43):
                checkpoints = ["final"] + (["step_200"] if cfg in ("V", "Legacy", "F") else [])
                for checkpoint in checkpoints:
                    directory = OUT / f"screen/{cfg}/seed_{seed}/training/{checkpoint}"
                    for name in ("model.safetensors", "prune_spec.json", "projectors.pt"):
                        files.add(directory / name)
    result = sorted(files)
    if any(not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(ROOT) for p in result):
        raise ValueError("missing, symlinked or out-of-workspace recovery source")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evidence", "models"))
    args = parser.parse_args()
    destination = OUT / "recovery"
    destination.mkdir(exist_ok=True)
    archive = destination / f"task1_{args.mode}.tar"
    receipt = destination / f"task1_{args.mode}_receipt.json"
    if archive.exists() or receipt.exists():
        raise FileExistsError("recovery artifact already exists")
    files, entries = collect(args.mode), []
    with archive.open("xb") as output, tarfile.open(fileobj=output, mode="w|") as tar:
        for index, path in enumerate(files):
            info = tar.gettarinfo(str(path), arcname=str(path.relative_to(ROOT)))
            with path.open("rb") as stream:
                reader = DigestReader(stream)
                tar.addfile(info, reader)
            entries.append({"member": info.name, "source": str(path), "bytes": info.size,
                            "sha256": reader.digest.hexdigest()})
            if index % 1000 == 0:
                print(f"packed={index + 1}/{len(files)}", flush=True)
    # Independently read the whole archive and verify every member against receipt.
    expected = {entry["member"]: entry for entry in entries}
    with archive.open("rb") as source:
        archive_reader = DigestReader(source)
        with tarfile.open(fileobj=archive_reader, mode="r|") as tar:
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
        while archive_reader.read(8 << 20):
            pass
        archive_sha = archive_reader.digest.hexdigest()
    if seen != set(expected):
        raise ValueError("missing archive members")
    result = {"status": "verified", "archive": str(archive), "archive_sha256": archive_sha,
              "bytes": archive.stat().st_size, "members": entries,
              "note": "Local only. Evidence archive contains no base teacher/text encoder/VAE, raw Pexels shards or full training PNGs. Models archive contains 14 final and 6 step-200 student/projector checkpoints; optimizer resume states excluded. External disaster recovery requires copying archives and required base weights/dataset before environment expires."}
    with receipt.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "members"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
