"""Read-only run dependencies, persisted in the active diagnostic output."""
import hashlib
import json
from pathlib import Path

workspace = Path("/root/paddlejob/workspace/env_run/ecflux")
repo = workspace / "ecflux_repo"
code = workspace / "ecflux_distill_worktree"
out = repo / "outputs/task1_20261204/real_diagnostics"

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

paths = [code / p for p in ("ecflux/hooks.py", "ecflux/distill/trainer.py", "ecflux/distill/losses.py",
                            "ecflux/distill/diagnostics.py", "ecflux/flux_utils.py", "scripts/real_distill_diagnostic.py")]
student = repo / "weights/hf_models/ecflux/stage5_main_pruned"
teacher = repo / "weights/FLUX.2-klein-base-9B/transformer"
paths += [student / "model.safetensors", student / "prune_spec.json"]
paths += list(teacher.glob("*.safetensors")) + [teacher / "config.json"]
metadata = {str(path): sha(path) for path in paths}
with (out / "dependency_sha256.json").open("x") as stream:
    json.dump(metadata, stream, indent=2)
print(f"sealed_dependencies={len(metadata)}")
