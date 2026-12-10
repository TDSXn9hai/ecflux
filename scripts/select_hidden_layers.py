"""Frozen representation CKA selection on fit images; validation is diagnostic only."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ecflux.distill.layer_matching import linear_cka, select_monotonic_layers
from ecflux.distill.diagnostic_records import content_identity
from ecflux.hooks import FeatureRecorder
from ecflux.flux_utils import prepare_fm_batch, prepare_text_ids, pack_latents, fm_forward
from scripts.real_distill_diagnostic import load_model, atomic_json
from scripts.prepare_task1 import digest, sha_file, validate_sample
from scripts.fit_hidden_alignment import SLAYERS, spatial_indices, rf_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    root, out = args.root, args.out
    if not root.is_absolute() or out != root / "layer_selection_M_v2" or out.exists():
        raise ValueError("new approved layer_selection_M directory required")
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None or deadline.utcoffset().total_seconds() != 0:
        raise ValueError("UTC deadline required")
    cache = root / "alignment_features"
    from scripts.mapping_protocol import validate_feature_origin
    validate_feature_origin(root)
    manifest = json.loads((cache / "manifest.json").read_text())
    rows = manifest["diagnostics"]
    if len(rows) != 640 or digest(rows) != manifest["diagnostics_hash"] or digest(manifest["config"]) != manifest["config_hash"]:
        raise ValueError("feature manifest incomplete/changed")
    repo = root.parent.parent
    sp = repo / "weights/hf_models/ecflux/stage5_main_pruned"
    tp = repo / "weights/FLUX.2-klein-base-9B"
    teacher_layers = [f"double:{i}" for i in range(8)] + [f"single:{i}" for i in range(24)]
    sources = [cache / "manifest.json", sp / "model.safetensors", sp / "prune_spec.json", tp / "transformer/config.json",
               Path(__file__), Path(__file__).resolve().parents[1] / "ecflux/distill/layer_matching.py"]
    sources += list((tp / "transformer").glob("*.safetensors")) + [cache / f"{i:03d}.pt" for i in range(640)]
    sources += [Path(__file__).resolve().parents[1] / name for name in (
                "scripts/fit_hidden_alignment.py", "ecflux/hooks.py", "ecflux/flux_utils.py",
                "ecflux/pruning/prune_ops.py", "scripts/mapping_protocol.py")]
    out.mkdir()
    atomic_json(out / "manifest.json", {"sources": content_identity(sources), "student_layers": SLAYERS,
                 "teacher_candidates": teacher_layers, "selection_role": "fit", "validation_role": "diagnostic",
                 "t": [.1, .5, .9], "spatial_tokens": 128})
    student = load_model(sp, True).to("cuda").eval().requires_grad_(False)
    teacher = load_model(tp).to("cuda").eval().requires_grad_(False)
    scores = {role: {s: [0.] * (8 if s.startswith("double") else 24) for s in SLAYERS} for role in ("fit", "feature_val")}
    count = {"fit": 0, "feature_val": 0}
    with torch.no_grad(), FeatureRecorder(student, SLAYERS, detach=True) as sr, FeatureRecorder(teacher, teacher_layers, detach=True) as tr:
        for index, row in enumerate(rows):
            if datetime.now(timezone.utc) >= deadline:
                raise TimeoutError("CKA collection deadline")
            path = cache / f"{index:03d}.pt"
            if sha_file(path) != path.with_suffix(".pt.sha256").read_text().strip():
                raise ValueError("feature cache checksum mismatch")
            sample = torch.load(path, map_location="cpu", weights_only=True)
            validate_sample(sample)
            if any(sample.get(k) != v for k, v in dict(row, source_hash=manifest["source_hash"], config_hash=manifest["config_hash"]).items()):
                raise ValueError("feature provenance mismatch")
            role = row["role"]
            batch = {k: sample[k].unsqueeze(0) for k in ("latents", "prompt_embeds", "teacher_prompt_embeds")}
            for t in (.1, .5, .9):
                batch.update(t=torch.tensor([t]), noise=torch.randn(pack_latents(batch["latents"]).shape,
                             generator=torch.Generator().manual_seed(rf_seed(index, t))))
                fb = prepare_fm_batch(batch, torch.device("cuda"), torch.bfloat16)
                sr.clear()
                tr.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    fm_forward(student, fb)
                    emb = batch["teacher_prompt_embeds"].to("cuda", torch.bfloat16)
                    fm_forward(teacher, fb, prompt_embeds=emb, txt_ids=prepare_text_ids(emb).to("cuda"))
                for s in SLAYERS:
                    x = sr.hidden[s][0]
                    idx = spatial_indices(x.shape[0])
                    kind = s.split(":")[0]
                    for j in range(len(scores[role][s])):
                        y = tr.hidden[f"{kind}:{j}"][0]
                        if y.shape[0] != x.shape[0]:
                            raise ValueError("teacher/student image-token count mismatch")
                        scores[role][s][j] += linear_cka(x[idx], y[idx])
                count[role] += 1
            if index % 16 == 0:
                atomic_json(out / "progress.json", {"status": "collecting", "samples": index + 1, "expected": 640})
                print(f"CKA={index + 1}/640", flush=True)
    averages = {role: {s: [v / count[role] for v in values] for s, values in group.items()} for role, group in scores.items()}
    fit = averages["fit"]
    selected = select_monotonic_layers([fit[SLAYERS[0]], fit[SLAYERS[1]]], fit[SLAYERS[2]])
    atomic_json(out / "summary.json", {"status": "completed", "student_layers": SLAYERS, "teacher_layers": selected,
                 "scores": averages, "selection": "fit-only CKA, Double monotonic, Single independent; not channel equivalence proof"})
    atomic_json(out / "progress.json", {"status": "completed", "samples": 640})


if __name__ == "__main__":
    main()
