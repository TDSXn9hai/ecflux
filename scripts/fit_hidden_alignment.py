"""Frozen-student/teacher ridge prefit, with image-held-out regularization selection."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from ecflux.distill.alignment_fit import ridge_projector, select_regularization
from ecflux.distill.diagnostic_records import content_identity
from ecflux.hooks import FeatureRecorder
from ecflux.flux_utils import prepare_fm_batch, prepare_text_ids, pack_latents, fm_forward
from scripts.real_distill_diagnostic import load_model, atomic_json
from scripts.prepare_task1 import validate_sample, digest, sha_file

SLAYERS = ("double:3", "double:4", "single:11")
TLAYERS = ("double:5", "double:7", "single:13")


def spatial_indices(n, count=128):
    if not 0 < count <= n:
        raise ValueError("spatial sample count exceeds image tokens")
    return [i * n // count for i in range(count)]


def rf_seed(index, t):
    return int(hashlib.sha256(json.dumps([42, index, t, "ridge-rf"]).encode()).hexdigest()[:15], 16)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--mapping", type=Path, help="locked fit-only CKA mapping summary")
    args = parser.parse_args()
    root, out = args.root, args.out
    global TLAYERS
    if args.mapping is not None:
        from scripts.mapping_protocol import validated_mapping
        mapping = json.loads(args.mapping.read_text())
        if mapping["status"] != "completed" or mapping["student_layers"] != list(SLAYERS):
            raise ValueError("mapping summary incomplete")
        TLAYERS = tuple(validated_mapping(args.mapping, root))
        if len(TLAYERS) != 3 or any(s.split(":")[0] != t.split(":")[0] for s, t in zip(SLAYERS, TLAYERS)):
            raise ValueError("mapping layer types mismatch")
    expected_out = "prefit_M" if args.mapping is not None else "prefit_P"
    if not root.is_absolute() or out != root / expected_out or out.exists():
        raise ValueError("new approved prefit output required")
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None or deadline.utcoffset().total_seconds() != 0:
        raise ValueError("explicit UTC deadline required")
    cache = root / "alignment_features"
    manifest = json.loads((cache / "manifest.json").read_text())
    progress = json.loads((cache / "progress.json").read_text())
    rows = manifest["diagnostics"]
    if progress["status"] != "completed" or len(rows) != 640 or digest(rows) != manifest["diagnostics_hash"]:
        raise ValueError("feature cache incomplete")
    if digest(manifest["config"]) != manifest["config_hash"] or sum(r["role"] == "fit" for r in rows) != 512:
        raise ValueError("feature role/config mismatch")
    repo = root.parent.parent
    student_path = repo / "weights/hf_models/ecflux/stage5_main_pruned"
    teacher_path = repo / "weights/FLUX.2-klein-base-9B"
    paths = [student_path / "model.safetensors", student_path / "prune_spec.json",
             teacher_path / "transformer/config.json", cache / "manifest.json", cache / "progress.json",
             Path(__file__), Path(__file__).resolve().parents[1] / "ecflux/distill/alignment_fit.py"]
    paths += list((teacher_path / "transformer").glob("*.safetensors"))
    paths += [Path(__file__).resolve().parents[1] / name for name in (
              "ecflux/hooks.py", "ecflux/flux_utils.py", "ecflux/pruning/prune_ops.py",
              "scripts/prepare_task1.py", "scripts/real_distill_diagnostic.py")]
    paths += [cache / f"{i:03d}.pt" for i in range(640)]
    if args.mapping is not None:
        paths.append(args.mapping)
    identity = {"sources": content_identity(paths), "student_layers": SLAYERS, "teacher_layers": TLAYERS,
                "t": [.1, .5, .9], "spatial_tokens": 128, "relative_alpha": [1e-4, 1e-3, 1e-2, 1e-1],
                "no_optimizer_updates": True, "validation": "128 held-out images, mean layerwise cosine loss"}
    out.mkdir()
    atomic_json(out / "manifest.json", identity)
    start = time.monotonic()
    student = load_model(student_path, True).to("cuda").eval().requires_grad_(False)
    teacher = load_model(teacher_path).to("cuda").eval().requires_grad_(False)
    if student.config.num_attention_heads * student.config.attention_head_dim != 3072 or teacher.config.num_attention_heads != 32:
        raise ValueError("expected 3072->4096 hidden dimensions")
    gram = {s: [torch.zeros(3072, 3072, dtype=torch.float64, device="cuda"),
                torch.zeros(3072, 4096, dtype=torch.float64, device="cuda")] for s in SLAYERS}
    validation = {s: [] for s in SLAYERS}
    with torch.no_grad(), FeatureRecorder(student, SLAYERS, detach=True) as sr, FeatureRecorder(teacher, TLAYERS, detach=True) as tr:
        for index, row in enumerate(rows):
            if datetime.now(timezone.utc) >= deadline:
                atomic_json(out / "progress.json", {"status": "deadline_stop", "samples": index})
                raise TimeoutError("prefit deadline reached")
            path = cache / f"{index:03d}.pt"
            if sha_file(path) != path.with_suffix(".pt.sha256").read_text().strip():
                raise ValueError("feature sample checksum mismatch")
            sample = torch.load(path, map_location="cpu", weights_only=True)
            validate_sample(sample)
            if any(sample.get(k) != v for k, v in dict(row, source_hash=manifest["source_hash"], config_hash=manifest["config_hash"]).items()):
                raise ValueError("feature sample provenance mismatch")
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
                for s, target in zip(SLAYERS, TLAYERS):
                    x, y = sr.hidden[s][0], tr.hidden[target][0]
                    if x.shape[0] != y.shape[0] or (x.shape[-1], y.shape[-1]) != (3072, 4096):
                        raise ValueError("paired image-token shapes mismatch")
                    idx = spatial_indices(x.shape[0])
                    x, y = x[idx], y[idx]
                    if row["role"] == "fit":
                        x64, y64 = x.double(), y.double()
                        gram[s][0].addmm_(x64.T, x64)
                        gram[s][1].addmm_(x64.T, y64)
                    elif row["role"] == "feature_val":
                        validation[s].append((x.cpu().float(), y.cpu().float()))
                    else:
                        raise ValueError("invalid feature split role")
            if index % 16 == 0:
                atomic_json(out / "progress.json", {"status": "collecting", "samples": index + 1, "expected": 640})
                print(f"features={index + 1}/640", flush=True)
    state, scores, selected = {}, {}, {}
    with torch.no_grad():
        for s in SLAYERS:
            a, b = gram[s]
            scale = float(a.trace()) / a.shape[0]
            candidates = {}
            for relative in (1e-4, 1e-3, 1e-2, 1e-1):
                w = ridge_projector(a, b, relative * scale)
                losses = []
                for x, y in validation[s]:
                    predicted = x.to("cuda") @ w.T
                    losses.append(float((1 - F.cosine_similarity(predicted, y.to("cuda"), dim=-1)).mean()))
                candidates[relative] = sum(losses) / len(losses)
            scores[s] = candidates
        total_scores = {relative: sum(scores[s][relative] for s in SLAYERS) for relative in (1e-4, 1e-3, 1e-2, 1e-1)}
        choice = select_regularization(total_scores)
        for s in SLAYERS:
            a, b = gram[s]
            scale = float(a.trace()) / a.shape[0]
            state["proj." + s.replace(":", "_") + ".weight"] = ridge_projector(a, b, choice * scale).cpu()
            selected[s] = choice
    torch.save(state, out / "projectors.pt")
    atomic_json(out / "summary.json", {"status": "completed", "projectors_sha256": sha_file(out / "projectors.pt"),
                 "validation_scores": scores, "selected_relative_alpha": selected,
                 "elapsed_seconds": time.monotonic() - start, "student_layers": SLAYERS,
                 "teacher_layers": TLAYERS, "fit_images": 512, "validation_images": 128})
    atomic_json(out / "progress.json", {"status": "completed", "samples": 640})


if __name__ == "__main__":
    main()
