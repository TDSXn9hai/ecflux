"""Read-only BF16 diagnostics on local provenance-checked prepared samples."""
import argparse, fcntl, hashlib, json, math, os
from datetime import datetime, timezone
from pathlib import Path
import re, sys, time
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ecflux.distill.diagnostics import attention_padding_report, gradient_report
from ecflux.distill.trainer import Distiller
from ecflux.distill.diagnostic_records import content_identity, load_committed_records
from ecflux.flux_utils import pack_latents
def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()
def safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    return value
def full_gradient_norm(term, params):
    """Reduce FP32 device gradients to CPU FP64 scalars, never CPU vectors."""
    params = list(params)
    if not term.requires_grad or not params:
        return 0.0
    grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    squared = torch.zeros((), dtype=torch.float64)
    for g in grads:
        if g is not None:
            squared += g.detach().float().square().sum().to(device="cpu", dtype=torch.float64)
    return math.sqrt(squared.item())
def subset(model, budget=16_000_000):
    named, groups = list(model.named_parameters()), []
    for prefix in ("transformer_blocks", "single_transformer_blocks"):
        entries = [(n, p, int(m[1])) for n, p in named
                   if (m := re.match(rf"{prefix}\.(\d+)\.", n)) and n.endswith("weight")]
        depth = sorted({i for _, _, i in entries})
        if not depth:
            raise ValueError(f"missing {prefix} weights")
        for anchor in (depth[0], depth[(len(depth) - 1) // 2], depth[-1]):
            groups.append([(n, p) for n, p, i in entries if i == anchor])
    for prefix in ("x_embedder.", "proj_out."):
        groups.append([(n, p) for n, p in named if n.startswith(prefix) and n.endswith("weight")])
    selected, used = {}, 0
    for group in groups:
        if not group:
            raise ValueError("missing input/output weight")
        n, p = min(group, key=lambda item: (item[1].numel(), item[0]))
        if n not in selected:
            selected[n], used = p, used + p.numel()
    if used > budget:
        raise ValueError("mandatory subset exceeds element budget")
    for n, p in sorted(named, key=lambda item: (item[1].numel(), item[0])):
        if n not in selected and n.endswith("weight") and used + p.numel() <= budget:
            selected[n], used = p, used + p.numel()
    return list(selected.items())
class SnapshotDistiller(Distiller):
    def teacher_targets(self, fb, batch):
        result = super().teacher_targets(fb, batch)
        self.teacher_hidden = {k: v.detach() for k, v in result[1].items()}
        self.teacher_attn = {k: v.detach() for k, v in result[2].items()}
        return result
def diagnose(dist, batch, selected, seed, full=False):
    device, start = torch.device(dist.device), time.monotonic()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    if devices:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            loss, logs, terms = dist.compute(batch, 0, return_terms=True)
        weights = dist.loss.weights(0)
        shapes = {"hidden": [{"student_layer": sn, "teacher_layer": tn,
                  "student": list(dist.s_rec.hidden[sn].shape), "teacher": list(dist.teacher_hidden[tn].shape)}
                  for sn, tn in zip(dist.s_hidden, dist.t_hidden)],
                  "attn": [{"layer": l, "student": list(dist.s_rec.attn[l].shape),
                            "teacher": list(dist.teacher_attn[l].shape)} for l in dist.attn_layers]}
        padding = {str(l): attention_padding_report(dist.s_rec.attn[l].detach(), dist.teacher_attn[l],
                   batch["txt_mask"], batch["teacher_txt_mask"]) for l in dist.attn_layers}
        report = {"raw": {k: float(v.detach()) for k, v in terms.items()}, "weights": weights,
                  "weighted": {k: float(v.detach()) * weights[k] for k, v in terms.items()},
                  "loss": float(loss.detach()), "logs": logs, "shapes": shapes, "padding": padding}
        report["subset_gradient"] = gradient_report(terms, selected, weights)
        chosen, used = [], 0
        for n, p in sorted(dist.projectors.named_parameters(), key=lambda item: (item[1].numel(), item[0])):
            if used + p.numel() <= 16_000_000:
                chosen.append((n, p)); used += p.numel()
        if not chosen:
            raise ValueError("projector subset budget cannot fit a tensor")
        report["projector_gradient"] = gradient_report(terms, chosen, weights)
        report["candidate_weighted_subset_norms"] = {str((h, a)): {k: (
            None if v["raw_norm"] is None else v["raw_norm"] * {"vel": 1, "hid": h, "attn": a}.get(k, 0))
            for k, v in report["subset_gradient"]["items"].items()}
            for h, a in ((.5, .1), (.05, 5), (.1, 5), (.05, 10), (.1, 10))}
        if full:
            report["full_gradient_norm"] = {k: full_gradient_norm(v, dist.student.parameters()) for k, v in terms.items()}
            report["full_projector_norm"] = {k: full_gradient_norm(v, dist.projectors.parameters()) for k, v in terms.items()}
    dist.s_rec.clear()
    dist.teacher_hidden, dist.teacher_attn = {}, {}
    report.update(elapsed_seconds=time.monotonic() - start,
                  peak_bytes=torch.cuda.max_memory_allocated(device) if devices else 0)
    return safe(report)
def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        json.dump(safe(value), stream, allow_nan=False); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
def load_model(path, pruned=False):
    if pruned:
        from ecflux.pruning.prune_ops import load_pruned_transformer
        return load_pruned_transformer(str(path), dtype=torch.bfloat16)
    from diffusers import Flux2Transformer2DModel
    root = path / "transformer" if (path / "transformer").is_dir() else path
    return Flux2Transformer2DModel.from_pretrained(str(root), local_files_only=True, torch_dtype=torch.bfloat16)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prepared", "student", "teacher", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--full-norm-samples", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=48)
    parser.add_argument("--deadline-utc", help="optional ISO8601 UTC deadline, checked before each record")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 1 <= args.max_samples <= 48 or args.full_norm_samples < 0 or args.full_norm_samples % 3:
        parser.error("max-samples must be 1..48; full-norm-samples must be nonnegative and divisible by 3")
    for p in (args.prepared, args.student, args.teacher):
        if not p.is_absolute() or not p.is_dir():
            parser.error(f"existing absolute directory required: {p}")
    if not (args.student / "prune_spec.json").is_file():
        parser.error("student must be a local PruneOnly checkpoint")
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00")) if args.deadline_utc else None
    if deadline is not None and (deadline.tzinfo is None or deadline.utcoffset().total_seconds() != 0):
        parser.error("deadline must explicitly specify UTC")
    manifest = json.loads((args.prepared / "manifest.json").read_text())
    rows, full_ids = manifest["diagnostics"][:args.max_samples], set()
    if len(rows) != args.max_samples:
        parser.error("manifest has insufficient samples")
    for label in ("short", "medium", "long"):
        ids = [i for i, r in enumerate(rows) if r["length_stratum"] == label]
        if len(ids) < args.full_norm_samples // 3:
            parser.error("insufficient representatives in selected stratum")
        full_ids.update(ids[:args.full_norm_samples // 3])
    cfg = {"distill": {"lambda_vel": 1., "lambda_hid": .5, "lambda_attn": .1, "robust": True,
                      "progressive": False, "attn_k": 2, "attn_query_stride": 2},
           "teacher": {"embeds_key": "teacher_prompt_embeds"}}
    identity = {"runner": file_hash(__file__), "args": {k: str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items() if k != "deadline_utc"}, "prepared": manifest, "cfg": json.loads(json.dumps(cfg)),
                "samples": [file_hash(args.prepared / f"{i:03d}.pt") for i in range(len(rows))]}
    code_root = Path(__file__).resolve().parents[1]
    dependencies = [code_root / name for name in ("ecflux/hooks.py", "ecflux/distill/losses.py",
                    "ecflux/distill/trainer.py", "ecflux/distill/diagnostics.py", "ecflux/flux_utils.py",
                    "ecflux/distill/diagnostic_records.py")]
    dependencies += [args.student / "model.safetensors", args.student / "prune_spec.json"]
    teacher_root = args.teacher / "transformer" if (args.teacher / "transformer").is_dir() else args.teacher
    dependencies += list(teacher_root.glob("*.safetensors")) + [teacher_root / "config.json"]
    import importlib.metadata
    identity["runtime_dependencies"] = content_identity(dependencies)
    identity["software"] = {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "transformers")}
    fingerprint = digest(identity)
    args.out.mkdir(exist_ok=True)
    own = args.out / "manifest.json"
    with (args.out / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if own.exists():
            if json.loads(own.read_text()) != {"config_hash": fingerprint, "identity": identity}:
                raise ValueError("output manifest does not match this runner/configuration")
        elif any(p.name != ".runner.lock" for p in args.out.iterdir()):
            raise ValueError("refusing nonempty output without matching manifest")
        atomic_json(own, {"config_hash": fingerprint, "identity": identity})
        output = args.out / "records.jsonl"
        records = load_committed_records(output, repair_tail=True)
        seen = {r["record_id"] for r in records}
        expected_ids = {f"{i}:{t}:{n}:{r}" for i in range(len(rows)) for t in (.1, .5, .9) for n in range(2) for r in range(2)}
        if not seen <= expected_ids or len(seen) != len(records) or any(r["config_hash"] != fingerprint for r in records):
            raise ValueError("invalid or duplicate resumed records")
        dist, status = None, "interrupted"
        try:
            if len(seen) == len(rows) * 12:
                status = "completed"; return
            if deadline is not None and datetime.now(timezone.utc) >= deadline:
                status = "deadline_stop"; return
            student = load_model(args.student, True).to(args.device).train().requires_grad_(True)
            teacher = load_model(args.teacher).to(args.device).eval().requires_grad_(False)
            if teacher.config.joint_attention_dim != 12288 or student.config.in_channels != 128:
                raise ValueError("expected Klein 9B teacher and packed-128 student")
            student.enable_gradient_checkpointing()
            torch.manual_seed(args.seed)
            dist = SnapshotDistiller(student, teacher, cfg, torch.device(args.device))
            projector_identity = hashlib.sha256()
            for name, parameter in dist.projectors.named_parameters():
                projector_identity.update(name.encode())
                projector_identity.update(parameter.detach().float().cpu().numpy().tobytes())
            projector_hash = projector_identity.hexdigest()
            selected = subset(student)
            with output.open("a") as stream:
                for i, row in enumerate(rows):
                    sample = torch.load(args.prepared / f"{i:03d}.pt", map_location="cpu", weights_only=True)
                    if any(sample.get(k) != v for k, v in dict(row, source_hash=manifest["source_hash"], config_hash=manifest["config_hash"]).items()):
                        raise ValueError("cached provenance mismatch")
                    shapes = {"latents": (128, 32, 32), "prompt_embeds": (512, 7680), "teacher_prompt_embeds": (512, 12288), "txt_mask": (512,), "teacher_txt_mask": (512,)}
                    if any(not torch.is_tensor(sample.get(k)) or tuple(sample[k].shape) != shape or not torch.isfinite(sample[k]).all() for k, shape in shapes.items()):
                        raise ValueError("invalid prepared tensor shape/value")
                    batch = {k: torch.stack([sample[k]]) for k in ("latents", "prompt_embeds", "teacher_prompt_embeds", "txt_mask", "teacher_txt_mask")}
                    for t in (.1, .5, .9):
                        for noise in range(2):
                            rfseed = int(digest([args.seed, i, noise, "rf"])[:15], 16)
                            batch.update(t=torch.tensor([t]), noise=torch.randn(pack_latents(batch["latents"]).shape, generator=torch.Generator().manual_seed(rfseed)))
                            for robust in (False, True):
                                rid = f"{i}:{t}:{noise}:{int(robust)}"
                                if rid in seen:
                                    continue
                                if deadline is not None and datetime.now(timezone.utc) >= deadline:
                                    status = "deadline_stop"; return
                                cfg["distill"]["robust"] = robust
                                report = diagnose(dist, batch, selected, int(digest([args.seed, i, t, noise, "robust"])[:15], 16), i in full_ids and t == .5 and noise == 0 and not robust)
                                report.update(record_id=rid, sample=i, stratum=row["length_stratum"], t=t, noise_seed=rfseed, robust=robust, config_hash=fingerprint,
                                              initial_projector_sha256=projector_hash)
                                stream.write(json.dumps(report, allow_nan=False) + "\n"); stream.flush(); os.fsync(stream.fileno()); seen.add(rid)
                                atomic_json(args.out / "progress.json", {"count": len(seen), "expected": len(rows) * 12, "status": "running", "config_hash": fingerprint})
            status = "completed"
        finally:
            if dist is not None:
                dist.close(); dist.s_rec.clear(); dist.teacher_hidden = {}; dist.teacher_attn = {}
            atomic_json(args.out / "progress.json", {"count": len(seen), "expected": len(rows) * 12, "status": status, "config_hash": fingerprint})
if __name__ == "__main__":
    main()
