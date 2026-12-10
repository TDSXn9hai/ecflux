"""No-train full-student raw vel/hid gradient calibration of lambda_hidden per teacher.

Task 2 of the 4B/9B teacher alignment plan.  Reuses the accepted BF16 read-only diagnostic
helpers but deliberately never calls ``diagnose`` (that path forces attention and raises
KeyError when attention is disabled).  For each teacher we only compute the velocity and
hidden raw loss terms plus the *full* student gradient norm, over six real prepared samples
at t=.5 / fixed noise / robust off, for both fresh-projector init seeds.  Hidden loss is
computed through a no-op stand-in recorder so attention layers are never referenced.
"""
import argparse, fcntl, hashlib, importlib.util, json, math, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch

LAMBDA_TARGET = .1
SAMPLES = (0, 1, 16, 17, 32, 33)  # 2 per short/medium/long stratum in prepared_verified
INIT_SEEDS = (173, 174)
STUDENT_LAYERS = ["double:3", "double:4", "single:11"]
TEACHER_LAYERS = {4: ["double:3", "double:4", "single:11"],
                  9: ["double:5", "double:7", "single:13"]}
HIDDEN = {4: 3072, 9: 4096}
EMBEDS_KEY = {4: "prompt_embeds", 9: "teacher_prompt_embeds"}  # 9B must never fall back to 7680
TEACHER_DIR = {4: "FLUX.2-klein-base-4B", 9: "FLUX.2-klein-base-9B"}


def choose_hidden_weight(records, target=.1):
    """Pooled median (vel/hid ratio) * target from finite, positive raw FULL gradient records.

    Hidden contribution is measured on a student-only loss term so its full-student gradient
    norm is complete (not a projector/subset proxy).  Zero, missing, or non-finite vel/hid
    norms are rejected rather than silently amplified.
    """
    ratios = []
    for r in records:
        g = r.get("full_gradient_norm", {})
        vel, hid = g.get("vel"), g.get("hid")
        for name, value in (("vel", vel), ("hid", hid)):
            if value is None:
                raise ValueError(f"sample {r.get('record_id')} lacks full {name} gradient")
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"sample {r.get('record_id')} has non-finite {name} gradient")
            if value <= 1e-8:
                raise ValueError(f"sample {r.get('record_id')} has near-zero {name} gradient ratio")
        ratios.append(vel / hid)
    if not ratios:
        raise ValueError("no usable grad records")
    ratios.sort()
    mid = len(ratios) // 2
    median = ratios[mid] if len(ratios) % 2 else (ratios[mid - 1] + ratios[mid]) / 2
    weight = median * target
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("non-finite or non-positive hidden weight")
    return {"weight": weight, "target": target, "median_ratio": median,
            "ratios": ratios, "n": len(ratios)}


def load_helpers():
    path = ROOT / "scripts" / "real_distill_diagnostic.py"
    spec = importlib.util.spec_from_file_location("real_distill_diagnostic", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_sample(sample):
    for key, shape in (("latents", (128, 32, 32)), ("prompt_embeds", (512, 7680)),
                       ("teacher_prompt_embeds", (512, 12288)), ("txt_mask", (512,)),
                       ("teacher_txt_mask", (512,))):
        t = sample.get(key)
        if not torch.is_tensor(t) or tuple(t.shape) != shape or not torch.isfinite(t).all():
            raise ValueError(f"invalid sample tensor {key}")


def compute_terms(dist, batch, seed, full_gradient_norm):
    """One forward: full-student raw vel term (attached) and raw hid term.

    The velocity term is Distiller's own loss over the whole student graph.  The hidden term is
    recomputed through the same projector the training loss uses (student dim -> teacher dim), so
    it is dimensionally valid for the 3072->4096 9B case and matches the real hidden-loss graph;
    it is reduced only over student parameters (projector's own gradient excluded from this ratio).
    """
    device = torch.device(dist.device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _loss, _logs, terms = dist.compute(batch, 0, return_terms=True)
        vel = terms["vel"]
        hid = terms["hid"]
        params = list(dist.student.parameters())
        full = {"vel": full_gradient_norm(vel, params), "hid": full_gradient_norm(hid, params)}
    dist.s_rec.clear()
    dist.teacher_hidden, dist.teacher_attn = {}, {}
    return full


def build_distiller(helpers, student, teacher, size, device):
    cfg = {"distill": {"lambda_vel": 1., "lambda_hid": .5, "lambda_attn": .0, "robust": False,
                      "progressive": False, "attn_k": 0, "student_hidden_layers": STUDENT_LAYERS,
                      "teacher_hidden_layers": TEACHER_LAYERS[size]},
           "teacher": {"embeds_key": EMBEDS_KEY[size], "strict_embeds": True}}
    dist = helpers.SnapshotDistiller(student, teacher, cfg, torch.device(device))
    if dist.s_hidden != STUDENT_LAYERS or dist.t_hidden != TEACHER_LAYERS[size]:
        raise ValueError("student/teacher hidden layers not honoured")
    if dist.attn_layers:
        raise ValueError("attention layers must be disabled for calibration")
    # attn_k=0 -> FeatureRecorder records hidden only; no attention is ever captured or referenced
    return dist


def build_batch(sample, index, seed):
    from ecflux.flux_utils import pack_latents
    batch = {k: torch.stack([sample[k]]) for k in ("latents", "prompt_embeds",
             "teacher_prompt_embeds", "txt_mask", "teacher_txt_mask")}
    rfseed = int(hashlib.sha256(json.dumps([seed, index, 0, "rf"], sort_keys=True).encode()).hexdigest()[:15], 16)
    batch.update(t=torch.tensor([.5]),
                 noise=torch.randn(pack_latents(batch["latents"]).shape,
                                   generator=torch.Generator().manual_seed(rfseed)))
    return batch


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teacher-size", type=int, choices=(4, 9), required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--student", type=Path)
    parser.add_argument("--projectors-init", type=Path, help="strict fitted initialization; not resume")
    parser.add_argument("--mapping", type=Path, help="locked fit-only teacher layer mapping")
    parser.add_argument("--noise-seed", type=int, default=42)
    parser.add_argument("--deadline-utc", help="optional ISO8601 UTC deadline checked per sample")
    args = parser.parse_args()
    if args.mapping is not None:
        from scripts.mapping_protocol import validated_mapping
        mapping = json.loads(args.mapping.read_text())
        if args.teacher_size != 9 or mapping["status"] != "completed" or mapping["student_layers"] != STUDENT_LAYERS:
            parser.error("complete 9B fit-only mapping required")
        TEACHER_LAYERS[9] = validated_mapping(args.mapping, args.repo_root / "outputs/teacher_align_20261207")
    root, prepared, out = args.repo_root.resolve(), args.prepared.resolve(), args.out.resolve()
    if not (prepared / "manifest.json").is_file():
        parser.error("prepared must contain manifest.json")
    if not out.is_absolute() or not out.parent.is_dir():
        parser.error("--out must be an absolute path under an existing parent")
    expected_student = root / "weights/hf_models/ecflux/stage5_main_pruned"
    student_path = (args.student or expected_student).resolve()
    if student_path != expected_student.resolve():
        parser.error("calibration must use the approved PruneOnly initialization")
    if not (student_path / "prune_spec.json").is_file():
        parser.error("student must be a local PruneOnly checkpoint")
    teacher_path = root / "weights" / TEACHER_DIR[args.teacher_size]
    if not teacher_path.is_dir():
        parser.error(f"missing teacher weights: {teacher_path}")
    deadline = None
    if args.deadline_utc:
        deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
        if deadline.tzinfo is None or deadline.utcoffset().total_seconds() != 0:
            parser.error("deadline must explicitly specify UTC")

    helpers = load_helpers()
    manifest = json.loads((prepared / "manifest.json").read_text())
    from scripts.prepare_task1 import digest, validate_sample as strict_validate_sample
    from ecflux.distill.diagnostic_records import content_identity
    if digest(manifest["config"]) != manifest["config_hash"] or digest(manifest["diagnostics"]) != manifest["diagnostics_hash"]:
        raise ValueError("prepared manifest content mismatch")
    dependencies = [student_path / "model.safetensors", student_path / "prune_spec.json",
                    teacher_path / "transformer/config.json", prepared / "manifest.json"]
    dependencies += list((teacher_path / "transformer").glob("*.safetensors"))
    dependencies += [ROOT / name for name in ("scripts/calibrate_teacher_alignment.py", "scripts/real_distill_diagnostic.py",
                     "ecflux/distill/trainer.py", "ecflux/distill/losses.py", "ecflux/flux_utils.py",
                     "ecflux/hooks.py", "ecflux/pruning/prune_ops.py")]
    dependencies += [prepared / f"{i:03d}.pt" for i in SAMPLES]
    if args.mapping is not None:
        dependencies.append(args.mapping)
    if args.projectors_init is not None:
        if args.teacher_size != 9 or not args.projectors_init.is_absolute() or not args.projectors_init.is_file():
            parser.error("P calibration requires absolute existing 9B projector initialization")
        dependencies.append(args.projectors_init)
    sources = content_identity(dependencies)
    pytest_sha = helpers.file_hash(prepared / "manifest.json")
    identity = {"runner": helpers.file_hash(__file__), "teacher_size": args.teacher_size,
                "embeds_key": EMBEDS_KEY[args.teacher_size], "teacher_layers": TEACHER_LAYERS[args.teacher_size],
                "hidden": HIDDEN[args.teacher_size], "student_hidden": STUDENT_LAYERS,
                "init_seeds": list(INIT_SEEDS), "samples": list(SAMPLES), "noise_seed": args.noise_seed,
                "sources": sources,
                "projectors_init": str(args.projectors_init) if args.projectors_init else None,
                "prepared_sha256": pytest_sha, "student": str(student_path), "teacher": str(teacher_path),
                "cfg_hash": hashlib.sha256(json.dumps({"hidden": HIDDEN[args.teacher_size],
                    "layers": TEACHER_LAYERS[args.teacher_size], "embeds": EMBEDS_KEY[args.teacher_size]},
                    sort_keys=True).encode()).hexdigest()}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    out.mkdir(exist_ok=True)
    with (out / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # exclusive single-instance
        own = out / "manifest.json"
        if own.exists():
            existing = json.loads(own.read_text())
            if existing.get("config_hash") != fingerprint:
                raise ValueError("output manifest belongs to a different run/configuration")
        elif any(p.name != ".runner.lock" for p in out.iterdir()):
            raise ValueError("refusing nonempty output without matching manifest")
        atomic_json(own, {"config_hash": fingerprint, "identity": identity})

        records_path = out / "records.jsonl"
        records = helpers.load_committed_records(records_path, repair_tail=True) if records_path.exists() else []
        seen = {r["record_id"] for r in records}
        expected = {f"{s}:{i}" for s in INIT_SEEDS for i in SAMPLES}
        if not seen <= expected or len(seen) != len(records) or any(r.get("config_hash") != fingerprint for r in records):
            raise ValueError("invalid or duplicate resumed records")

        student = helpers.load_model(student_path, pruned=True).to(args.device).train().requires_grad_(True)
        teacher = helpers.load_model(teacher_path).to(args.device).eval().requires_grad_(False)
        # explicit width/embedding guard, never trust a misread config
        t_width = teacher.config.num_attention_heads * teacher.config.attention_head_dim
        t_embed = teacher.config.joint_attention_dim
        if t_width != HIDDEN[args.teacher_size] or t_embed != {4: 7680, 9: 12288}[args.teacher_size]:
            raise ValueError(f"teacher width/embedding mismatch: {t_width}/{t_embed}")
        student.enable_gradient_checkpointing()

        status, dist = "interrupted", None
        try:
            with records_path.open("a") as stream:
                for seed in INIT_SEEDS:
                    torch.manual_seed(seed)  # same teacher-specific config -> same fresh projectors
                    dist = build_distiller(helpers, student, teacher, args.teacher_size, args.device)
                    if args.projectors_init is not None:
                        from ecflux.distill.trainer import initialize_projectors
                        initialize_projectors(dist.projectors, {"projectors_init": str(args.projectors_init),
                                             "projectors_init_sha256": sources[str(args.projectors_init.resolve())]})
                    for index in SAMPLES:
                        rid = f"{seed}:{index}"
                        if rid in seen:
                            continue
                        if deadline is not None and datetime.now(timezone.utc) >= deadline:
                            status = "deadline_stop"; raise StopIteration
                        path = prepared / f"{index:03d}.pt"
                        if helpers.file_hash(path) != path.with_suffix(".pt.sha256").read_text().strip():
                            raise ValueError("prepared sample checksum mismatch")
                        sample = torch.load(path, map_location="cpu", weights_only=True)
                        strict_validate_sample(sample)
                        row = manifest["diagnostics"][index]
                        if any(sample.get(k) != v for k, v in dict(row, source_hash=manifest["source_hash"],
                               config_hash=manifest["config_hash"]).items()):
                            raise ValueError("cached provenance mismatch")
                        batch = build_batch(sample, index, args.noise_seed)
                        full = compute_terms(dist, batch, seed, helpers.full_gradient_norm)
                        if full["vel"] <= 0 or full["hid"] <= 0 or not all(math.isfinite(v) for v in full.values()):
                            raise ValueError(f"non-positive/non-finite full gradient at {rid}")
                        record = {"record_id": rid, "init_seed": seed, "sample": index,
                                  "config_hash": fingerprint, "full_gradient_norm": full,
                                  "ratio": full["vel"] / full["hid"]}
                        stream.write(json.dumps(record, allow_nan=False) + "\n")
                        stream.flush(); os.fsync(stream.fileno()); seen.add(rid); records.append(record)
                    dist.close()
                    dist = None
            status = "completed"
        except StopIteration:
            pass
        finally:
            for r in records:
                for v in r["full_gradient_norm"].values():  # JSON finite guarantee before persist
                    if not math.isfinite(v):
                        raise ValueError("non-finite gradient in committed records")
            if dist is not None:
                dist.close()

        if len(seen) == len(expected):
            calibration = choose_hidden_weight(records, LAMBDA_TARGET)
            summary = {"teacher_size": args.teacher_size, "embeds_key": EMBEDS_KEY[args.teacher_size],
                       "teacher_layers": TEACHER_LAYERS[args.teacher_size], "hidden": HIDDEN[args.teacher_size],
                       "lambda_hid": calibration["weight"], "calibration": calibration,
                       "config_hash": fingerprint, "status": "completed", "records": len(records)}
            atomic_json(out / "summary.json", summary)
        atomic_json(out / "progress.json", {"count": len(seen), "expected": len(expected),
                   "status": status, "config_hash": fingerprint})


if __name__ == "__main__":
    main()
