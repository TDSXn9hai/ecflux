"""Strict post-training diagnostics; no optimizer updates or fresh projection targets."""
import argparse
import copy
from datetime import datetime, timezone
import json
import importlib.metadata
import os
from pathlib import Path
import sys
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ecflux.distill.losses import DistillLoss
from ecflux.distill.diagnostic_records import content_identity
from scripts import real_distill_diagnostic as real
from scripts import prepare_task1 as prepared
from scripts.diagnose_distill import restore_projectors
from ecflux.utils import load_config


def prepare_diagnostic_config(distill_config, optimizer_step):
    raw = copy.deepcopy(distill_config)
    weights = DistillLoss(raw["distill"], None, [], [], []).weights(optimizer_step)
    for key in ("vel", "hid", "attn"):
        raw["distill"]["use_" + key] = True
        raw["distill"]["lambda_" + key] = weights[key]
    raw["distill"].update(progressive=False, robust=False)
    return raw, weights


def capture_config(raw):
    cfg = copy.deepcopy(raw)
    for key in ("vel", "hid", "attn"):
        cfg["distill"]["lambda_" + key] = 1.
    return cfg


class AllRawLoss(DistillLoss):
    def __init__(self, cfg, projectors, student_hidden, teacher_hidden, attn_layers):
        super().__init__(cfg, projectors, student_hidden, teacher_hidden, attn_layers)
        self.raw_loss = DistillLoss(capture_config({"distill": cfg})["distill"],
                                   projectors, student_hidden, teacher_hidden, attn_layers)

    def weights(self, step):
        return self.raw_loss.weights(0) if step == 10**9 else super().weights(step)

    def forward(self, step, *args, return_terms=False, **kwargs):
        _, logs, terms = self.raw_loss(0, *args, return_terms=True, **kwargs)
        weights = super().weights(step)
        total = sum(weights[key] * term for key, term in terms.items())
        logs.update({"w_" + key: value for key, value in weights.items()})
        return (total, logs, terms) if return_terms else (total, logs)


def required_restore(projectors, checkpoint):
    if not (checkpoint / "projectors.pt").is_file():
        raise FileNotFoundError(checkpoint / "projectors.pt")
    source = restore_projectors(projectors, checkpoint)
    if source["mode"] != "checkpoint":
        raise ValueError("fresh projectors are forbidden")
    return source


def validate_teacher_identity(teacher, cfg, manifest, expected, actual):
    if teacher.resolve() != Path(cfg["paths"]["teacher_pipeline"]).resolve() or teacher.resolve() != Path(manifest["config"]["teacher"]).resolve():
        raise ValueError("teacher training/prepared path mismatch")
    if not actual or any(expected.get(path) != digest for path, digest in actual.items()):
        raise ValueError("teacher weight/config identity mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "prepared", "teacher", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--optimizer-step", type=int, required=True, choices=(199, 799))
    parser.add_argument("--seed", type=int, required=True, choices=(42, 43))
    parser.add_argument("--deadline-utc", required=True)
    args = parser.parse_args()
    if any(not p.is_absolute() or not p.is_dir() for p in (args.checkpoint, args.prepared, args.teacher)):
        parser.error("existing absolute source directories required")
    if not args.out.is_absolute() or args.out.exists() or not args.out.parent.is_dir():
        parser.error("new absolute output directory and existing parent required")
    deadline = datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None or deadline.utcoffset().total_seconds() != 0:
        parser.error("explicit UTC deadline required")
    expected_name = "step_200" if args.optimizer_step == 199 else "final"
    if args.checkpoint.name != expected_name:
        raise ValueError("checkpoint position mismatch")
    spec = json.loads((args.checkpoint / "prune_spec.json").read_text())
    cfgpath = args.checkpoint.parent.parent / "config.yaml"
    cfg = load_config(str(cfgpath))
    if cfg["seed"] != args.seed or cfg["distill"] != spec["extra"]["distill"] or cfg["train"]["max_steps"] != 800:
        raise ValueError("training config/seed/checkpoint identity mismatch")
    raw_cfg, weights = prepare_diagnostic_config(cfg, args.optimizer_step)
    manifest_path = args.prepared / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (prepared.digest(manifest["config"]) != manifest["config_hash"]
            or prepared.digest(manifest["diagnostics"]) != manifest["diagnostics_hash"]):
        raise ValueError("prepared manifest content mismatch")
    chosen = []
    for label in ("short", "medium", "long"):
        group = [(i, r) for i, r in enumerate(manifest["diagnostics"]) if r["length_stratum"] == label]
        if len(group) != 16:
            raise ValueError("expected sixteen diagnostic samples per stratum")
        chosen.extend(group[:2])
    samples, files = [], [manifest_path, cfgpath, args.checkpoint / "prune_spec.json",
                         args.checkpoint / "model.safetensors", args.checkpoint / "projectors.pt"]
    for i, row in chosen:
        path = args.prepared / f"{i:03d}.pt"
        if path.is_symlink() or prepared.sha_file(path) != path.with_suffix(".pt.sha256").read_text().strip():
            raise ValueError("prepared sample checksum mismatch")
        sample = torch.load(path, map_location="cpu", weights_only=True)
        if any(sample.get(k) != v for k, v in dict(row, source_hash=manifest["source_hash"],
                                                  config_hash=manifest["config_hash"]).items()):
            raise ValueError("prepared sample provenance mismatch")
        prepared.validate_sample(sample)
        samples.append((i, row, sample))
        files.extend([path, path.with_suffix(".pt.sha256")])
    code_root = Path(__file__).resolve().parents[1]
    files += [code_root / name for name in ("scripts/task1_posttrain_diagnostic.py",
               "scripts/real_distill_diagnostic.py", "scripts/diagnose_distill.py", "scripts/prepare_task1.py",
               "ecflux/distill/losses.py", "ecflux/distill/trainer.py", "ecflux/distill/diagnostics.py",
               "ecflux/hooks.py", "ecflux/flux_utils.py", "ecflux/pruning/prune_ops.py",
               "ecflux/utils.py", "ecflux/distill/diagnostic_records.py")]
    files += [code_root / "configs/distill.yaml", code_root / "configs/base.yaml"]
    teacher_root = args.teacher / "transformer"
    teacher_files = list(teacher_root.glob("*.safetensors")) + [teacher_root / "config.json"]
    teacher_sources = content_identity(teacher_files)
    teacher_reference = args.prepared.parent / "real_diagnostics/dependency_sha256.json"
    expected_teacher = json.loads(teacher_reference.read_text())
    validate_teacher_identity(args.teacher, cfg, manifest, expected_teacher, teacher_sources)
    files += teacher_files + [teacher_reference]
    identity = {"sources": content_identity(files), "weights": weights,
                "resolved_training_config": cfg, "diagnostic_config": raw_cfg,
                "software": {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "transformers")},
                "checkpoint": str(args.checkpoint), "optimizer_step": args.optimizer_step,
                "training_seed": args.seed, "diagnostic_input_seed": 42,
                "sample_indices": [i for i, _, _ in samples], "robust": False, "t": .5}
    args.out.mkdir()
    real.atomic_json(args.out / "manifest.json", identity)
    count, dist, status = 0, None, "interrupted"
    try:
        if datetime.now(timezone.utc) >= deadline:
            status = "deadline_stop"
            return
        student = real.load_model(args.checkpoint, True).to("cuda").train().requires_grad_(True)
        teacher = real.load_model(args.teacher).to("cuda").eval().requires_grad_(False)
        student.enable_gradient_checkpointing()
        dist = real.SnapshotDistiller(student, teacher, capture_config(raw_cfg), torch.device("cuda"))
        dist.cfg = raw_cfg
        dist.loss = AllRawLoss(raw_cfg["distill"], dist.projectors, dist.s_hidden, dist.t_hidden, dist.attn_layers)
        source = required_restore(dist.projectors, args.checkpoint)
        source["training_status"] = "V-untrained" if cfg["distill"].get("use_hid") is False else "checkpoint-restored"
        selected = real.subset(student)
        with (args.out / "records.jsonl").open("x") as stream:
            for i, row, sample in samples:
                if datetime.now(timezone.utc) >= deadline:
                    status = "deadline_stop"
                    return
                batch = {k: sample[k].unsqueeze(0) for k in (
                         "latents", "prompt_embeds", "teacher_prompt_embeds", "txt_mask", "teacher_txt_mask")}
                rfseed = int(real.digest([42, i, 0, "rf"])[:15], 16)
                batch.update(t=torch.tensor([.5]), noise=torch.randn(
                    real.pack_latents(batch["latents"]).shape, generator=torch.Generator().manual_seed(rfseed)))
                report = real.diagnose(dist, batch, selected, int(real.digest([42, i, .5, 0, "robust"])[:15], 16), full=True)
                report.update(sample=i, stratum=row["length_stratum"], projector_source=source,
                              optimizer_step=args.optimizer_step, training_seed=args.seed)
                report["weighted_full_gradient_norm"] = {k: v * weights[k] for k, v in report["full_gradient_norm"].items()}
                stream.write(json.dumps(report, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                count += 1
                real.atomic_json(args.out / "progress.json", {"status": "running", "count": count, "expected": 6})
        status = "completed"
    finally:
        if dist is not None:
            dist.close()
        real.atomic_json(args.out / "progress.json", {"status": status, "count": count, "expected": 6})


if __name__ == "__main__":
    main()
