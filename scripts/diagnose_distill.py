"""Offline, read-only loss diagnostics. No optimizer, text model or checkpoint save."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys

# Set before importing Hugging Face libraries; IDs are never accepted as paths.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from ecflux.distill.diagnostics import attention_padding_report, gradient_report, token_alignment_report


def local_directory(path):
    if path is None or not Path(path).is_dir():
        raise ValueError(f"an existing local directory is required: {path}")
    return str(Path(path).resolve())


def load_tokenizer(path):
    from transformers import AutoTokenizer

    root = Path(local_directory(path))
    root = root / "tokenizer" if (root / "tokenizer").is_dir() else root
    return AutoTokenizer.from_pretrained(str(root), local_files_only=True, trust_remote_code=False)


def load_model(path):
    from diffusers import Flux2Transformer2DModel
    from ecflux.pruning.prune_ops import load_pruned_transformer

    root = Path(local_directory(path))
    if (root / "prune_spec.json").is_file():
        return load_pruned_transformer(str(root), dtype=torch.float32).cpu()
    root = root / "transformer" if (root / "transformer").is_dir() else root
    return Flux2Transformer2DModel.from_pretrained(
        str(root), local_files_only=True, torch_dtype=torch.float32).cpu()


def sample_parameters(model, budget):
    """Whole small weight tensors, round-robin across early/middle/late blocks."""
    from ecflux.hooks import block_map

    bm = block_map(model)
    groups = {(kind, region): [] for kind in ("double", "single") for region in range(3)}
    for name, parameter in model.named_parameters():
        match = re.match(r"(transformer_blocks|single_transformer_blocks)\.(\d+)\.", name)
        if not match or not name.endswith("weight") or parameter.ndim < 2:
            continue
        kind = "double" if match[1] == "transformer_blocks" else "single"
        position = int(match[2])
        region = min(2, 3 * position // max(1, len(bm[kind])))
        groups[kind, region].append((name, parameter, position, bm[kind][position]))
    for values in groups.values():
        kind, region = next(key for key, group in groups.items() if group is values)
        anchor = (0, (len(bm[kind]) - 1) // 2, len(bm[kind]) - 1)[region]
        values.sort(key=lambda entry: (entry[1].numel(), abs(entry[2] - anchor), entry[0]))
    selected, coverage, used = [], [], 0
    while any(groups.values()):
        for (kind, region), values in groups.items():
            if not values:
                continue
            name, parameter, position, original = values.pop(0)
            if used + parameter.numel() <= budget:
                selected.append((name, parameter))
                coverage.append({"name": name, "kind": kind, "region": ("early", "middle", "late")[region],
                                 "position": position, "original_layer": original, "numel": parameter.numel()})
                used += parameter.numel()
    if not selected:
        raise ValueError("max-parameters budget cannot fit a whole block weight tensor")
    ranges = {}
    for kind in bm:
        positions = [entry["position"] for entry in coverage if entry["kind"] == kind]
        ranges[kind] = {"depth": len(bm[kind]), "min_position": min(positions) if positions else None,
                        "max_position": max(positions) if positions else None,
                        "regions": sorted({entry["region"] for entry in coverage if entry["kind"] == kind})}
    total = sum(p.numel() for p in model.parameters())
    return selected, {"budget_numel": budget, "selected_numel": used, "model_numel": total,
                      "fraction": used / total, "tensors": coverage, "layer_ranges": ranges,
                      "method": "whole small weight tensors, round-robin double/single early/middle/late; no partial tensors"}


def restore_projectors(projectors, student_path):
    """Restore trained targets when available; disclose fresh initialization otherwise."""
    path = Path(student_path) / "projectors.pt" if student_path else None
    if path is not None and path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        projectors.load_state_dict(state, strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"mode": "checkpoint", "path": str(path), "sha256": digest,
                "validation": "strict layer-key and tensor-shape match"}
    return {"mode": "fresh", "path": None,
            "note": "No checkpoint projectors: newly initialized hidden-alignment target; not trained-projector diagnostics."}


def json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def run_models(args):
    from ecflux.distill.trainer import Distiller
    from ecflux.flux_utils import tiny_transformer

    if args.tiny:
        student = tiny_transformer(seed=args.seed)
        teacher = tiny_transformer(num_layers=8, num_single_layers=24, heads=6,
                                   joint_dim=48, seed=args.seed + 1)
    else:
        student = load_model(args.student or args.student_pipeline)
        teacher = load_model(args.teacher_pipeline)
    device = torch.device(args.device)
    student.cpu().train().requires_grad_(True)
    teacher.cpu().eval().requires_grad_(False)
    # One complete hidden projector is the minimum useful separate diagnostic.
    projector_minimum = (student.config.num_attention_heads * student.config.attention_head_dim
                         * teacher.config.num_attention_heads * teacher.config.attention_head_dim)
    selected, selection = sample_parameters(student, args.max_parameters - projector_minimum)
    selected_ids = {id(p) for _, p in selected}
    if not args.tiny:
        for p in student.parameters():
            p.requires_grad_(id(p) in selected_ids)
    student.to(device)
    teacher.to(device)
    if args.gradient_checkpointing:
        student.enable_gradient_checkpointing()
    cfg = {"distill": {"use_vel": True, "use_hid": True, "use_attn": True,
                       "lambda_vel": 1.0, "lambda_hid": 0.5, "lambda_attn": 0.1,
                       "progressive": True, "ramp_start": 1000, "ramp_end": 5000,
                       "robust": False, "attn_k": 2, "attn_query_stride": 2},
           "teacher": {"embeds_key": "teacher_prompt_embeds"}}

    class DiagnosticDistiller(Distiller):
        def teacher_targets(self, fb, batch):
            result = super().teacher_targets(fb, batch)
            self.diagnostic_teacher_hidden = result[1]
            self.diagnostic_teacher_attn = result[2]
            return result

    dist = None
    try:
        dist = DiagnosticDistiller(student, teacher, cfg, device)
        projector_source = restore_projectors(dist.projectors, None if args.tiny else (args.student or args.student_pipeline))
        projector_budget = args.max_parameters - selection["selected_numel"]
        projectors, projector_numel = [], 0
        for name, p in sorted(dist.projectors.named_parameters(), key=lambda x: (x[1].numel(), x[0])):
            if projector_numel + p.numel() <= projector_budget:
                projectors.append(("projectors." + name, p))
                projector_numel += p.numel()
        if not projectors:
            raise ValueError("max-parameters budget cannot fit a whole projector tensor")
        projector_ids = {id(p) for _, p in projectors}
        if not args.tiny:
            for p in dist.projectors.parameters():
                p.requires_grad_(id(p) in projector_ids)
        if args.batch_file:
            batch = torch.load(args.batch_file, map_location="cpu", weights_only=True)
            if not isinstance(batch, dict):
                raise ValueError("batch-file must contain a dictionary of preencoded tensors")
            for key in ("latents", "prompt_embeds", "teacher_prompt_embeds"):
                if key not in batch or not torch.is_tensor(batch[key]):
                    raise ValueError(f"batch-file requires tensor {key}")
            if batch["latents"].ndim == 3:
                batch = {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in batch.items()}
            if batch["latents"].ndim != 4 or batch["prompt_embeds"].ndim != 3 or batch["teacher_prompt_embeds"].ndim != 3:
                raise ValueError("expected batched latents B,C,H,W and embeddings B,T,D")
            source = "preencoded batch-file (provenance supplied by caller; not inferred to be training data)"
        else:
            length = min(args.max_length, 16)
            batch = {"latents": torch.randn(1, student.config.in_channels, 4, 4),
                     "prompt_embeds": torch.randn(1, length, student.config.joint_attention_dim),
                     "teacher_prompt_embeds": torch.randn(1, length, teacher.config.joint_attention_dim)}
            source = "synthetic random latents and embeddings; no training/validation images"
        for key, dim in (("prompt_embeds", student.config.joint_attention_dim),
                         ("teacher_prompt_embeds", teacher.config.joint_attention_dim)):
            if batch[key].shape[-1] != dim:
                raise ValueError(f"{key} embedding width does not match model")
        step = max(args.step, cfg["distill"]["ramp_end"])
        generator = torch.Generator(device="cpu").manual_seed(args.seed)
        loss, logs, terms = dist.compute(batch, step, generator, return_terms=True)
        hidden_shapes = [{"student_layer": sn, "teacher_layer": tn,
                          "student_shape": list(dist.s_rec.hidden[sn].shape),
                          "teacher_shape": list(dist.diagnostic_teacher_hidden[tn].shape)}
                         for sn, tn in zip(dist.s_hidden, dist.t_hidden)]
        padding = {}
        sm, tm = batch.get("txt_mask"), batch.get("teacher_txt_mask")
        if sm is not None and tm is not None:
            for layer in dist.attn_layers:
                padding[str(layer)] = attention_padding_report(
                    dist.s_rec.attn[layer], dist.diagnostic_teacher_attn[layer], sm, tm)
        padding_note = "provided masks" if padding else "not evaluated: both txt_mask and teacher_txt_mask are required; no fabricated masks"
        weights = dist.loss.weights(step)
        student_report = gradient_report(terms, selected, weights)
        projector_report = gradient_report(terms, projectors, weights)
        return {"gradient": student_report, "projector_gradient": projector_report,
                "loss": float(loss.detach()), "logs": logs, "hidden_alignment": hidden_shapes,
                "attention_alignment": [{"layer": layer,
                    "student_shape": list(dist.s_rec.attn[layer].shape),
                    "teacher_shape": list(dist.diagnostic_teacher_attn[layer].shape)} for layer in dist.attn_layers],
                "attention_padding": padding,
                "metadata": {"mode": "tiny_random" if args.tiny else "local_models", "input_source": source,
                    "seed": args.seed, "device": str(device), "requested_step": args.step, "step": step,
                    "gradient_checkpointing": args.gradient_checkpointing,
                    "student_selection": selection, "projector_selected_numel": projector_numel,
                    "projector_source": projector_source,
                    "total_sampled_numel": selection["selected_numel"] + projector_numel,
                    "max_parameters": args.max_parameters,
                    "freeze_unselected": not args.tiny,
                    "graph_note": "Real mode freezes unselected student/projector parameters to limit memory: selected-coordinate derivatives remain the measured quantities, but graph retention/checkpoint execution and memory differ from all-parameters training. Tiny leaves all parameters trainable. Norms are subsets, not full-model norms.",
                    "padding_note": padding_note, "text_models_loaded": False,
                    "optimizer_steps": 0, "teacher_requires_grad": False}}
    finally:
        if dist is not None:
            dist.close()
            dist.s_rec.clear()
            dist.diagnostic_teacher_hidden = {}
            dist.diagnostic_teacher_attn = {}
        if args.gradient_checkpointing:
            student.disable_gradient_checkpointing()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tiny", action="store_true")
    modes.add_argument("--tokens-only", action="store_true")
    parser.add_argument("--student")
    parser.add_argument("--student-pipeline")
    parser.add_argument("--teacher-pipeline")
    parser.add_argument("--batch-file")
    parser.add_argument("--prompt", action="append", help="repeat for multiple prompts")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-parameters", type=int, default=100000)
    parser.add_argument("--step", type=int, default=5000)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.max_length < 1 or args.max_parameters < 1:
        parser.error("max-length and max-parameters must be positive")
    if Path(args.out).exists():
        raise FileExistsError(args.out)
    if not Path(args.out).parent.is_dir():
        raise FileNotFoundError(Path(args.out).parent)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    prompts = args.prompt or ["a red cube", "two cats sitting beside a window"]
    if args.tokens_only:
        if args.batch_file or args.student or args.gradient_checkpointing:
            parser.error("tokens-only accepts tokenizer/pipeline paths, not model/batch/checkpoint options")
        report = {"token_alignment": token_alignment_report(
            load_tokenizer(args.student_pipeline), load_tokenizer(args.teacher_pipeline), prompts, args.max_length),
            "metadata": {"mode": "tokens_only", "text_models_loaded": False, "models_loaded": False}}
    else:
        if args.tiny and (args.student or args.student_pipeline or args.teacher_pipeline):
            parser.error("tiny uses only randomly initialized models; do not provide model paths")
        report = run_models(args)
    payload = json.dumps(json_safe(report), indent=2, ensure_ascii=False, allow_nan=False)
    with open(args.out, "x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(f"diagnostic report: {args.out}")


if __name__ == "__main__":
    main()
