"""Train one round-2 RF or OCAT arm, or validate its frozen inputs on CPU with --preflight."""

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
import fcntl
from functools import partial
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import time
from types import SimpleNamespace
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
import yaml
from safetensors import safe_open

from ecflux.distill.ocat import (
    GLOBAL_BATCH, MICRO_BATCH, OCAT_LAMBDA, OCAT_TAU, STEPS, WORLD_SIZE,
    PairedMicrobatchPlan, backward_microbatch, prepare_paired_fm_batch,
)

OPTIMIZER = "AdamW8bit"
SAVE_EVERY = 100
RESOLUTION = 512
SEQUENCE_LENGTH = 512


def json_text(value):
    return json.dumps(value, sort_keys=True, allow_nan=False) + "\n"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def atomic_file(path, mode):
    temp = path.with_name(path.name + ".tmp")
    with temp.open(mode) as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def write_text(path, text):
    with atomic_file(path, "w") as stream:
        stream.write(text)


def read_dataset(path, seed):
    raw = path.read_bytes()
    pair_ids, rows = [], []
    inventory = hashlib.sha256()
    for number, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number} must contain a JSON object")
        image, caption, pair_id = row.get("image"), row.get("caption"), row.get("pair_id")
        if not all(isinstance(value, str) and value.strip() for value in (image, caption)):
            raise ValueError(f"{path}:{number} requires a nonempty image path and caption")
        if pair_id is not None and not (type(pair_id) is int or isinstance(pair_id, str) and pair_id.strip()):
            raise ValueError(f"{path}:{number} has an invalid pair_id")
        image_path = path.parent / image
        info = image_path.stat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError(f"{path}:{number} requires a nonempty local image file: {image_path}")
        inventory.update(json_text([image, info.st_size, info.st_mtime_ns]).encode())
        pair_ids.append(pair_id)
        rows.append(((info.st_dev, info.st_ino), caption))
    if len(pair_ids) != STEPS * GLOBAL_BATCH:
        raise ValueError(f"{path} contains {len(pair_ids)} rows and requires exactly {STEPS * GLOBAL_BATCH}")
    plan = PairedMicrobatchPlan(seed, pair_ids)
    if any(rows[a][0] == rows[b][0] or rows[a][1] == rows[b][1] for a, b in plan.pairs):
        raise ValueError("Each counterfactual pair requires two distinct image files and captions")
    return plan, hashlib.sha256(raw).hexdigest(), inventory.hexdigest()


def encoder_files(pipeline):
    files = []
    for component, basename in (("text_encoder", "model"), ("vae", "diffusion_pytorch_model")):
        directory = pipeline / component
        single = directory / f"{basename}.safetensors"
        files.append(directory / "config.json")
        if single.is_file():
            files.append(single)
        else:
            index = directory / f"{basename}.safetensors.index.json"
            shards = sorted(set(read_json(index)["weight_map"].values()))
            if not shards or any(Path(name).name != name or not name.endswith(".safetensors") for name in shards):
                raise ValueError(f"Invalid local shard index: {index}")
            files.extend([index, *(directory / name for name in shards)])
    tokenizer = pipeline / "tokenizer"
    files.extend(path for path in sorted(tokenizer.iterdir()) if path.is_file())
    for name in ("tokenizer_config.json", "tokenizer.json"):
        if not (tokenizer / name).is_file():
            raise FileNotFoundError(tokenizer / name)
    return files


def frozen_inputs(args):
    data_path = args.out / "data/train.jsonl"
    pipeline = args.repo_root / "weights/FLUX.2-klein-base-4B"
    student = args.repo_root / "weights/hf_models/ecflux/stage5_main_pruned"
    plan, data_sha, image_inventory_sha = read_dataset(data_path, args.seed)
    config = {
        "arm": args.arm, "seed": args.seed, "student": str(student), "dtype": "bf16",
        "paths": {"student_pipeline": str(pipeline)},
        "data": {"mode": "online", "sources": [str(data_path)], "resolution": RESOLUTION,
                 "max_sequence_length": SEQUENCE_LENGTH},
        "timesteps": {"mode": "uniform", "shift": 1.0},
        "objective": {"regression": "per_image_mse", "synthetic_fraction": 0.2,
                      "shared_pair_noise_and_t": True, "swap_text": args.arm == "OCAT",
                      "lambda": OCAT_LAMBDA, "tau": OCAT_TAU},
        "train": {"max_steps": STEPS, "global_batch_size": GLOBAL_BATCH, "micro_batch_size": MICRO_BATCH,
                  "world_size": WORLD_SIZE, "lr": 1e-5, "warmup_steps": 80, "weight_decay": 0.01,
                  "betas": [0.9, 0.999], "gradient_checkpointing": True, "mixed_precision": "bf16",
                  "max_grad_norm": 1.0, "optimizer": OPTIMIZER, "use_8bit_adam": True,
                  "save_every": SAVE_EVERY, "log_every": 1},
    }
    model_path, spec_path = student / "model.safetensors", student / "prune_spec.json"
    spec = read_json(spec_path)
    if not {"base_config", "double", "single"} <= spec.keys():
        raise ValueError(f"Invalid PruneOnly structure at {spec_path}")
    with safe_open(model_path, framework="pt", device="cpu") as weights:
        if not weights.keys():
            raise ValueError(f"Empty checkpoint at {model_path}")
    encoders = {}
    for path in encoder_files(pipeline):
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt", device="cpu") as weights:
                if not weights.keys():
                    raise ValueError(f"Empty encoder checkpoint at {path}")
        encoders[str(path.relative_to(pipeline))] = sha256(path)
    inputs = {"config": config, "data_sha256": data_sha, "image_inventory_sha256": image_inventory_sha,
              "images": len(plan.pair_ids), "synthetic_pairs": len(plan.pairs),
              "student_sha256": sha256(model_path), "spec_sha256": sha256(spec_path),
              "encoder_sha256": encoders, "stochastic_plan": plan.state_dict(),
              "versions": {pkg: metadata.version(pkg) for pkg in
                           ("torch", "torchvision", "transformers", "diffusers", "bitsandbytes")}}
    return inputs, plan


def read_updates(path):
    if not path.exists():
        return [], False
    raw = path.read_bytes()
    partial_line = bool(raw and not raw.endswith(b"\n"))
    lines = raw.splitlines()
    # A process killed during append may leave the last record incomplete.
    return [json.loads(line) for line in (lines[:-1] if partial_line else lines)], partial_line


def check_metric_prefix(rows, steps):
    if len(rows) != steps or any(row["step"] != step or row["optimizer"] != OPTIMIZER
                                 for step, row in enumerate(rows)):
        raise ValueError(f"Metrics do not cover the {steps} checkpointed updates with {OPTIMIZER}")


def validate_export(final, inputs, input_id, metrics_path):
    receipt = read_json(final / "export.json")
    if (receipt["input_sha256"] != input_id or receipt["steps"] != STEPS or
            receipt["optimizer"] != OPTIMIZER or receipt["arm"] != inputs["config"]["arm"] or
            receipt["seed"] != inputs["config"]["seed"]):
        raise ValueError(f"Final checkpoint receipt identity differs: {final}")
    metrics, tail = read_updates(metrics_path)
    check_metric_prefix(metrics, STEPS)
    swapped_pairs = inputs["synthetic_pairs"] if receipt["arm"] == "OCAT" else 0
    if (tail or sum(row["synthetic_images"] for row in metrics) != 2 * inputs["synthetic_pairs"] or
            sum(row["swapped_pairs"] for row in metrics) != swapped_pairs or
            receipt["metrics_sha256"] != sha256(metrics_path)):
        raise ValueError(f"Final checkpoint metrics differ: {metrics_path}")
    attempts_path = metrics_path.with_name("update_attempts.jsonl")
    if receipt["attempts_sha256"] != sha256(attempts_path):
        raise ValueError(f"Final checkpoint timing log differs: {attempts_path}")
    model, spec = final / "model.safetensors", final / "prune_spec.json"
    if receipt["sha256"] != sha256(model) or receipt["spec_sha256"] != sha256(spec):
        raise ValueError(f"Final checkpoint checksum differs: {final}")
    base = Path(inputs["config"]["student"])
    base_spec, final_spec = read_json(base / spec.name), read_json(spec)
    if any(base_spec[key] != final_spec[key] for key in ("base_config", "double", "single")):
        raise ValueError(f"Final checkpoint structure differs: {final}")
    if final_spec["extra"]["input_sha256"] != input_id:
        raise ValueError(f"Final checkpoint input identity differs: {final}")
    with safe_open(base / model.name, framework="pt", device="cpu") as initial, \
         safe_open(model, framework="pt", device="cpu") as trained:
        if initial.keys() != trained.keys() or any(
            initial.get_slice(key).get_shape() != trained.get_slice(key).get_shape() or
            trained.get_slice(key).get_dtype() != "BF16" for key in initial.keys()
        ):
            raise ValueError(f"Final checkpoint tensor shapes or BF16 dtypes differ: {final}")
    return receipt


def existing_export(root, inputs, input_id):
    if (root / "training/final").is_dir():
        receipt = validate_export(root / "training/final", inputs, input_id, root / "training/train_metrics.jsonl")
        if (root / "completed.json").exists() and read_json(root / "completed.json") != receipt:
            raise ValueError(f"Completion receipt differs from final export: {root}")
        return receipt
    if (root / "completed.json").exists() or (root / "training/final").exists():
        raise ValueError(f"Completed run has no final checkpoint directory: {root}")
    return None


def check_inputs(root, inputs):
    manifest, config = root / "training_inputs.json", root / "config.yaml"
    if manifest.exists() and read_json(manifest) != inputs:
        raise ValueError(f"Frozen training inputs differ: {manifest}")
    if config.exists() and yaml.safe_load(config.read_text()) != inputs["config"]:
        raise ValueError(f"Frozen configuration differs: {config}")


def resume_step(path, input_id):
    if not path.exists():
        return 0
    state = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    step = state["step"]
    if state["input_sha256"] != input_id or state["optimizer"] != OPTIMIZER or not 0 <= step <= STEPS:
        raise ValueError(f"Incompatible resume checkpoint: {path}")
    return step


def save_resume(path, input_id, step, student, opt, sched):
    state = {"input_sha256": input_id, "step": step, "optimizer": type(opt).__name__,
             "student": student.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}
    with atomic_file(path, "wb") as stream:
        torch.save(state, stream)


def recover_metrics(training, start):
    metrics_path = training / "train_metrics.jsonl"
    metrics, tail = read_updates(metrics_path)
    check_metric_prefix(metrics[:start], start)
    if tail or len(metrics) != start:
        write_text(metrics_path, "".join(map(json_text, metrics[:start])))
    attempts_path = training / "update_attempts.jsonl"
    attempts, tail = read_updates(attempts_path)
    if tail:
        write_text(attempts_path, "".join(map(json_text, attempts)))


def timing_summary(attempts):
    session_seconds = {}
    update_seconds = 0.0
    updates = 0
    for row in attempts:
        session = row["attempt"]
        session_seconds[session] = max(session_seconds.get(session, 0.0), row["attempt_elapsed_seconds"])
        if "step" in row:
            update_seconds += row["gpu_seconds"]
            updates += 1
    wall = sum(session_seconds.values())
    return {"wall_seconds": wall, "gpu_count": WORLD_SIZE, "gpu_seconds": WORLD_SIZE * wall,
            "update_gpu_seconds": update_seconds, "executed_updates": updates}


def export_final(root, student, inputs, input_id):
    from ecflux.pruning.prune_ops import save_pruned_transformer

    training = root / "training"
    metrics_path = training / "train_metrics.jsonl"
    metrics, partial_line = read_updates(metrics_path)
    check_metric_prefix(metrics, STEPS)
    if partial_line:
        raise ValueError(f"Incomplete final metric record: {metrics_path}")
    stage = training / "final.tmp"
    if stage.exists():
        shutil.rmtree(stage)
    save_pruned_transformer(student, str(stage), extra={"round2": inputs["config"]["objective"],
                                                        "input_sha256": input_id})
    attempts_path = training / "update_attempts.jsonl"
    attempts, tail = read_updates(attempts_path)
    if tail:
        raise ValueError("Incomplete update-attempt record")
    receipt = {"steps": STEPS, "arm": inputs["config"]["arm"], "seed": inputs["config"]["seed"],
               "optimizer": OPTIMIZER, "input_sha256": input_id,
               "sha256": sha256(stage / "model.safetensors"), "spec_sha256": sha256(stage / "prune_spec.json"),
               "metrics_sha256": sha256(metrics_path), "attempts_sha256": sha256(attempts_path),
               "committed_update_gpu_seconds": sum(row["gpu_seconds"] for row in metrics),
               **timing_summary(attempts)}
    write_text(stage / "export.json", json_text(receipt))
    validate_export(stage, inputs, input_id, metrics_path)
    stage.rename(training / "final")
    write_text(root / "completed.json", json_text(receipt))


def launch_rank():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    rank = os.environ.get("LOCAL_RANK")
    if len(visible) != WORLD_SIZE or set(visible) not in ({"1", "2"}, {"3", "4"}):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the 1,2 or 3,4 GPU pair")
    if (rank not in ("0", "1") or os.environ.get("RANK") != rank or
            os.environ.get("WORLD_SIZE") != "2" or os.environ.get("LOCAL_WORLD_SIZE") != "2"):
        raise ValueError("Launch with torchrun --standalone --nproc-per-node=2 on one node")
    return int(rank), visible


def metric_row(step, lr, opt, grad_norm, arm, attempt, visible, ranks):
    real_gt, synthetic_gt, swap, penalty, wins, synthetic_images = map(sum, zip(*(r[0] for r in ranks)))
    real_images = GLOBAL_BATCH - synthetic_images
    swapped_images = synthetic_images if arm == "OCAT" else 0
    return {"step": step, "optimizer": type(opt).__name__, "lr": lr,
            "loss_gt": (real_gt + synthetic_gt) / GLOBAL_BATCH, "loss_gt_real": real_gt / real_images,
            "loss_gt_synthetic": synthetic_gt / synthetic_images, "synthetic_images": synthetic_images,
            "loss_swap": swap / swapped_images if swapped_images else None,
            "swap_minus_matched": (swap - synthetic_gt) / swapped_images if swapped_images else None,
            "pair_win_rate": 2 * wins / swapped_images if swapped_images else None,
            "swapped_pairs": swapped_images // 2, "loss_ocat_penalty": penalty / GLOBAL_BATCH,
            "loss_total": (real_gt + synthetic_gt + penalty) / GLOBAL_BATCH,
            "grad_norm_before_clip": grad_norm,
            "attempt": attempt, "visible_devices": visible,
            "step_seconds": max(r[1] for r in ranks), "gpu_seconds": sum(r[1] for r in ranks),
            "rank_step_seconds": [r[1] for r in ranks], "peak_mem_gb": max(r[2] for r in ranks),
            "rank_peak_mem_gib": [r[2] for r in ranks], "rank_peak_reserved_gib": [r[3] for r in ranks]}


def restore_student(config, state):
    from ecflux.flux_utils import load_transformer

    student = load_transformer(config["student"], dtype=torch.bfloat16)
    if state is not None:
        student.load_state_dict(state.pop("student"), strict=True, assign=True)
    return student


def train(root, inputs, plan, input_id, start, rank, visible, deadline):
    from ecflux.data import build_train_data
    from ecflux.distill.trainer import _all_reduce_grads
    from ecflux.utils import build_optimizer, build_scheduler, seed_everything

    cfg = inputs["config"]
    training = root / "training"
    checkpoint = training / "resume.pt"
    attempt = uuid.uuid4().hex if rank == 0 else None
    gpu_started = time.perf_counter()
    if torch.cuda.device_count() != WORLD_SIZE:
        raise RuntimeError("The specified CUDA mask must expose exactly two GPUs")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"GPU {visible[rank]} does not support native BF16")
    free, total = torch.cuda.mem_get_info(device)
    print(f"rank {rank} GPU {visible[rank]}: {free / 2**30:.1f}/{total / 2**30:.1f} GiB free", flush=True)
    nccl = dist.new_group(backend="nccl", timeout=timedelta(minutes=10), device_id=device)
    grad_group = SimpleNamespace(all_reduce=partial(dist.all_reduce, group=nccl))
    seed_everything(cfg["seed"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True) if start else None
    student = restore_student(cfg, state).train().requires_grad_(True).to(device)
    params = list(student.parameters())
    student.enable_gradient_checkpointing()
    opt = build_optimizer(params, cfg["train"])
    if type(opt).__name__ != OPTIMIZER:
        raise RuntimeError(f"Expected {OPTIMIZER}, constructed {type(opt).__name__}")
    sched = build_scheduler(opt, STEPS, cfg["train"]["warmup_steps"])
    if state is not None:
        opt.load_state_dict(state.pop("opt"))
        sched.load_state_dict(state["sched"])
        del state
    dataset, encoder, collate = build_train_data(cfg, device, torch.bfloat16)
    encoder.vae.requires_grad_(False)
    if sha256(Path(cfg["data"]["sources"][0])) != inputs["data_sha256"]:
        raise ValueError("Training manifest changed after preflight")
    dist.barrier()
    stop = torch.zeros((), dtype=torch.int32, device="cpu")
    cutoff = deadline.timestamp()
    completed = start
    streams = nullcontext((None, None)) if rank else update_streams(training)
    with streams as (metrics, attempts):
        for step in range(start, STEPS):
            if rank == 0:
                stop.fill_(time.time() >= cutoff)
            dist.broadcast(stop, src=0)
            if stop.item():
                break
            started = time.perf_counter()
            torch.cuda.reset_peak_memory_stats(device)
            stats = torch.zeros(5, device=device)
            synthetic_images = 0
            for slot in range(rank, plan.micro_count, WORLD_SIZE):
                indices = plan.batch_indices(step, slot)
                synthetic = plan.pair_ids[indices[0]] is not None
                synthetic_images += MICRO_BATCH * synthetic
                rf, _ = plan.generators(step, slot)
                batch = encoder(collate([dataset[index] for index in indices]))
                fb = prepare_paired_fm_batch(batch, device, torch.bfloat16, rf, synthetic, cfg["timesteps"])
                stats += backward_microbatch(student, fb, synthetic, cfg["arm"], plan.micro_count)
                del batch, fb
            if any(param.grad is None for param in params):
                raise RuntimeError("Full PruneOnly must produce a gradient for every trainable parameter on each rank")
            _all_reduce_grads(grad_group, params)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg["train"]["max_grad_norm"], error_if_nonfinite=True)
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            local = ([*stats.tolist(), synthetic_images], elapsed, torch.cuda.max_memory_allocated(device) / 2**30,
                     torch.cuda.max_memory_reserved(device) / 2**30)
            ranks = [None] * WORLD_SIZE if rank == 0 else None
            dist.gather_object(local, ranks, dst=0)
            completed = step + 1
            if rank == 0:
                row = metric_row(step, lr, opt, float(grad_norm), cfg["arm"], attempt, visible, ranks)
                row["attempt_elapsed_seconds"] = time.perf_counter() - gpu_started
                line = json_text(row)
                attempts.write(line)
                metrics.write(line)
                if step % 10 == 0 or completed == STEPS:
                    print(line, end="", flush=True)
            if completed % SAVE_EVERY == 0:
                if rank == 0:
                    os.fsync(attempts.fileno())
                    os.fsync(metrics.fileno())
                    save_resume(checkpoint, input_id, completed, student, opt, sched)
                dist.barrier()

        if rank == 0:
            if start < completed < STEPS and completed % SAVE_EVERY:
                os.fsync(attempts.fileno())
                os.fsync(metrics.fileno())
                save_resume(checkpoint, input_id, completed, student, opt, sched)
            attempts.write(json_text({"attempt": attempt, "attempt_elapsed_seconds": time.perf_counter() - gpu_started,
                                      "event": "training_stopped", "visible_devices": visible}))
            os.fsync(attempts.fileno())
            if completed < STEPS:
                rows, _ = read_updates(training / "update_attempts.jsonl")
                write_text(training / "deadline_stop.json", json_text({"step": completed,
                                    "deadline_utc": deadline.isoformat(), **timing_summary(rows)}))
    dist.barrier()
    dist.destroy_process_group(nccl)
    if rank == 0 and completed == STEPS:
        student.to("cpu")
    del params, opt, sched, encoder
    if rank == 0 and completed == STEPS:
        export_final(root, student, inputs, input_id)
        (training / "deadline_stop.json").unlink(missing_ok=True)
        checkpoint.unlink()
    dist.barrier()
    return 0 if completed == STEPS else 124


@contextmanager
def update_streams(training):
    with (training / "train_metrics.jsonl").open("a", buffering=1) as metrics, \
         (training / "update_attempts.jsonl").open("a", buffering=1) as attempts:
        yield metrics, attempts


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Each synthetic pair_id identifies one physical occurrence and must appear on exactly two rows. "
        "Repeated source pairs need new pair_id values for each occurrence and may share a source_pair_id."))
    parser.add_argument("--repo-root", type=Path, required=True, help="checkout containing local weights/")
    parser.add_argument("--out", type=Path, required=True, help="round-2 root containing data/train.jsonl")
    parser.add_argument("--arm", choices=("RF", "OCAT"), required=True)
    parser.add_argument("--seed", type=int, choices=(561, 562), required=True)
    parser.add_argument("--deadline", required=True, help="ISO 8601 cutoff with timezone")
    parser.add_argument("--preflight", action="store_true", help="validate local inputs and print a receipt on CPU")
    args = parser.parse_args()
    try:
        args.deadline = datetime.fromisoformat(args.deadline.replace("Z", "+00:00"))
        if args.deadline.tzinfo is None:
            raise ValueError("timezone required")
        args.deadline = args.deadline.astimezone(timezone.utc)
    except ValueError as error:
        parser.error(f"invalid --deadline ({error})")
    args.repo_root, args.out = args.repo_root.resolve(), args.out.resolve()
    return args


def main():
    args = parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    root = args.out / "runs" / args.arm / f"seed_{args.seed}"
    if args.preflight:
        inputs, _ = frozen_inputs(args)
        input_id = hashlib.sha256(json_text(inputs).encode()).hexdigest()
        check_inputs(root, inputs)
        receipt = existing_export(root, inputs, input_id)
        start = STEPS if receipt else resume_step(root / "training/resume.pt", input_id)
        if not receipt:
            metrics, _ = read_updates(root / "training/train_metrics.jsonl")
            check_metric_prefix(metrics[:start], start)
        print(json_text({"input_sha256": input_id, "deadline_utc": args.deadline.isoformat(),
                         "completed_updates": start, "final": bool(receipt), **inputs}), end="")
        return 0

    rank, visible = launch_rank()
    dist.init_process_group("gloo", timeout=timedelta(minutes=20))
    lock = None
    try:
        control = [None]
        if rank == 0:
            inputs, plan = frozen_inputs(args)
            input_id = hashlib.sha256(json_text(inputs).encode()).hexdigest()
            if root.exists() or datetime.now(timezone.utc) < args.deadline:
                root.mkdir(parents=True, exist_ok=True)
                lock = (root / ".train.lock").open("a")
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            check_inputs(root, inputs)
            receipt = existing_export(root, inputs, input_id)
            if receipt:
                write_text(root / "completed.json", json_text(receipt))
                (root / "training/deadline_stop.json").unlink(missing_ok=True)
                (root / "training/resume.pt").unlink(missing_ok=True)
                control[0] = {"exit": 0}
            else:
                training = root / "training"
                checkpoint = training / "resume.pt"
                start = resume_step(checkpoint, input_id)
                if start < STEPS and datetime.now(timezone.utc) >= args.deadline:
                    control[0] = {"exit": 124}
                else:
                    training.mkdir(parents=True, exist_ok=True)
                    write_text(root / "training_inputs.json", json_text(inputs))
                    write_text(root / "config.yaml", yaml.safe_dump(inputs["config"], sort_keys=True))
                    recover_metrics(training, start)
                    if start == STEPS:
                        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
                        export_final(root, restore_student(inputs["config"], state), inputs, input_id)
                        (training / "deadline_stop.json").unlink(missing_ok=True)
                        checkpoint.unlink()
                        control[0] = {"exit": 0}
                    else:
                        control[0] = {"inputs": inputs, "input_id": input_id, "start": start, "pair_ids": plan.pair_ids}
        dist.broadcast_object_list(control, src=0)
        status = control[0]
        if "exit" in status:
            return status["exit"]
        if rank != 0:
            plan = PairedMicrobatchPlan(args.seed, status["pair_ids"])
            plan.accepts_state(status["inputs"]["stochastic_plan"])
        return train(root, status["inputs"], plan, status["input_id"], status["start"], rank, visible, args.deadline)
    finally:
        dist.destroy_process_group()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    sys.exit(main())
