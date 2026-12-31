"""Paired stage 7 pruning. Run one arm per process, with drift finished before D.

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/stage7_prune.py P --seed 681

Use --smoke for a separate six-step run with reduced calibration and evaluation.
All arms consume the same attempted steps, including attempts rejected by APRA.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

import torch
from torch.utils.data import DataLoader

from ecflux.flux_utils import TextEncoder, load_scheduler, load_transformer, load_vae, prepare_fm_batch
from ecflux.pruning import apra
from ecflux.pruning.evaluators import DriftReference, HPSEvaluator, MultiEvaluator, TrajVelocityEvaluator
from ecflux.pruning.prune_ops import save_pruned_transformer
from ecflux.pruning.pruner import init_unit_meta
from ecflux.utils import Tracker, count_params, load_config, read_prompts, seed_everything, setup_logging
from scripts.stage7_train import OUT, STOP, verify_data

OUTPUT = OUT / "pruning"
CACHE = ROOT / "data/cache/stage7_A"
ARMS = ("P", "D", "drift", "F", "P31")
TRAIN_N, CALIB_START = 48_000, 51_136
TARGET = 2_891_348_480
LARGE_TARGET = 3_120_446_464
TOLERANCE = 0.005
# Stage 5 round 5 applied rates, before the update for a hypothetical sixth round.
END_SCALE = 1.02 * 1.15**3


def experiment_config(arm, seed, micro, smoke, folder):
    cfg = load_config(str(ROOT / "configs/prune.yaml"))
    steps = 1 if smoke else 2000
    cfg["data"].update(mode="cache", cache_dirs=[str(CACHE)], sources=[])
    cfg["recover"].update(seed=seed, steps=steps, merge_steps=steps, batch_size=micro, grad_accum=4 // micro)
    cfg["prune"].update(prune_blocks=False, mask_text_padding=True)
    cfg["block"]["remove_first"] = [] if arm == "drift" else [6, 10] if arm == "P31" else [6, 8, 10, 13]
    cfg["eval"]["drift_ref"] = str(folder / "drift") if arm == "D" else None
    policy = cfg["apra"]
    policy.update(enabled=True, rounds=5, feedback="global", target_param_ratio=None)
    if arm != "D":
        # Rates are cumulative. F holds the same target after its first cut.
        scale = 1.0 if arm == "F" else END_SCALE ** 0.25
        if arm == "F":
            for group in cfg["groups"]:
                group["init"] *= END_SCALE
        policy.update(up=scale, mid=scale, down=scale, rollback=False, gates=None,
                      gate_offsets=None, gate_cumulative=None)
    if smoke:
        cfg["calib"].update(num_batches=1, batch_size=2)
        cfg["prune"]["head_ablation_batches"] = 1
        cfg["eval"].update(hps_prompts=4, traj_prompts=4, steps=2)
        cfg["recover"].update(warmup_steps=0)
    return cfg


class StudentCache:
    """Read only student tensors. Default DataLoader collation keeps the padding mask."""

    def __getitem__(self, index):
        path = CACHE / f"{index // 1000:05}" / f"{index:08}.pt"
        row = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        mask = row["txt_mask"]
        if (row["sample_index"] != index or mask.shape != row["prompt_embeds"].shape[:1]
                or not mask.any() or not ((mask == 0) | (mask == 1)).all()
                or (mask[1:] > mask[:-1]).any()):
            raise ValueError(f"invalid cache index or right-padding mask at {path}")
        return {k: row[k] for k in ("latents", "prompt_embeds", "txt_mask")}


def indices(cfg):
    rc, cc = cfg["recover"], cfg["calib"]
    n = rc["steps"] * 6 * 4
    k = cc["num_batches"] * cc["batch_size"]
    if n > TRAIN_N or TRAIN_N > CALIB_START or CALIB_START + k > 51_200:
        raise ValueError("invalid train/calibration split")
    order = torch.randperm(TRAIN_N, generator=torch.Generator().manual_seed(rc["seed"]))
    return order[:n].tolist(), list(range(CALIB_START, CALIB_START + k))


def batches(data, order, cfg, device, dtype, *, calibration=False, workers=2):
    rc = cfg["recover"]
    size = cfg["calib"]["batch_size"] if calibration else 4
    micro = size if calibration else rc["batch_size"]
    seed = 1234 if calibration else rc["seed"] * 1_000_003
    loader = DataLoader(data, sampler=order, batch_size=size, num_workers=workers,
                        generator=torch.Generator().manual_seed(seed))
    for step, batch in enumerate(loader):
        # Draw the whole optimizer batch before slicing, even for --micro 1 or 2.
        g = torch.Generator().manual_seed(seed + step)
        fb = prepare_fm_batch(batch, device, dtype, g, cfg["timesteps"])
        for i in range(0, size, micro):
            yield {key: value[i:i + micro] for key, value in fb.items()}


def make_evaluator(model, cfg, device, dtype):
    e, pipe = cfg["eval"], cfg["paths"]["student_pipeline"]
    prompts = read_prompts(e["prompts"])[:e["hps_prompts"]]
    if len(prompts) != e["hps_prompts"] or e["traj_prompts"] > len(prompts):
        raise ValueError("incomplete gate prompts")
    encoder = TextEncoder(pipe, device, dtype, cfg["data"]["max_sequence_length"])
    embeds = [encoder.encode(prompts[i:i + 4]).cpu() for i in range(0, len(prompts), 4)]
    neg = encoder.encode([""]).cpu()
    encoder.offload()
    del encoder
    traj = embeds[:e["traj_prompts"] // 4]
    sample = dict(device=device, scheduler=load_scheduler(pipe), seed=cfg["seed"],
                  **{k: e[k] for k in ("height", "width", "steps", "guidance_scale")})
    vae = load_vae(pipe, torch.float32, device)
    evaluators = {
        "traj_velocity_mse": TrajVelocityEvaluator(model, traj, neg, **sample),
        "hps": HPSEvaluator(model, vae, prompts, embeds, negative_embeds=neg, **sample),
    }
    drift = None
    if e["drift_ref"]:
        drift = DriftReference(e["drift_ref"], cfg["recover"]["steps"], traj, neg, **sample)
    return MultiEvaluator(evaluators, "traj_velocity_mse", drift)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def train_drift(model, recovery, evaluator, cfg, dest, tracker):
    init_unit_meta(model)
    rc = cfg["recover"]
    for k in range(1, 7):
        apra.flow_finetune(model, recovery, rc["steps"], rc, tracker, f"drift_c{k}")
        score = evaluator(model)
        meta = dict(chunk=k, steps=k * rc["steps"], hps_abs=evaluator.last["hps_abs"], traj_vs_orig=score)
        ckpt = dest / f"ckpt_{k}"
        save_pruned_transformer(model, ckpt, extra={"drift_ref": meta})
        write_json(ckpt / "metrics.json", meta)
    return dict(params_final=count_params(model), trained_steps=6 * rc["steps"])


def summarize(arm, history, steps):
    rounds = history["rounds"]
    rejected = sum(r["rejected"] for r in rounds)
    if len(rounds) != 5 or history["trained_steps"] != (6 - rejected) * steps:
        raise RuntimeError("unexpected recovery budget")
    if arm == "F" and any(r["layers"] != rounds[0]["layers"] for r in rounds):
        raise RuntimeError("F changed structure after the first round")
    target = LARGE_TARGET if arm == "P31" else TARGET
    params = history["params_final"]
    return dict(params_final=params, target_params=target, tolerance=TOLERANCE,
                target_met=abs(params - target) <= TOLERANCE * target,
                attempted_steps=6 * steps, trained_steps=history["trained_steps"],
                rejected_rounds=rejected, retained_full_budget=(rejected == 0))


def train(arm, cfg, dest):
    device, dtype = torch.device("cuda"), torch.bfloat16
    seed_everything(cfg["recover"]["seed"])
    model = load_transformer(cfg["paths"]["student_pipeline"], dtype=dtype).to(device).eval().requires_grad_(False)
    if count_params(model) != 3_875_544_576:
        raise ValueError("expected the original Klein 4B transformer")
    evaluator = make_evaluator(model, cfg, device, dtype)
    return train_model(arm, cfg, dest, model, evaluator, StudentCache())


def train_model(arm, cfg, dest, model, evaluator, data, workers=2):
    param = next(model.parameters())
    order, calib = indices(cfg)
    tracker = Tracker(None)
    recovery = batches(data, order, cfg, param.device, param.dtype, workers=workers)
    if arm == "drift":
        return train_drift(model, recovery, evaluator, cfg, dest, tracker)
    calibration = list(batches(data, calib, cfg, param.device, param.dtype, calibration=True, workers=workers))
    history = apra.compress(model, calibration, recovery, evaluator, cfg, tracker)
    history.pop("structure")
    summary = summarize(arm, history, cfg["recover"]["steps"])
    write_json(dest / "history.json", history)
    save_pruned_transformer(model, dest / "final", extra={"history": history, "summary": summary})
    return summary


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def protocol(cfg):
    order, calib = indices(cfg)
    files = ["scripts/stage7_prune.py", "ecflux/flux_utils.py", "ecflux/hooks.py", "ecflux/utils.py",
             *[f"ecflux/pruning/{name}.py" for name in ("apra", "evaluators", "pruner", "prune_ops", "importance")],
             "data/composition_followup/train_A.jsonl", cfg["eval"]["prompts"], "weights/MODEL_SHA256SUMS"]
    return dict(config=cfg, calibration=calib, order_sha256=hashlib.sha256(json.dumps(order).encode()).hexdigest(),
                digests={name: digest(ROOT / name) for name in files})


def verify_run(dest, arm, expected):
    if not (dest / "complete.json").is_file() or json.loads((dest / "protocol.json").read_text()) != expected:
        raise ValueError(f"incomplete or mismatched {dest}")
    info = json.loads((dest / "complete.json").read_text())
    steps = expected["config"]["recover"]["steps"]
    for k in (range(1, 7) if arm == "drift" else [0]):
        ckpt = dest / (f"ckpt_{k}" if k else "final")
        if k:
            meta = json.loads((ckpt / "metrics.json").read_text())
            if meta["steps"] != k * steps or meta["chunk"] != k or not math.isfinite(meta["hps_abs"]):
                raise ValueError(f"bad drift metrics in {ckpt}")
        if not (ckpt / "prune_spec.json").is_file() or (ckpt / "model.safetensors").stat().st_size < 2 * info["params_final"]:
            raise ValueError(f"incomplete checkpoint in {ckpt}")
    return info


def run(arm, seed, micro, smoke):
    folder = OUTPUT / ("smoke" if smoke else "full") / f"s{seed}_m{micro}"
    cfg = experiment_config(arm, seed, micro, smoke, folder)
    verify_data(False)
    expected = protocol(cfg)
    dest = folder / arm
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f".{arm}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if dest.exists():
            return verify_run(dest, arm, expected)
        if arm == "D":
            ref = experiment_config("drift", seed, micro, smoke, folder)
            verify_run(folder / "drift", "drift", dict(expected, config=ref))
        # Publish an entire arm at once so a partial result cannot become a reference.
        with TemporaryDirectory(dir=folder, prefix=f".{arm}-") as tmp:
            work = Path(tmp)
            write_json(work / "protocol.json", expected)
            result = train(arm, cfg, work)
            write_json(work / "complete.json", dict(arm=arm, seed=seed, smoke=smoke, **result))
            info = verify_run(work, arm, expected)
            work.rename(dest)
            return info


def cutoff(*_):
    raise TimeoutError("stage 7 deadline reached")


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=681)
    parser.add_argument("--micro", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        parser.error("select one GPU with CUDA_VISIBLE_DEVICES")
    remaining = STOP - time.time()
    if remaining <= 0:
        cutoff()
    signal.signal(signal.SIGALRM, cutoff)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    setup_logging()
    print(json.dumps(run(args.arm, args.seed, args.micro, args.smoke), indent=2), flush=True)
