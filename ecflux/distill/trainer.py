"""4.3 语义对齐知识蒸馏训练器。

教师（默认 FLUX.2 Klein 9B，冻结）两种工作方式：
- online : 教师与学生同卡，逐 batch 前向（显存足够或教师用 fp8/offload 时）
- offline: 先用 scripts/cache_teacher.py 缓存教师速度场 / 隐藏状态 / 注意力图，训练时不加载教师（报告 4.3.1 方案）
"""

import itertools
import json
import logging
import os
import random
import time
from datetime import datetime

import torch
from torch.utils.data import DataLoader, Dataset

from ..flux_utils import add_noise, fm_forward, prepare_fm_batch, prepare_text_ids
from ..hooks import FeatureRecorder, block_map
from ..pruning.prune_ops import save_pruned_transformer
from ..utils import Tracker, build_optimizer, build_scheduler, count_params, peak_memory_gb
from .losses import DistillLoss, HiddenProjectors
from .stochastic import StochasticPlan

logger = logging.getLogger("ecflux")

DEFAULT_STUDENT_HIDDEN = ["double:3", "double:4", "single:11"]  # G2 末尾、G3 末尾、G5 中间


def require_teacher_embeddings(batch, key, expected_width):
    if key not in batch:
        raise KeyError(f"required teacher embedding missing: {key}")
    value = batch[key]
    if not torch.is_tensor(value) or value.ndim != 3 or value.shape[-1] != expected_width:
        raise ValueError("teacher embedding shape/width mismatch")
    return value


def initialize_projectors(projectors, cfg):
    path = cfg.get("projectors_init")
    if path is None:
        return None
    import hashlib
    from pathlib import Path
    path = Path(path)
    if not path.is_absolute() or not path.is_file():
        raise FileNotFoundError(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if cfg.get("projectors_init_sha256") != digest:
        raise ValueError("projector initialization checksum mismatch")
    projectors.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return {"path": str(path), "sha256": digest}


def require_fresh_output(path):
    from pathlib import Path
    path = Path(path)
    if path.exists() and any(p.name != "run_config.json" for p in path.iterdir()):
        raise ValueError("fresh projector experiment refuses existing training/resume output")


def configure_projector_trainability(projectors, cfg):
    projectors.requires_grad_(not cfg.get("freeze_projectors", False))


def model_depth(model_or_cfg) -> tuple[int, int]:
    c = model_or_cfg.config if hasattr(model_or_cfg, "config") else model_or_cfg
    return int(c["num_layers"]), int(c["num_single_layers"])


def auto_teacher_layers(student_layers: list[str], s_depth, t_depth) -> list[str]:
    """按相对深度把学生（原始编号）层位映射到教师层位。"""
    out = []
    for spec in student_layers:
        kind, idx = spec.split(":")
        ns, nt = (s_depth[0], t_depth[0]) if kind == "double" else (s_depth[1], t_depth[1])
        out.append(f"{kind}:{min(nt - 1, round((int(idx) + 1) / ns * nt) - 1)}")
    return out


def hidden_dim(model_or_cfg) -> int:
    c = model_or_cfg.config if hasattr(model_or_cfg, "config") else model_or_cfg
    return int(c["num_attention_heads"]) * int(c["attention_head_dim"])


class OfflineTeacherDataset(Dataset):
    """读取 cache_teacher.py 的输出：每个样本含 K 次 (t, noise) 抽样及对应的教师目标，训练时随机取一组。"""

    def __init__(self, root: str, seed: int = 0):
        import glob

        self.files = sorted(glob.glob(os.path.join(root, "**", "*.pt"), recursive=True))
        if not self.files:
            raise FileNotFoundError(root)
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = torch.load(self.files[i], map_location="cpu", weights_only=False)
        draw = self.rng.choice(d["teacher"])
        out = {k: d[k] for k in ("latents", "prompt_embeds", "caption") if k in d}
        out["t"], out["noise"], out["v_teacher"] = draw["t"], draw["noise"], draw["v"]
        for k, v in draw.get("hidden", {}).items():
            out[f"th:{k}"] = v
        for k, v in draw.get("attn", {}).items():
            out[f"ta:{k}"] = v
        return out


def collate_any(batch):
    out = {}
    for k in batch[0]:
        vals = [b[k] for b in batch]
        out[k] = torch.stack([torch.as_tensor(v) for v in vals]) if torch.is_tensor(vals[0]) or isinstance(vals[0], float) else vals
    return out


def infinite(loader):
    while True:
        for b in loader:
            yield b


class Distiller:
    def __init__(self, student, teacher, cfg: dict, device):
        self.student, self.teacher, self.cfg, self.device = student, teacher, cfg, device
        dcfg = cfg["distill"]
        self.s_hidden = dcfg.get("student_hidden_layers") or DEFAULT_STUDENT_HIDDEN
        # 学生层位若已被块剪枝删除则跳过
        bm = block_map(student)
        self.s_hidden = [s for s in self.s_hidden if int(s.split(":")[1]) in bm[s.split(":")[0]]]
        t_cfg = teacher.config if teacher is not None else cfg["teacher"]["config"]
        s_depth = model_depth(student.config)
        t_layers = dcfg.get("teacher_hidden_layers", "auto")
        self.t_hidden = auto_teacher_layers(self.s_hidden, s_depth, model_depth(t_cfg)) if t_layers == "auto" else t_layers
        k = int(dcfg.get("attn_k", 2))
        self.attn_layers = [l for l in range(k) if l in bm["double"]]
        self.projectors = HiddenProjectors(self.s_hidden, hidden_dim(student.config), hidden_dim(t_cfg)).to(device)
        self.projector_initialization = initialize_projectors(self.projectors, dcfg)
        configure_projector_trainability(self.projectors, dcfg)
        self.loss = DistillLoss(dcfg, self.projectors, self.s_hidden, self.t_hidden, self.attn_layers)
        self.query_stride = int(dcfg.get("attn_query_stride", 2))
        self.t_embeds_key = cfg.get("teacher", {}).get("embeds_key", "prompt_embeds")
        # 学生侧记录器在整个训练期间常驻：梯度检查点在反向时会重算块内前向，记录逻辑必须与正向一致
        w = self.loss.weights(10**9)
        self.s_rec = FeatureRecorder(student, self.s_hidden if w["hid"] > 0 else [],
                                     self.attn_layers if w["attn"] > 0 else [], query_stride=self.query_stride)
        self.s_rec.__enter__()
        logger.info(f"hidden align: student {self.s_hidden} <-> teacher {self.t_hidden}; attn layers {self.attn_layers}")

    def head_index(self):
        """教师为原始未剪枝同构模型时，可按原始头编号逐头对齐（attn_head_mode=match）。"""
        units = getattr(self.student, "ecflux_units", None)
        if not units or self.cfg["distill"].get("attn_head_mode", "mean") != "match":
            return None
        return {l: units[("double", l)]["heads"] for l in self.attn_layers if ("double", l) in units}

    @torch.no_grad()
    def teacher_targets(self, fb: dict, batch: dict):
        if "v_teacher" in batch:  # offline
            v_t = batch["v_teacher"].to(self.device)
            hid = {n: batch[f"th:{n}"] for n in self.t_hidden if f"th:{n}" in batch}
            att = {l: batch[f"ta:{l}"] for l in self.attn_layers if f"ta:{l}" in batch}
            return v_t, hid, att
        if self.cfg.get("teacher", {}).get("strict_embeds", False):
            emb = require_teacher_embeddings(batch, self.t_embeds_key, int(self.teacher.config.joint_attention_dim))
        else:
            emb = batch.get(self.t_embeds_key, batch.get("prompt_embeds"))
        emb = emb.to(self.device, fb["prompt_embeds"].dtype)
        txt_ids = prepare_text_ids(emb).to(self.device)
        use_attn = self.loss.weights(10**9)["attn"] > 0
        with FeatureRecorder(self.teacher, self.t_hidden, self.attn_layers if use_attn else [],
                             query_stride=self.query_stride, detach=True) as rec:
            v_t = fm_forward(self.teacher, fb, prompt_embeds=emb, txt_ids=txt_ids)
        return v_t, dict(rec.hidden), dict(rec.attn)

    def compute(self, batch: dict, step: int, generator=None, *, return_terms=False, robust_generator=None):
        dcfg = self.cfg["distill"]
        dtype = next(self.student.parameters()).dtype
        fb = prepare_fm_batch(batch, self.device, dtype, generator, self.cfg.get("timesteps"))
        weights = self.loss.weights(step)
        if any(weights[term] > 0 for term in ("vel", "hid", "attn")):
            v_t, t_hid, t_att = self.teacher_targets(fb, batch)
        else:
            v_t, t_hid, t_att = None, {}, {}
        x_in = fb["x_t"]
        sigma = float(dcfg.get("robust_sigma", 0.01))
        if dcfg.get("robust", True) and sigma > 0:
            perturbation = (torch.randn_like(x_in) if robust_generator is None else
                            torch.randn(x_in.shape, generator=robust_generator, device="cpu",
                                        dtype=x_in.dtype).to(x_in.device))
            x_in = x_in + sigma * perturbation
        self.s_rec.clear()
        v_s = fm_forward(self.student, fb, x_t=x_in)
        return self.loss(step, v_s, v_t, self.s_rec, t_hid, t_att, fb["target"], self.head_index(),
                         return_terms=return_terms)

    def close(self):
        self.s_rec.__exit__(None, None, None)


def _dist():
    """torchrun 多卡数据并行时返回 (dist, rank, world)；单卡返回 (None, 0, 1)。"""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist, dist.get_rank(), dist.get_world_size()
    return None, 0, 1


def _all_reduce_grads(dist, params, bucket_bytes=256 * 1024**2):
    """梯度求和（各卡已按全局 micro-batch 数归一化）。按桶拼接，减少 NCCL 调用次数。
    没有梯度的参数（如 ramp 之前的隐藏层投影）跳过：各卡的损失权重只取决于 step，计算图相同，跳过的集合一致。"""
    from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

    buckets, cur, size = [], [], 0
    for p in params:
        if p.grad is None:
            continue
        cur.append(p.grad)
        size += p.grad.numel() * p.grad.element_size()
        if size >= bucket_bytes:
            buckets.append(cur)
            cur, size = [], 0
    if cur:
        buckets.append(cur)
    for grads in buckets:
        by_dtype = {}
        for gr in grads:
            by_dtype.setdefault(gr.dtype, []).append(gr)
        for gs in by_dtype.values():
            flat = _flatten_dense_tensors(gs)
            dist.all_reduce(flat)
            for gr, synced in zip(gs, _unflatten_dense_tensors(flat, gs)):
                gr.copy_(synced)


def train(student, teacher, dataset, cfg: dict, device, out_dir: str, encoder=None):
    """encoder 非空时（data.mode=online），dataset 输出原始图文，每个 micro-batch 先在线编码再蒸馏。

    torchrun 多卡时为数据并行：全局 batch 的 micro-batch 均分到各卡（不能整除时前几张卡多 1 个），
    损失按全局 micro-batch 数归一化后梯度求和，各卡优化器状态保持一致。
    out_dir/resume/ 每 save_every 步覆盖保存一次（权重 + 投影 + 优化器 + 调度器），重启时自动续训。"""
    tcfg = cfg["train"]
    if tcfg.get("require_fresh", False):
        require_fresh_output(out_dir)
    dist, rank, world = _dist()
    seed = int(cfg.get("seed", 0))
    plan = (StochasticPlan(seed, len(dataset), int(tcfg.get("global_batch_size", 64)),
                           int(tcfg.get("micro_batch_size", 1)), world)
            if tcfg.get("deterministic_plan", False) else None)
    if plan is not None:
        from ..data import CachedLatentDataset
        if (isinstance(dataset, OfflineTeacherDataset)
            or isinstance(dataset, CachedLatentDataset) and len(dataset.files) != 1
            or tcfg.get("mixed_precision", "bf16") == "fp16"):
            raise ValueError("deterministic_plan requires deterministic raw/single-root cache and bf16/no precision")
    deadline = None
    if tcfg.get("deadline_utc"):
        dt = datetime.fromisoformat(str(tcfg["deadline_utc"]).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            raise ValueError("deadline requires timezone")
        deadline = dt.timestamp()
    student.to(device).train()
    student.requires_grad_(True)
    if teacher is not None:
        teacher.to(device).eval().requires_grad_(False)
    if tcfg.get("gradient_checkpointing", True):
        student.enable_gradient_checkpointing()
    distiller = Distiller(student, teacher, cfg, device)
    distiller.plan = plan
    params = list(student.parameters()) + list(distiller.projectors.parameters())
    if plan is not None and dist is not None:
        with torch.no_grad():
            for tensor in params + list(student.buffers()) + list(distiller.projectors.buffers()):
                dist.broadcast(tensor, src=0)
        state = torch.stack([p.detach().float().sum() for p in params[::max(1, len(params)//16)]])
        lo, hi = state.clone(), state.clone()
        dist.all_reduce(lo, op=dist.ReduceOp.MIN)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX)
        if not torch.equal(lo, hi):
            raise ValueError("initial rank parameters differ")
        logger.info("deterministic initial student/projector broadcast verified")
    opt = build_optimizer(params, tcfg)
    steps = int(tcfg.get("max_steps", 10000))
    sched = build_scheduler(opt, steps, int(tcfg.get("warmup_steps", 200)))
    micro = int(tcfg.get("micro_batch_size", 1))
    n_micro = plan.micro_count if plan is not None else max(1, int(tcfg.get("global_batch_size", 64)) // micro)
    accum = n_micro // world + (1 if rank < n_micro % world else 0)
    start = load_resume(student, distiller, opt, sched, out_dir, device)
    # 单卡沿用原来的全局 RNG 打乱；多卡 / 续训时各卡用不同种子，避免数据顺序重复
    lg = torch.Generator().manual_seed(seed + 1000 * rank + start) if world > 1 or start else None
    if plan is None:
        loader = DataLoader(dataset, batch_size=micro, shuffle=True, num_workers=int(tcfg.get("num_workers", 2)),
                            collate_fn=collate_any, drop_last=True, generator=lg)
        it = infinite(loader)
    tracker = Tracker(cfg.get("wandb"), cfg) if rank == 0 else None
    g = torch.Generator().manual_seed(seed + 1000 * rank + start)
    mp = tcfg.get("mixed_precision", "bf16")
    use_amp = device.type == "cuda" and mp != "no"
    amp_dtype = torch.float16 if mp == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and mp == "fp16")
    if use_amp and mp == "fp16" and world > 1:
        raise ValueError("多卡蒸馏只支持 bf16 / no（fp16 的 GradScaler 需要跨卡同步 inf 检查）")
    logger.info(f"rank {rank}/{world}: student params={count_params(student) / 1e6:.1f}M, "
                f"micro-batches {accum}/{n_micro} per step, steps {start}->{steps}")
    os.makedirs(out_dir, exist_ok=True)
    save_every = int(tcfg.get("save_every", 2000))
    stopped, completed = False, start
    for step in range(start, steps):
        stop = torch.tensor(int(deadline is not None and time.time() >= deadline), device=device)
        if dist is not None:
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item():
            stopped = True
            break
        step_started = time.perf_counter()
        agg = {}
        for local_micro in range(accum):
            robust_g = None
            if plan is None:
                batch = next(it)
            else:
                global_micro = rank + local_micro * world
                batch = collate_any([dataset[i] for i in plan.batch_indices(step, global_micro)])
                g, robust_g = plan.generators(step, global_micro)
            if encoder is not None:
                batch = encoder(batch)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss, logs = distiller.compute(batch, step, g, robust_generator=robust_g)
            scaler.scale(loss / n_micro).backward()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v / n_micro
        if dist is not None:
            _all_reduce_grads(dist, params)
        scaler.unscale_(opt)
        max_norm = float(tcfg.get("max_grad_norm", 1.0))
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        completed = step + 1
        if step % int(tcfg.get("log_every", 10)) == 0 or step == steps - 1:
            if dist is not None:  # 各卡的 log 键相同（同一份损失配置）
                keys = sorted(agg)
                t = torch.tensor([agg[k] for k in keys], device=device, dtype=torch.float64)
                dist.all_reduce(t)
                agg = dict(zip(keys, t.tolist()))
            if rank == 0:
                agg.update({"lr": sched.get_last_lr()[0], "peak_mem_gb": peak_memory_gb(device)})
                if plan is not None:
                    agg.update({"grad_norm_before_clip": float(grad_norm), "clip_scale":
                                min(1.0, max_norm / (float(grad_norm) + 1e-8)),
                                "step_seconds": time.perf_counter() - step_started})
                    with open(os.path.join(out_dir, "train_metrics.jsonl"), "a") as stream:
                        stream.write(json.dumps({"step": step, "optimizer": type(opt).__name__, **agg}) + "\n")
                tracker.log(agg, step=step)
        if save_every > 0 and (step + 1) % save_every == 0 and step + 1 < steps:
            if dist is not None:  # 各卡参数应完全一致；不一致说明梯度同步有问题
                cs = torch.stack([p.detach().float().sum() for p in params[:: max(1, len(params) // 16)]])
                lo, hi = cs.clone(), cs.clone()
                dist.all_reduce(lo, op=dist.ReduceOp.MIN)
                dist.all_reduce(hi, op=dist.ReduceOp.MAX)
                if rank == 0:
                    logger.info(f"param sync check: max |rank diff| = {(hi - lo).abs().max().item():.3e}")
            if rank == 0:
                save_checkpoint(student, distiller, os.path.join(out_dir, f"step_{step + 1}"), cfg)
                save_resume(student, distiller, opt, sched, step + 1, out_dir, cfg)
            if dist is not None:
                dist.barrier()
    distiller.close()
    if tcfg.get("gradient_checkpointing", True):
        student.disable_gradient_checkpointing()
    if rank == 0:
        if stopped:
            save_resume(student, distiller, opt, sched, completed, out_dir, cfg)
            with open(os.path.join(out_dir, "deadline_stop.json"), "w") as stream:
                json.dump({"step": completed, "deadline_utc": tcfg.get("deadline_utc")}, stream)
        else:
            save_checkpoint(student, distiller, os.path.join(out_dir, "final"), cfg)
        tracker.finish()
    if dist is not None:
        dist.barrier()
    return distiller


def save_resume(student, distiller, opt, sched, step, out_dir, cfg):
    """覆盖式续训快照：先写 resume.tmp 再改名，中途被杀不会损坏上一份。"""
    import shutil

    tmp, dst = os.path.join(out_dir, "resume.tmp"), os.path.join(out_dir, "resume")
    shutil.rmtree(tmp, ignore_errors=True)
    save_checkpoint(student, distiller, tmp, cfg)
    if getattr(distiller, "plan", None) is not None:
        with open(os.path.join(tmp, "stochastic_plan.json"), "w") as stream:
            json.dump(distiller.plan.state_dict(), stream)
    torch.save({"step": step, "opt": opt.state_dict(), "sched": sched.state_dict()}, os.path.join(tmp, "state.pt"))
    shutil.rmtree(dst, ignore_errors=True)
    os.replace(tmp, dst)


def load_resume(student, distiller, opt, sched, out_dir, device) -> int:
    from safetensors.torch import load_file

    d = os.path.join(out_dir, "resume")
    if not os.path.exists(os.path.join(d, "state.pt")):
        return 0
    if getattr(distiller, "plan", None) is not None:
        with open(os.path.join(d, "stochastic_plan.json")) as stream:
            distiller.plan.accepts_state(json.load(stream))
    student.load_state_dict(load_file(os.path.join(d, "model.safetensors"), device=str(device)))
    distiller.projectors.load_state_dict(torch.load(os.path.join(d, "projectors.pt"), map_location=device))
    st = torch.load(os.path.join(d, "state.pt"), map_location=device, weights_only=False)
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    logger.info(f"resumed from {d} at step {st['step']}")
    return int(st["step"])


def save_checkpoint(student, distiller, path, cfg):
    save_pruned_transformer(student, path, extra={"distill": cfg.get("distill", {})})
    torch.save(distiller.projectors.state_dict(), os.path.join(path, "projectors.pt"))
    logger.info(f"saved checkpoint -> {path}")


@torch.no_grad()
def teacher_draws(teacher, sample: dict, num_draws: int, t_hidden: list[str], attn_layers: list[int], device,
                  dtype, generator=None, timestep_cfg=None, embeds_key="prompt_embeds", query_stride: int = 2,
                  store_dtype=torch.float16) -> list[dict]:
    """离线缓存：对一个样本抽 K 组 (t, ε)，记录教师 v_T、隐藏状态与注意力图（头维度取均值以节省磁盘）。"""
    batch = {"latents": sample["latents"][None]}
    emb_key = embeds_key if embeds_key in sample else "prompt_embeds"
    batch["prompt_embeds"] = sample[emb_key][None]
    draws = []
    for _ in range(num_draws):
        fb = prepare_fm_batch(batch, device, dtype, generator, timestep_cfg)
        with FeatureRecorder(teacher, t_hidden, attn_layers, query_stride=query_stride, detach=True) as rec:
            v = fm_forward(teacher, fb)
        draws.append({
            "t": fb["t"][0].float().cpu(), "noise": fb["noise"][0].to(store_dtype).cpu(), "v": v[0].to(store_dtype).cpu(),
            "hidden": {k: h[0].to(store_dtype).cpu() for k, h in rec.hidden.items()},
            "attn": {k: a[0].mean(0, keepdim=True).to(store_dtype).cpu() for k, a in rec.attn.items()},
        })
    return draws
