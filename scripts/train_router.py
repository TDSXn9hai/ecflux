"""4.4.1 训练任务复杂度判别器。

冻结划分（只训练、选模及预测，校准独立进行）：
python scripts/train_router.py --labels labels.jsonl --prompts prompts.jsonl --out outputs/router/run
python scripts/train_router.py --prompts prompts.jsonl --out outputs/router/run --cache-only
旧入口（随机划分及校准）：
python scripts/train_router.py --labels labels.jsonl --out outputs/router/default --set router.features=struct
"""

import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

if __package__:
    from ._common import base_parser, init
else:
    from _common import base_parser, init

from ecflux.router.features import RULE_FEATURES, rule_score, struct_feature_tensor
from ecflux.router.model import ComplexityRouter
from ecflux.router.pairs import SPLITS, read_prompt_jsonl, sha256_file
from ecflux.router.train import (calibrate_threshold, classification_report, dev_metrics, roc_auc, tradeoff_curve,
                                 train_router)
from ecflux.utils import get_device, get_dtype, save_json, seed_everything

FEATURES = ("emb+struct", "emb", "struct")
TRAIN_SEEDS = (42, 43, 44)
TARGETS = {"bce": "label", "regression": "gap"}


@torch.no_grad()
def pooled_embeddings(prompts, pipeline, device, dtype, max_len, bs=16):
    from ecflux.flux_utils import TextEncoder, masked_mean_pool

    te = TextEncoder(pipeline, device, dtype, max_len)
    out = []
    try:
        for i in range(0, len(prompts), bs):
            e, m = te.encode(prompts[i:i + bs], return_mask=True)
            out.append(masked_mean_pool(e, m).cpu())
    finally:
        te.offload()
    return torch.cat(out)


def frozen_labels(rows, path):
    """按清单顺序对齐非测试标签，绝不依赖标签文件行序。"""
    expected = {row["prompt_id"]: row for row in rows if row["split"] != "test"}
    labels = {}
    for row in read_prompt_jsonl(path):
        key = row["prompt_id"]
        if key not in expected:
            raise ValueError(f"unexpected or test label for prompt_id {key!r}")
        for field in ("split", "prompt", "category"):
            if row[field] != expected[key][field]:
                raise ValueError(f"{field} mismatch for prompt_id {key!r}")
        if type(row.get("label")) not in (int, float) or row["label"] not in (0, 1):
            raise ValueError(f"invalid binary label for prompt_id {key!r}")
        if type(row.get("gap")) not in (int, float) or not math.isfinite(row["gap"]):
            raise ValueError(f"invalid gap for prompt_id {key!r}")
        labels[key] = row
    missing = expected.keys() - labels.keys()
    if missing:
        raise ValueError(f"missing labels for {len(missing)} prompts, including {min(missing)!r}")
    return labels


def embedding_cache(prompts, prompts_sha, cfg, path):
    """冻结入口只接受可校验的逐条编码缓存，旧入口仍可用裸 tensor。"""
    pipeline = cfg["paths"]["student_pipeline"]
    files = {str(f.relative_to(pipeline)): sha256_file(f)
             for component in ("text_encoder", "tokenizer")
             for f in (Path(pipeline) / component).rglob("*") if f.is_file()}
    dtype = cfg.get("dtype", "bf16")
    max_len = cfg["data"]["max_sequence_length"]
    meta = {"prompts_sha256": prompts_sha, "pipeline": pipeline, "files": files, "dtype": dtype,
            "max_sequence_length": max_len, "batch_size": 1, "pooling": "masked_mean_pool", "layers": [9, 18, 27]}
    cached = path.exists()
    if cached:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or data.get("meta") != meta:
            raise ValueError(f"embedding cache fingerprint mismatch: {path}")
        emb = data.get("embeddings")
    else:
        emb = pooled_embeddings(prompts, pipeline, get_device(cfg.get("device")), get_dtype(dtype), max_len, bs=1)
    if (not isinstance(emb, torch.Tensor) or emb.dtype != torch.float32 or emb.ndim != 2
            or len(emb) != len(prompts) or not emb.shape[1] or not torch.isfinite(emb).all()):
        raise ValueError(f"invalid embedding tensor: {path}")
    digest = hashlib.sha256(emb.contiguous().numpy()).hexdigest()
    if cached:
        if data.get("embeddings_sha256") != digest:
            raise ValueError(f"embedding cache checksum mismatch: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            dest = Path(tmp) / path.name
            torch.save({"meta": meta, "embeddings": emb, "embeddings_sha256": digest}, dest)
            dest.replace(path)
    return emb, {"path": str(path), "meta": meta, "embeddings_sha256": digest, "shape": list(emb.shape)}


def write_predictions(stream, rows, identity, scores):
    for row, score in zip(rows, scores, strict=True):
        record = {"prompt_id": row["prompt_id"], "split": row["split"], **identity, "score": float(score)}
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def fit_variant(out, rc, objective, features, seed, emb, struct, train_idx, dev_idx, y_train, y_dev):
    seed_everything(seed)
    identity = {"objective": objective, "features": features, "train_seed": seed}
    model = ComplexityRouter(emb.shape[1] if "emb" in features else 0, features, rc["hidden"], rc["dropout"])
    x = model.build_input(emb, struct)
    train_router(model, x[train_idx], y_train, x[dev_idx], y_dev, {**rc, "seed": seed}, objective=objective)
    model.extra.update(identity)
    folder = out / objective / features / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "router.pt"
    model.save(checkpoint)

    # 实跑在 CPU 上逐条调用 MLP。矩阵批量运算的舍入差异可能改变阈值处的决定。
    scores = np.array([model.score(row.unsqueeze(0)).item() for row in x])
    if not np.isfinite(scores).all():
        raise ValueError(f"non-finite scores for {identity}")
    metrics = {**identity, "checkpoint": str(checkpoint.relative_to(out)), "sha256": sha256_file(checkpoint),
               "selection": model.extra["selection"], "dev": dev_metrics(objective, y_dev.numpy(), scores[dev_idx])}
    save_json(metrics, folder / "metrics.json")
    return metrics, scores


def frozen_train(args, cfg):
    out = Path(args.out)
    rows = read_prompt_jsonl(args.prompts)
    indices = {split: [i for i, row in enumerate(rows) if row["split"] == split] for split in SPLITS}
    for split, idx in indices.items():
        if not idx:
            raise ValueError(f"missing split {split!r} in {args.prompts}")
    manifest = {"prompts_sha256": sha256_file(args.prompts),
                "split_counts": {split: len(idx) for split, idx in indices.items()}}
    if not args.cache_only:
        labels = frozen_labels(rows, args.labels)
        manifest["labels_sha256"] = sha256_file(args.labels)
    prompts = [row["prompt"] for row in rows]
    emb = None
    if args.cache_only or any("emb" in name for name in args.features):
        cache = Path(args.emb_cache) if args.emb_cache else out / "pooled_emb.pt"
        emb, info = embedding_cache(prompts, manifest["prompts_sha256"], cfg, cache)
        manifest["embedding_cache"] = info
        if args.cache_only:
            save_json(info, out / "embedding_cache.json")
            print(f"{list(emb.shape)} -> {cache}")
            return

    struct = struct_feature_tensor(prompts)
    train_idx, dev_idx = indices["train"], indices["dev"]
    models = []
    predictions = out / "predictions.jsonl"
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        pending = Path(tmp) / predictions.name
        with pending.open("w", encoding="utf-8") as stream:
            for objective, field in TARGETS.items():
                y_train, y_dev = (torch.tensor([labels[rows[i]["prompt_id"]][field] for i in idx], dtype=torch.float32)
                                  for idx in (train_idx, dev_idx))
                for features in args.features:
                    for seed in TRAIN_SEEDS:
                        metrics, scores = fit_variant(out, cfg["router"], objective, features, seed, emb, struct,
                                                      train_idx, dev_idx, y_train, y_dev)
                        models.append(metrics)
                        identity = {key: metrics[key] for key in ("objective", "features", "train_seed")}
                        write_predictions(stream, rows, identity, scores)
            rule = {"objective": "rule", "features": "struct", "train_seed": 0}
            write_predictions(stream, rows, rule, map(rule_score, prompts))
        pending.replace(predictions)
    manifest.update(models=models, rule={**rule, "capped_mean_features": RULE_FEATURES},
                    predictions_sha256=sha256_file(predictions))
    save_json(manifest, out / "manifest.json")
    print(f"{len(models)} models + rule, {len(rows)} prompts -> {predictions}")


def legacy_train(args, cfg):
    out = args.out or "outputs/router/default"
    os.makedirs(out, exist_ok=True)
    with open(args.labels, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    prompts = [r["prompt"] for r in rows]
    y = torch.tensor([r["label"] for r in rows])
    rc = cfg["router"]

    emb = None
    if "emb" in rc["features"]:
        cache = args.emb_cache or os.path.join(out, "pooled_emb.pt")
        if os.path.exists(cache):
            emb = torch.load(cache)
        else:
            emb = pooled_embeddings(prompts, cfg["paths"]["student_pipeline"], get_device(cfg.get("device")),
                                    get_dtype(cfg.get("dtype", "bf16")), cfg["data"]["max_sequence_length"])
            torch.save(emb, cache)
    model = ComplexityRouter(emb.shape[1] if emb is not None else 0, rc["features"], rc["hidden"], rc["dropout"])
    x = model.build_input(emb, struct_feature_tensor(prompts))

    g = torch.Generator().manual_seed(cfg["seed"])
    perm = torch.randperm(len(rows), generator=g)
    n_va = int(len(rows) * rc.get("val_ratio", 0.2))
    va, tr = perm[:n_va], perm[n_va:]
    train_router(model, x[tr], y[tr], x[va], y[va], {**rc, "seed": cfg["seed"]})
    pv = model.prob(x[va]).numpy()
    yv = y[va].numpy()
    cc = cfg["calibration"]
    tau = calibrate_threshold(pv, yv, cc.get("cloud_budget"), cc.get("objective", "f1"))
    report = {"val_auc": roc_auc(yv, pv), **classification_report(yv, pv, tau)}

    q_e = np.array([rows[i].get("hps_edge", np.nan) for i in va.tolist()])
    q_c = np.array([rows[i].get("hps_cloud", np.nan) for i in va.tolist()])
    curve = tradeoff_curve(pv, yv, q_e if not np.isnan(q_e).any() else None, q_c if not np.isnan(q_c).any() else None)
    with open(os.path.join(out, "tradeoff_curve.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0].keys()))
        w.writeheader()
        w.writerows(curve)
    model.save(os.path.join(out, "router.pt"), extra={"objective": "bce", "tau": tau, "report": report})
    save_json(report, os.path.join(out, "report.json"))
    print(json.dumps(report, indent=2))


def main(argv=None):
    p = base_parser(__doc__, "configs/router.yaml")
    p.add_argument("--labels", help="标签 JSONL，冻结模式需完整覆盖 train/dev/calib")
    p.add_argument("--prompts", help="含 test 的完整清单 JSONL，启用冻结划分")
    p.add_argument("--emb-cache", "--emb_cache", help="共享的 pooled 嵌入 .pt，默认 OUT/pooled_emb.pt")
    p.add_argument("--cache-only", action="store_true", help="只为完整清单生成或验证嵌入缓存")
    p.add_argument("--features", nargs="+", choices=FEATURES, help="冻结划分特征子集，默认全部")
    args = p.parse_args(argv)
    if not args.cache_only and not args.labels:
        p.error("--labels is required unless --cache-only is used")
    if args.prompts and not args.out:
        p.error("--prompts requires --out")
    if not args.prompts and (args.cache_only or args.features):
        p.error("--cache-only and --features require --prompts")
    if args.features and len(set(args.features)) != len(args.features):
        p.error("duplicate --features")
    args.features = args.features or FEATURES
    cfg = init(args)
    if args.prompts:
        frozen_train(args, cfg)
    else:
        legacy_train(args, cfg)


if __name__ == "__main__":
    main()
