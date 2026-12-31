"""Frozen router probe. Run check (CPU), route (GPU 0), then report (CPU)."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.features import struct_feature_tensor
from ecflux.router.model import ComplexityRouter
from ecflux.router.pairs import sha256_file
from ecflux.router.policies import decide, random_mask, resolve

OLD = ROOT / "outputs/router_20261225"
STAGE = ROOT / "outputs/stage7_20261228"
OUT = STAGE / "route_structure"
CATEGORIES = ("people", "objects", "scenes")
SEEDS = (812, 813)
OBJECTIVES = ("bce", "regression")
NOMINAL = ("bce", "cascade", "regression")
QUOTA = ("regression_72", "bce_72", "hps_72")
RANDOM_SEEDS = range(20)
BOOT_SEED = 83011
REPS = 10000
GIB = 2**30


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write(path, data):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(data, encoding="utf-8")
    temp.replace(path)


def write_json(path, data):
    write(path, json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def request_key(row):
    return row["prompt_id"], row["seed"]


def load_aux():
    sides = {}
    expected = {(f"{cat}-{n:03}", seed): cat
                for cat in CATEGORIES for n in range(1, 41) for seed in SEEDS}
    texts = {}
    for side in ("full", "cloud"):
        index = sides[side] = {}
        for row in read_rows(STAGE / f"structure/{side}/aux.jsonl"):
            key = request_key(row)
            pid, seed = key
            require(key in expected and key not in index and type(seed) is int, f"invalid or duplicate {side} {key}")
            require(row["category"] == expected[key] and row["model"] == side, f"wrong side/category {key}")
            text = row["prompt"]
            require(text.strip() and text == texts.setdefault(pid, text), f"prompt mismatch {pid}")
            require(not {"ai_severity", "severity", "human", "label", "reason"}.intersection(row),
                    "unexpected review fields in aux")
            path = STAGE / f"structure/{side}/{pid}_{seed}.png"
            require(ROOT / row["image_path"] == path and sha256_file(path) == row["image_sha256"],
                    f"image mismatch {side} {key}")
            if side == "full":
                require(type(row["hps"]) in (int, float) and math.isfinite(row["hps"]), f"invalid HPS {key}")
            index[key] = row
        require(index.keys() == expected.keys(), f"incomplete {side} aux")
    norm = {" ".join(p.casefold().split()) for p in texts.values()}
    require(len(norm) == len(texts), "duplicate prompt text")
    prior = read_rows(OLD / "data_v3/prompts.jsonl")
    require(all(" ".join(r["prompt"].casefold().split()) not in norm and r["prompt_id"] not in texts
                for r in prior), "overlap with frozen router data")
    return sides, {pid: texts[pid] for pid in sorted(texts)}


# The public copy uses a relative cache path. Pin both byte streams recorded
# in route_structure/routing.json so the exception applies only to this release.
HISTORICAL_MANIFEST_SHA256 = "445eb54fce44326f722727992ee06d4489080c6f5c21ae4761e3360b6ce023bd"
PUBLIC_MANIFEST_SHA256 = "d6d25e39dc24956bd69a9c306a92055c0d7b44950485aa276a8bbaad9380d489"


def frozen_manifest(raw, sha):
    actual = hashlib.sha256(raw).hexdigest()
    if actual != sha:
        require(sha == HISTORICAL_MANIFEST_SHA256 and actual == PUBLIC_MANIFEST_SHA256,
                "frozen manifest mismatch")
    return json.loads(raw)


def load_frozen():
    files = json.loads((OLD / "run_manifest.json").read_text())["files"]
    frozen = json.loads((OLD / "replay/frozen.json").read_text())
    hashes = {}
    for path in ["replay/frozen.json", *frozen, "models/regression/emb+struct/seed_42/router.pt"]:
        digest = hashes[path] = sha256_file(OLD / path)
        expected = files[path]["sha256"]
        require(expected == frozen.get(path, expected), f"inconsistent frozen digest {path}")
        if path == "models/manifest.json":
            manifest = frozen_manifest((OLD / path).read_bytes(), expected)
        else:
            require(digest == expected, f"frozen file changed {path}")
    thresholds = json.loads((OLD / "replay/thresholds.json").read_text())
    require(thresholds["version"] == 1 and thresholds["split"] == "calib", "invalid thresholds")
    models, policies = {}, {}
    for objective in OBJECTIVES:
        identity = dict(objective=objective, features="emb+struct", train_seed=42)
        checkpoint = f"models/{objective}/emb+struct/seed_42/router.pt"
        model = ComplexityRouter.load(OLD / checkpoint, map_location="cpu").requires_grad_(False)
        require(all(model.extra[k] == v for k, v in identity.items()) and model.features == "emb+struct"
                and model.emb_dim == 7680, f"wrong checkpoint {objective}")
        models[objective] = model
    for name in NOMINAL:
        strategy, objective = ("cascade", "bce") if name == "cascade" else ("direct", name)
        policy_id = f"{strategy}-{objective}-emb+struct-42-0.3"
        policy, = [p for p in thresholds["policies"] if p["policy_id"] == policy_id]
        policies[name] = {k: policy[k] for k in ("policy_id", "objective", "budget", "tau", "band", "hps_gate")}
    meta = manifest["embedding_cache"]["meta"]
    require((meta["pooling"], meta["layers"], meta["max_sequence_length"], meta["batch_size"], meta["dtype"])
            == ("masked_mean_pool", [9, 18, 27], 512, 1, "bf16"), "unexpected encoder settings")
    provenance = dict(sha256=hashes, frozen_manifest_sha256=frozen["models/manifest.json"],
                      encoder=meta, policies=policies)
    return models, provenance


def predict(models, prompts, embeddings):
    require(embeddings.shape == (len(prompts), 7680) and embeddings.dtype == torch.float32
            and torch.isfinite(embeddings).all(), "bad pooled embeddings")
    struct = struct_feature_tensor(prompts)
    scores = {}
    for name, model in models.items():
        inputs = model.build_input(embeddings, struct)
        # Follow the original replay's single-request CPU arithmetic at thresholds.
        scores[name] = [model.score(row.unsqueeze(0)).item() for row in inputs]
        require(all(map(math.isfinite, scores[name])), f"invalid scores {name}")
    return scores


def check_reference(models, meta):
    """Exercise both original heads and LayerNorm on the frozen text cache, without labels."""
    reference = torch.load(OLD / "models/pooled_emb.pt", map_location="cpu", weights_only=True)
    require(reference["meta"] == meta, "encoder metadata mismatch")
    prompts = read_rows(OLD / "data_v3/prompts.jsonl")
    predictions = {(r["objective"], r["prompt_id"]): r["score"]
                   for r in read_rows(OLD / "models/predictions.jsonl")
                   if r["train_seed"] == 42 and r["features"] == "emb+struct"}
    scores = predict(models, [p["prompt"] for p in prompts], reference["embeddings"])
    errors = {name: max(abs(s - predictions[name, p["prompt_id"]])
                        for s, p in zip(values, prompts, strict=True)) for name, values in scores.items()}
    require(max(errors.values()) < 1e-6, f"reference prediction drift {errors}")
    return dict(n_prompts=len(prompts), max_absolute_error=errors)


def verify_encoder(meta):
    pipeline = ROOT / meta["pipeline"]
    files = {str(f.relative_to(pipeline)): sha256_file(f) for subdir in ("text_encoder", "tokenizer")
             for f in (pipeline / subdir).rglob("*") if f.is_file()}
    require(files == meta["files"], "text encoder/tokenizer fingerprint mismatch")


def encode(prompts, meta):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0", "route requires CUDA_VISIBLE_DEVICES=0")
    free, total = torch.cuda.mem_get_info(0)
    # Leave headroom for the CUDA context and non-allocator workspaces under 28 GiB.
    require(free >= 20 * GIB, "insufficient spare GPU 0 memory")
    torch.cuda.set_per_process_memory_fraction(16 * GIB / total, device=0)
    torch.cuda.reset_peak_memory_stats(0)
    from scripts.train_router import pooled_embeddings

    pooled = pooled_embeddings(prompts, str(ROOT / meta["pipeline"]), torch.device("cuda:0"),
                               torch.bfloat16, meta["max_sequence_length"], bs=1)
    usage = dict(visible_devices="0", allocator_limit_gib=16, peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                 peak_allocated_bytes=torch.cuda.max_memory_allocated(0), pid=os.getpid())
    require(usage["peak_reserved_bytes"] <= 16 * GIB, "allocator cap exceeded")
    return pooled, usage


def make_routes(keys, scores, hps, policies, quota=72):
    """Only prompt scores and full-side HPS are available to policies."""
    rows = []
    for pid, seed in sorted(keys):
        edge_hps = hps[pid, seed]
        result = {}
        for name, policy in policies.items():
            score = scores[pid][policy["objective"]]
            action = decide(score, policy["tau"], policy["band"])
            result[name] = resolve(action, edge_hps if action == "cascade" else None, policy["hps_gate"])
        rows.append(dict(prompt_id=pid, seed=seed, scores=scores[pid], hps_edge=edge_hps, routes=result))
    require(0 <= quota <= len(rows), "invalid offline quota")
    for name in QUOTA:
        metric = name.split("_")[0]
        ordered = sorted(rows, key=lambda r: r["hps_edge"] if metric == "hps" else -r["scores"][metric])
        # Stable ties follow (prompt_id, seed), including across the quota boundary.
        for rank, row in enumerate(ordered):
            row["routes"][name] = "cloud" if rank < quota else "edge"
    return rows


def routing_records(texts, sides, models, policies, pooled):
    by_head = predict(models, list(texts.values()), pooled)
    scores = {pid: {name: vals[i] for name, vals in by_head.items()} for i, pid in enumerate(texts)}
    hps = {key: r["hps"] for key, r in sides["full"].items()}
    return make_routes(hps.keys(), scores, hps, policies)


def allocations(routes):
    n = len(routes)
    masks = {"full": np.zeros((1, n), dtype=bool), "cloud": np.ones((1, n), dtype=bool)}
    for name in (*NOMINAL, *QUOTA):
        masks[name] = np.array([[r["routes"][name] in ("cloud", "cascade_cloud") for r in routes]])
    for k in sorted({int(masks[name].sum()) for name in (*NOMINAL, *QUOTA)}):
        masks[f"random_{k}"] = np.array([random_mask(n, k, seed) for seed in RANDOM_SEEDS])
    return masks


def random_indices(masks):
    return {name: [np.flatnonzero(m).tolist() for m in values]
            for name, values in masks.items() if name.startswith("random_")}


def route(texts, sides, models, origin):
    meta = origin["encoder"]
    verify_encoder(meta)
    pooled, usage = encode(list(texts.values()), meta)
    rows = routing_records(texts, sides, models, origin["policies"], pooled)
    masks = allocations(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "pooled.npy", pooled.numpy(), allow_pickle=False)
    write(OUT / "routes.jsonl", "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))
    write_json(OUT / "random_masks.json", random_indices(masks))
    artifacts = {name: sha256_file(OUT / name) for name in ("routes.jsonl", "random_masks.json", "pooled.npy")}
    write_json(OUT / "routing.json", dict(origin=origin, gpu=usage, artifacts=artifacts))
    print(usage, {name: int(m[0].sum()) for name, m in masks.items()})


def replay(texts, sides, models, origin):
    saved = json.loads((OUT / "routing.json").read_text())
    require(saved["origin"] == origin, "routing inputs changed")
    for name in ("routes.jsonl", "random_masks.json", "pooled.npy"):
        require(sha256_file(OUT / name) == saved["artifacts"][name], f"{name} changed")
    pooled = torch.from_numpy(np.load(OUT / "pooled.npy", allow_pickle=False))
    rows = routing_records(texts, sides, models, origin["policies"], pooled)
    require(rows == read_rows(OUT / "routes.jsonl"), "CPU replay disagrees")
    masks = allocations(rows)
    require(random_indices(masks) == json.loads((OUT / "random_masks.json").read_text()),
            "random masks changed")
    return rows, masks


def outcomes(observations, sides, keys):
    labels = {}
    for row in observations:
        side, key = row["model"], request_key(row)
        if side not in sides:
            continue
        require(key in sides[side] and (side, key) not in labels, f"unexpected or duplicate review {side} {key}")
        aux = sides[side][key]
        require(all(row[k] == aux[k] for k in ("image_sha256", "prompt", "category", "image_path")),
                f"review/image mismatch {side} {key}")
        value = row["ai_severity"]
        require(row["human"] is False and value in ("0", "1", "2", "3", "NA"), "invalid AI observation")
        labels[side, key] = -1 if value == "NA" else int(int(value) >= 2)
    require(len(labels) == 2 * len(keys), "missing AI observations")
    return tuple(np.array([labels[side, key] for key in keys]) for side in ("full", "cloud"))


def bootstrap_weights(categories, repeats=REPS):
    """One weight per prompt, shared by its two seeds, both candidates and all strategies."""
    rng = np.random.default_rng(BOOT_SEED)
    weights = np.ones((repeats + 1, len(categories)), dtype=np.float64)
    for cat in CATEGORIES:
        idx = np.flatnonzero(categories == cat)
        if len(idx):
            draws = rng.integers(0, len(idx), size=(repeats, len(idx)))
            bins = draws + len(idx) * np.arange(repeats)[:, None]
            weights[1:, idx] = np.bincount(bins.ravel(), minlength=draws.size).reshape(draws.shape)
    return weights


def ratio(numer, denom):
    return np.divide(numer, denom, out=np.full(numer.shape, np.nan), where=denom > 0)


def estimate(series):
    valid = series[1:][np.isfinite(series[1:])]
    return dict(value=float(series[0]) if np.isfinite(series[0]) else None,
                ci95=np.quantile(valid, [.025, .975]).tolist() if len(valid) else None,
                valid_replicates=len(valid))


def summarize(edge, cloud, masks, weights, matched):
    """The first weight row gives point estimates. Subsequent rows are paired replicates."""
    n = len(edge)
    both = (edge >= 0) & (cloud >= 0)
    metrics, rates, common = {}, {}, {}
    for name, switches in masks.items():
        if len(switches) > 1 and np.all(switches == switches[0]):
            switches = switches[:1]
        selected = np.where(switches, cloud, edge)
        paired = (selected >= 0) & (edge >= 0)
        fixed = switches & both & (edge == 1) & (cloud == 0)
        added = switches & both & (edge == 0) & (cloud == 1)
        # Average ratios over fixed random draws, keeping each draw's own NA denominator.
        counts = np.stack([selected == 1, selected >= 0, paired, fixed, added, selected * both], axis=-1)
        blocks = counts.reshape(len(switches), n // 2, 2, -1).sum(axis=2)
        totals = weights @ blocks.transpose(1, 0, 2).reshape(n // 2, -1)
        severe, judged, pairs, fixes, harms, joint = totals.reshape(len(weights), -1, 6).transpose(2, 0, 1)
        rates[name] = ratio(severe, judged).mean(axis=1)
        common[name] = joint.mean(axis=1)
        metrics[name] = dict(
            n=n, cloud_calls=float(switches.sum(1).mean()), cloud_rate=float(switches.mean()),
            severe=float(severe[0].mean()), judged=float(judged[0].mean()), rate=estimate(rates[name]),
            both_judged=int(both.sum()), switched_both_judged=float((switches & both).sum(1).mean()),
            paired_with_full=float(pairs[0].mean()), fixed=float(fixes[0].mean()), added=float(harms[0].mean()),
            delta_vs_full_paired=estimate(ratio(harms - fixes, pairs).mean(axis=1)),
        )
    denom = weights @ both.reshape(-1, 2).sum(1)
    for name, record in metrics.items():
        record["delta_vs_full_both"] = estimate(ratio(common[name] - common["full"], denom))
        if name in matched:
            baseline = matched[name]
            record["matched"] = baseline
            record["delta_vs_random"] = estimate(rates[name] - rates[baseline])
            record["delta_vs_random_both"] = estimate(ratio(common[name] - common[baseline], denom))
    return metrics


def statistics(rows, masks, sides, observations):
    keys = [request_key(r) for r in rows]
    require(keys == [(pid, seed) for pid in sorted({k[0] for k in keys}) for seed in SEEDS],
            "expected complete adjacent seed pairs")
    edge, cloud = outcomes(observations, sides, keys)
    cats = np.array([sides["full"][key]["category"] for key in keys[::2]])
    weights = bootstrap_weights(cats)
    matched = {name: f"random_{int(masks[name].sum())}" for name in (*NOMINAL, *QUOTA)}
    result = {}
    for cat in ("overall", *CATEGORIES):
        prompts = np.ones(len(cats), dtype=bool) if cat == "overall" else cats == cat
        keep = prompts.repeat(2)
        subset = {name: m[:, keep] for name, m in masks.items()}
        result[cat] = summarize(edge[keep], cloud[keep], subset, weights[:, prompts], matched)
    return result


NAMES = dict(full="全端", cloud="全云", bce="直接 BCE", cascade="BCE 级联", regression="收益回归",
             regression_72="收益回归排前 72", bce_72="BCE 排前 72", hps_72="端侧 HPS 最低 72")


def interval(est, unit=""):
    if est["value"] is None or est["ci95"] is None:
        return "NA"
    lo, hi = est["ci95"]
    return f"{100 * est['value']:.2f}{unit} [{100 * lo:.2f}, {100 * hi:.2f}]"


def table(block, methods):
    lines = ["| 策略 | 云调用 | 实际云率 | 明显畸变 / 可判定 | 畸变率及 95% 区间 | 转云且端云均可判 | 修复 / 新增 | 对全端差值及 95% 区间（百分点） |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in methods:
        r = block[name]
        label = NAMES.get(name, f"随机 K={name.split('_')[-1]}")
        lines.append(f"| {label} | {r['cloud_calls']:g} | {r['cloud_rate']:.2%} | {r['severe']:g} / {r['judged']:g} "
                     f"| {interval(r['rate'], '%')} | {r['switched_both_judged']:g} | {r['fixed']:g} / {r['added']:g} "
                     f"| {interval(r['delta_vs_full_both'])} |")
    return lines


def markdown(summary):
    overall = summary["results"]["overall"]
    both = overall["full"]["both_judged"]
    calls = summary["cascade"]
    bce_delta = overall["bce_72"]["delta_vs_random"]
    crosses_zero = all(overall[name]["delta_vs_random"]["ci95"][0] <= 0 <=
                       overall[name]["delta_vs_random"]["ci95"][1] for name in (*NOMINAL, *QUOTA))
    lines = [
        "# 冻结路由器在结构专项上的独立能力探查",
        "",
        "**每图仅一次 AI 观察，未使用真人盲评。** 人物、物品、场景各 40 条提示，每条保留 812 和 813 两个种子，"
        "共 240 个请求。明显畸变指 AI 严重程度为 2 或 3，无法判断（NA）从对应分母中排除。",
        "",
        "## 名义预算 30%",
        "",
        f"冻结阈值下，直接 BCE、级联和收益回归的实际云率分别为 {overall['bce']['cloud_rate']:.2%}、"
        f"{overall['cascade']['cloud_rate']:.2%}、{overall['regression']['cloud_rate']:.2%}。"
        "直接 BCE 和级联的低畸变率伴随大量云调用，需与各自同量随机对照。",
        "",
        *table(overall, ["full", "cloud", *[x for name in NOMINAL for x in (name, overall[name]["matched"])]]),
        "",
        f"级联直接转云 {calls.get('cloud', 0)} 次，另有 {calls.get('cascade_cloud', 0) + calls.get('cascade_edge', 0)} "
        f"次查端侧 HPS，其中 {calls.get('cascade_cloud', 0)} 次再转云。收益回归最高分 "
        f"{summary['score_ranges']['regression'][1]:.6f}，冻结阈值为 {summary['policies']['regression']['tau']:.6f}。",
        "",
        "## 离线固定 72 个名额",
        "",
        "对全部 240 个请求一次性排序。收益回归、BCE 取高分，HPS 仅用端侧低分，遇同分按提示编号和种子升序。"
        "HPS 方案需要所有端侧图。该补充比较需要预知整批分数，不能作为在线阈值的结果。",
        "",
        *table(overall, [*QUOTA, "random_72"]),
        "",
        "## 与同量随机的配对比较",
        "",
        f"固定名额下，BCE 相对同量随机的畸变率差为 {interval(bce_delta)} 个百分点。"
        + ("各策略相对同量随机的区间均含零，本轮没有充分证据表明选择优于随机。"
           if crosses_zero else "各策略区间见下表。"),
        "",
        "差值为策略减随机，负值表示畸变减少。第一列差值按各自最终出图的可判定集计算，第二列固定在端云均可判定的请求上。",
        "",
        "| 策略 | K | 畸变率差及 95% 区间（百分点） | 端云均可判差值及 95% 区间（百分点） |",
        "|---|---:|---:|---:|",
    ]
    for name in (*NOMINAL, *QUOTA):
        r = overall[name]
        lines.append(f"| {NAMES[name]} | {r['cloud_calls']:g} | {interval(r['delta_vs_random'])} "
                     f"| {interval(r['delta_vs_random_both'])} |")
    lines.extend([
        "",
        "## 统计与冻结核验",
        "",
        f"- 端云均可判定 {both}/240 组。仅计实际转云后从明显变为不明显的修复和反向的新增。"
        f"表中对全端差值为（新增 − 修复）除以 {both}，各类使用该类对应分母。"
        "另在 `summary.json` 中按全端和策略输出都可判的配对集报告 `paired_with_full` 和 `delta_vs_full_paired`。",
        "- 每个 K 按请求全局无放回抽取，随机种子 0 至 19。随机行分别列 20 次的平均计数与平均比率，"
        "比率先逐次计算。分层结果沿用整体随机分配。",
        f"- 类内有放回抽取 40 条提示，两个种子、端云图和所有策略一起保留。固定路由和随机分配，"
        f"以种子 {BOOT_SEED} 重采样 {REPS:,} 次，取 2.5% 和 97.5% 分位数。区间逐项计算，未校正多重比较，"
        "不含 AI 观察者误差。云率按全部请求计。",
        "- 复用 `router_20261225` 的 `emb+struct`、训练种子 42、原始 LayerNorm、BCE 概率和回归原始分数。"
        "文本特征来自提示本身。级联仅在带内使用端侧 HPS。未使用云端指标、观察标签或关注部位选路，未训练、选模或重校准。",
        "- 已核对两个模型、阈值、分词器和编码器文件摘要。旧清单将嵌入路径缩短，内存中还原路径后与冻结摘要一致。"
        "原 2,960 条缓存文本的两组预测均经 CPU 复算。`routing.json` 记录阈值、文件摘要和显存，"
        "`routes.jsonl` 与 `random_masks.json` 在读 AI 观察前写出，后者按路由文件从 0 起的行号记录。",
        "- 复现时从项目根目录运行下列命令。只有 `route` 需要 GPU 0。已有完整本地路由产物（含 `pooled.npy`）"
        "时可直接在 CPU 上运行 `report`，它会核对文件摘要并逐条重放。",
        "",
        "```bash",
        "export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1",
        ".venv/bin/python -B tests/test_stage7_structure_route.py",
        ".venv/bin/python -B scripts/stage7_structure_route.py check",
        ".venv/bin/python -B scripts/stage7_structure_route.py route",
        ".venv/bin/python -B scripts/stage7_structure_route.py report",
        "```",
        "",
        "## 按类别分层",
    ])
    for cat, label in zip(CATEGORIES, ("人物", "物品", "场景")):
        block = summary["results"][cat]
        lines.extend(["", f"### {label}（端云均可判定 {block['full']['both_judged']}/80）", "",
                      *table(block, list(block))])
    return "\n".join(lines) + "\n"


def report(rows, masks, sides, reference):
    path = STAGE / "ai_review/observations.jsonl"
    results = statistics(rows, masks, sides, read_rows(path))
    routing = json.loads((OUT / "routing.json").read_text())
    summary = dict(observations="每图仅一次 AI 观察", human=False, observations_sha256=sha256_file(path),
                   routing_sha256=sha256_file(OUT / "routing.json"), reference=reference,
                   bootstrap=dict(unit="prompt_id", strata=CATEGORIES, repeats=REPS, seed=BOOT_SEED),
                   random_seeds=list(RANDOM_SEEDS), policies=routing["origin"]["policies"],
                   cascade=Counter(r["routes"]["cascade"] for r in rows),
                   score_ranges={k: [fn(r["scores"][k] for r in rows) for fn in (min, max)] for k in OBJECTIVES},
                   results=results)
    write_json(OUT / "summary.json", summary)
    write(OUT / "RESULTS.md", markdown(summary))
    print(OUT / "RESULTS.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "route", "report"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    models, origin = load_frozen()
    sides, texts = load_aux()
    origin["aux_sha256"] = {s: sha256_file(STAGE / f"structure/{s}/aux.jsonl") for s in sides}
    origin["code_sha256"] = {p: sha256_file(ROOT / p) for p in
                             ("ecflux/router/features.py", "ecflux/router/model.py", "ecflux/router/policies.py",
                              "ecflux/flux_utils.py", "scripts/train_router.py")}
    if args.action == "check":
        verify_encoder(origin["encoder"])
        print(len(texts), len(sides["full"]), check_reference(models, origin["encoder"]))
    elif args.action == "route":
        route(texts, sides, models, origin)
    else:
        rows, masks = replay(texts, sides, models, origin)
        report(rows, masks, sides, check_reference(models, origin["encoder"]))


if __name__ == "__main__":
    main()
