"""Snapshot a formal router run without importing model code or taking writer locks.

.venv/bin/python scripts/router_run_manifest.py --out outputs/router_20261225 --partial
"""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import statistics
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SIDES = ("edge", "cloud")
SPLITS = ("development", "test")
CONFIG = "configs/router_20261225.yaml"
RESULTS = (
    "replay/routes.jsonl.gz", "replay/policies.jsonl", "replay/random_masks.jsonl",
    "results/summary.json", "results/summary.md", "results/methods.csv", "results/by_category.csv",
    "results/comparisons.csv", "results/random_runs.csv", "classification/metrics.json",
    "classification/metrics.csv", "classification/seed_summary.csv", "live/summary.json",
)


def check(actual, expected, field):
    if actual != expected:
        raise ValueError(f"{field} mismatch: {actual!r} != {expected!r}")


def number(value, field):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def timestamp(value):
    t = datetime.fromisoformat(value)
    if t.tzinfo is None:
        raise ValueError(f"missing timezone: {value}")
    return t.timestamp()


class Snapshot:
    """Hash the same bytes that we parse. Only append-only logs may have a partial tail."""

    def __init__(self, root, partial):
        self.root = root
        self.partial = partial
        self.pending = set()
        self.files = {}
        self.code = {}

    def read(self, name, *, log=False, repo=False):
        base = REPO if repo else self.root
        path = base / name
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"path outside {base}: {name}")
        if not path.is_file():
            self.pending.add(str(name))
            return b""
        with path.open("rb") as stream:
            data = stream.read(path.stat().st_size)
        if log and self.partial and data and not data.endswith(b"\n"):
            self.pending.add(f"{name}: unfinished last line")
            data = data[:data.rfind(b"\n") + 1]
        table = self.code if repo else self.files
        table[str(name)] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        return data

    def document(self, name, *, repo=False):
        data = self.read(name, repo=repo)
        if not data and str(name) in self.pending:
            return {}
        doc = json.loads(data)
        if not isinstance(doc, dict) or not doc:
            raise ValueError(f"invalid or empty document: {name}")
        return doc

    def rows(self, name, *, log=False):
        for n, line in enumerate(self.read(name, log=log).splitlines(), 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
            except ValueError as exc:
                raise ValueError(f"{name}:{n}: {exc}") from exc
            yield row

    def fingerprint(self, name, expected=None, *, repo=False):
        name = str(name)
        table = self.code if repo else self.files
        if name not in table:
            self.read(name, repo=repo)
        digest = table.get(name, {}).get("sha256")
        if expected is not None and digest is not None:
            check(digest, expected, f"{name} SHA256")
        return digest


def sample_usage(data):
    devices = defaultdict(list)
    by_time = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(data.decode())):
        gpu, stamp = row["gpu"], row["time_bjt"]
        t = timestamp(stamp)
        util = number(float(row["util_percent"]), "util_percent")
        if util > 100 or gpu in by_time[t] or not gpu.isdigit():
            raise ValueError(f"invalid or duplicate GPU sample: {gpu} {stamp}")
        by_time[t][gpu] = util
        devices[gpu].append((t, stamp, util, number(int(row["used_mib"]), "used_mib"),
                             number(float(row["power_w"]), "power_w")))
    if not devices:
        return []

    def summarize(gpu, samples):
        return dict(scope="sampling", gpu=gpu, samples=len(samples), start=min(samples)[1], end=max(samples)[1],
                    mean_util_percent=statistics.mean(s[2] for s in samples),
                    peak_used_mib=max(s[3] for s in samples), mean_power_w=statistics.mean(s[4] for s in samples))

    rows = [summarize(g, devices[g]) for g in sorted(devices, key=int)]
    # A node sample is the simultaneous mean utilization and summed board power.
    complete = {t for t, group in by_time.items() if len(group) == len(devices)}
    if complete:
        power = Counter()
        for samples in devices.values():
            for t, _, _, _, watts in samples:
                power[t] += watts
        combined = [(t, stamp, statistics.mean(by_time[t].values()), mem, power[t])
                    for t, stamp, _, mem, _ in next(iter(devices.values())) if t in complete]
        node = summarize("all", combined)
        node["peak_used_mib"] = max(s[3] for samples in devices.values() for s in samples if s[0] in complete)
        node["incomplete_samples"] = len(by_time) - len(complete)
        rows.append(node)
    return rows


def union_seconds(intervals):
    total, right = 0.0, -math.inf
    for start, end in sorted(intervals):
        total += max(0, end - max(start, right))
        right = max(right, end)
    return total


def command_usage(snapshot):
    groups = defaultdict(list)
    sources = {}
    for row in snapshot.rows("commands.jsonl", log=True):
        task, raw = row["task"], str(row["gpu"])
        start = timestamp(row["start"])
        end = start + number(row["seconds"], f"{task} seconds")
        gpus = raw.split(",") if raw else []
        if len(set(gpus)) != len(gpus) or any(not g.isdigit() for g in gpus):
            raise ValueError(f"invalid gpu list for {task}")
        script = next((s for s in row.get("argv", []) if s.endswith(".py")), "")
        if row.get("source_sha256"):
            script = str((REPO / script).relative_to(REPO))
            sources[script] = snapshot.fingerprint(script, row["source_sha256"], repo=True)
        stage = task
        if Path(script).stem in ("run_router_bench", "score_router_aux") or task.startswith(
                tuple(f"{split}-{side}-" for split in SPLITS for side in SIDES)):
            stage = "aux" if task.endswith("-aux") else "bench"
        item = (start, end, gpus, row["returncode"])
        groups[stage].append(item)
        if stage in ("bench", "aux"):
            groups["scoring"].append(item)
        groups["all"].append(item)
    rows = []
    for stage, items in sorted(groups.items()):
        by_gpu = defaultdict(list)
        for start, end, devices, _ in items:
            for gpu in devices:
                by_gpu[gpu].append((start, end))
        rows.append(dict(scope="command", stage=stage, count=len(items), failures=sum(i[3] != 0 for i in items),
                         start=datetime.fromtimestamp(min(i[0] for i in items), timezone.utc).isoformat(),
                         end=datetime.fromtimestamp(max(i[1] for i in items), timezone.utc).isoformat(),
                         gpu=",".join(sorted(by_gpu)), wall_s=union_seconds((a, b) for a, b, _, _ in items),
                         gpu_s=sum(union_seconds(v) for v in by_gpu.values())))
    return rows, sources


def generation(snapshot, split, side, protocol, prompts):
    meta = snapshot.document(f"{split}/generation_{side}.json")
    audit = snapshot.document(f"{split}/audit_{side}.json")
    seeds = protocol["seeds"]
    if meta:
        snapshot.fingerprint("data_v3/prompts.jsonl", meta["input_sha256"])
        snapshot.fingerprint(CONFIG, meta["config_sha256"], repo=True)
        check(meta["seeds"], seeds, "generation seeds")
    base = snapshot.root / split
    paths = sorted((base / "pairs" / side).glob("shard-*/index.jsonl"))
    if not paths or (meta and len(paths) < meta["shards"]):
        snapshot.pending.add(f"{split}/pairs/{side}: missing shards")
    if meta and len(paths) > meta["shards"]:
        raise ValueError(f"extra shards for {split}/{side}")
    seen, indexes, devices = set(), {}, set()
    new, reused = [], 0
    for path in paths:
        name = str(path.relative_to(snapshot.root))
        for row in snapshot.rows(name, log=True):
            key = row["prompt_id"], row["seed"]
            if key in seen or key[1] not in seeds or row["model_id"] != side or row["status"] != "ok":
                raise ValueError(f"{name}: duplicate or invalid generation key {key}")
            seen.add(key)
            if prompts:
                prompt = prompts.get(key[0])
                if not prompt or (prompt["split"] == "test") != (split == "test"):
                    raise ValueError(f"{name}: unexpected prompt {key}")
                for field in ("prompt", "category", "split"):
                    check(row[field], prompt[field], f"{key} {field}")
            check(row["generation_config"], protocol["config"], "generation config")
            fingerprints = protocol["model_fingerprints"]
            check(row["model_fingerprint"], fingerprints.setdefault(side, row["model_fingerprint"]), side)
            timing = row["runtime"]
            if timing.get("reused_from"):
                reused += 1
            else:
                devices.add(str(timing["gpu"]))
                new.append(timing)
        indexes[str(path.relative_to(base))] = snapshot.fingerprint(name)
    report = dict(n=len(seen), new=len(new), reused=reused, observed_gpus=sorted(devices),
                  index_sha256=indexes, generation_seconds=sum(number(r["seconds"], "seconds") for r in new),
                  load_seconds=sum(number(r["load_s"], "load_s") for r in new))
    for field in ("peak_allocated_bytes", "peak_reserved_bytes"):
        report[field] = max((number(r[field], field) for r in new), default=0)
    if meta:
        if prompts:
            count = sum((p["split"] == "test") == (split == "test") for p in prompts.values())
            check(meta["expected"], count * len(seeds), f"{split}/{side} expected images")
        if report["n"] < meta["expected"] and not audit:
            snapshot.pending.add(f"{split}/{side}: {len(seen)}/{meta['expected']} images")
        else:
            check(report["n"], meta["expected"], f"{split}/{side} images")
    if audit:
        snapshot.fingerprint("data_v3/prompts.jsonl", audit["input_sha256"])
        check(audit["generation_config"], protocol["config"], "audited generation config")
        check(audit["model_fingerprint"], protocol["model_fingerprints"].get(side), "audited model")
        for field, value in dict(report, side=side, split=split).items():
            check(audit[field], value, f"{split}/{side} audit {field}")
    return dict(scope="generation", split=split, side=side, gpu=",".join(sorted(devices)),
                count=len(seen), new=len(new), reused=reused, gpu_s=report["generation_seconds"],
                load_gpu_s=report["load_seconds"], peak_allocated_bytes=report["peak_allocated_bytes"],
                peak_reserved_bytes=report["peak_reserved_bytes"])


def live_usage(snapshot, live):
    policies = {}
    seen = set()
    for row in snapshot.rows("live/routes.jsonl", log=True):
        key = row["policy_id"], row["prompt_id"], row["seed"]
        if key in seen:
            raise ValueError(f"duplicate live request {key}")
        seen.add(key)
        stats = policies.setdefault(key[0], dict(scope="live", stage=key[0], count=0, failures=0, wall_s=0))
        stats["count"] += 1
        stats["failures"] += int(row["status"] != "ok")
        stats["wall_s"] += number(row["latency_s"], "latency_s")
    if live:
        check(live["concurrency"], 1, "live concurrency")
    summary = snapshot.document("live/summary.json")
    if summary:
        expected = {p["policy_id"]: (p["n"], p["failures"]) for p in summary["policies"]}
        check({k: (v["count"], v["failures"]) for k, v in policies.items()}, expected, "live summary")
    if not policies:
        snapshot.pending.add("live/routes.jsonl: no requests")
        return []
    total = {field: sum(row[field] for row in policies.values()) for field in ("count", "failures", "wall_s")}
    return [*policies.values(), dict(scope="live", stage="all", **total)]


def inventory(snapshot):
    split = snapshot.document("data_v3/split_manifest.json")
    prompts = {}
    groups = {}
    for row in snapshot.rows("data_v3/prompts.jsonl"):
        pid = row["prompt_id"]
        if pid in prompts:
            raise ValueError(f"duplicate prompt_id {pid}")
        prompts[pid] = row
        check(groups.setdefault(row["group_id"], row["split"]), row["split"], f"group split {pid}")
    if split:
        check(split["version"], 3, "inventory version")
        for field, filename in (("inventory", "prompts.jsonl"), ("latency", "latency_prompts.jsonl"),
                                ("sampling_table", "sampling_table.json"), ("isolation_audit", "isolation_audit.json")):
            snapshot.fingerprint(f"data_v3/{filename}", split[field + "_sha256"])
        for name, digest in split["source_sha256"].items():
            snapshot.fingerprint(f"data/benchmarks/T2I-CompBench/{name}", digest, repo=True)
        if prompts:
            check(dict(Counter(p["split"] for p in prompts.values())), split["split_counts"], "split counts")
    return split, prompts


def weights(snapshot):
    receipt = snapshot.document("weights/router-models-receipt.json", repo=True)
    sums = {}
    sizes = {}
    for table, filename in ((sums, "MODEL_SHA256SUMS"), (sizes, "MODEL_MANIFEST.tsv")):
        for line in snapshot.read("weights/" + filename, repo=True).decode().splitlines():
            value, name = line.split(None, 1)
            if name in table or ".." in Path(name).parts or Path(name).is_absolute():
                raise ValueError(f"invalid weight entry {name}")
            table[name] = int(value) if table is sizes else value
    if sums and sizes:
        check(set(sums), set(sizes), "weight files")
    for name, size in sizes.items():
        path = REPO / "weights" / name
        if path.is_file():
            check(path.stat().st_size, size, name)
        else:
            snapshot.pending.add(f"weights/{name}")
    for component in receipt.values():
        for name, meta in component["files"].items():
            if sums:
                check(sums.get(name), meta["sha256"], name)
            if sizes:
                check(sizes.get(name), meta["size"], name)
    return dict(receipt=receipt, files=len(sums), bytes=sum(sizes.values()),
                verification="Receipt and SHA256 inventory cross-checked against sizes. No weight binaries rehashed.",
                hps_sha256=sums.get("hpsv2/HPS_v2.1_compressed.pt"),
                clip_sha256=sums.get("clip-vit-large-patch14/model.safetensors")), sums


def scoring(snapshot, split, side, categories, sums, seeds):
    reports = {}
    base = Path(split) / "bench" / side
    aux = f"{split}/aux/{side}/per_image.jsonl"
    snapshot.fingerprint(aux)
    available = {p.parent.name for p in (snapshot.root / base).glob("*/summary.json")}
    for category in sorted(set(categories) | available):
        folder = base / category
        report = snapshot.document(folder / "summary.json")
        if not report:
            continue
        if categories and category not in categories:
            raise ValueError(f"unexpected benchmark category {folder}")
        for key, value in dict(model_id=side, category=category, metric="t2icompbench", verified=True,
                               seeds=seeds).items():
            check(report[key], value, f"{folder} {key}")
        snapshot.fingerprint(folder / "per_image.jsonl", report["per_image_sha256"])
        snapshot.fingerprint(folder / "mapping.jsonl", report["mapping_sha256"])
        for path, digest in report["evaluator_sha256"].items():
            resolved = (REPO / path).resolve()
            if resolved.is_relative_to(REPO / "weights"):
                if sums:
                    check(sums.get(str(resolved.relative_to(REPO / "weights"))), digest, path)
            else:
                snapshot.fingerprint(path, digest, repo=True)
        check(set(report["checks"]), set(report["components"]), f"{folder} components")
        for component in report["checks"].values():
            check(component["mapping_sha256"], report["mapping_sha256"], str(folder))
            if component["abs_error"] > component["atol"]:
                raise ValueError(f"official mean mismatch for {folder}")
            for key in ("result", "summary"):
                name = Path(component[key + "_path"]).relative_to(snapshot.root)
                snapshot.fingerprint(name, component[key + "_sha256"])
        reports[category] = {k: report[k] for k in ("n_images", "components", "official_mean", "evaluator_sha256")}
    return reports


def models_and_thresholds(snapshot, primary, live, prompts):
    models = snapshot.document("models/manifest.json")
    if models:
        snapshot.fingerprint("data_v3/prompts.jsonl", models["prompts_sha256"])
        snapshot.fingerprint("development/labels/labels.jsonl", models["labels_sha256"])
        snapshot.fingerprint("models/predictions.jsonl", models["predictions_sha256"])
        for model in models["models"]:
            snapshot.fingerprint("models/" + model["checkpoint"], model["sha256"])
    frozen = snapshot.document("replay/frozen.json")
    for name, digest in frozen.items():
        snapshot.fingerprint(name, digest)
    router = f"models/{primary['objective']}/{primary['features']}/seed_{primary['train_seed']}/router.pt"
    expected = {"data_v3/prompts.jsonl", "models/manifest.json", "models/predictions.jsonl",
                "replay/thresholds.json", router}
    if frozen and expected - frozen.keys():
        raise ValueError(f"incomplete frozen lock: {sorted(expected - frozen.keys())}")
    thresholds = snapshot.document("replay/thresholds.json")
    selected = {}
    if thresholds:
        check(thresholds["split"], "calib", "threshold split")
        if prompts:
            check(set(thresholds["calib_prompt_ids"]), {p for p in prompts if prompts[p]["split"] == "calib"},
                  "calibration prompt IDs")
        for policy in thresholds["policies"]:
            if all(policy[k] == v for k, v in primary.items()):
                if policy["strategy"] in selected:
                    raise ValueError("duplicate primary threshold")
                selected[policy["strategy"]] = policy
        check(set(selected), {"direct", "cascade"}, "primary thresholds")
    if live:
        snapshot.fingerprint(router, live["router_sha256"])
        snapshot.fingerprint("data_v3/latency_prompts.jsonl", live["prompts_sha256"])
        if selected:
            check(live["tau"], selected["direct"]["tau"], "live tau")
            for field in ("tau", "band", "hps_gate"):
                check(live["cascade_tau" if field == "tau" else field], selected["cascade"][field], field)
    return dict(primary=primary, checkpoint=router, frozen=frozen, thresholds=selected,
                models=models.get("models", []), rule=models.get("rule"))


def collect(snapshot):
    cfg = yaml.safe_load(snapshot.read(CONFIG, repo=True))
    base = yaml.safe_load(snapshot.read("configs/base.yaml", repo=True))
    exp = cfg["experiment"]
    config = {key: cfg["collab"][key] for key in ("width", "height", "steps", "guidance_scale")}
    config.update(device=base["device"], dtype=base["dtype"], max_sequence_length=base["data"]["max_sequence_length"])
    protocol = dict(config=config, seeds=exp["seeds"], model_fingerprints={}, labels=cfg["labels"],
                    budgets=exp["budgets"], bootstrap=exp["bootstrap"], train_seeds=exp["train_seeds"],
                    edge_transformer=exp["edge_transformer"], batch_size=1)
    for pattern in ("scripts/*router*.py", "ecflux/router/*.py", "ecflux/metrics.py", "ecflux/generation.py",
                    "ecflux/flux_utils.py", "configs/router.yaml", "requirements*.txt"):
        for path in sorted(REPO.glob(pattern)):
            snapshot.fingerprint(path.relative_to(REPO), repo=True)
    data, prompts = inventory(snapshot)
    if data:
        check(data["generation_seeds"], exp["seeds"], "inventory seeds")
    weights_info, sums = weights(snapshot)
    samples = sample_usage(snapshot.read("gpu.csv", log=True))
    if not samples or samples[-1]["gpu"] != "all":
        snapshot.pending.add("gpu.csv: no complete node samples")
    commands, sources = command_usage(snapshot)
    if not commands:
        snapshot.pending.add("commands.jsonl: no completed commands")
    live = snapshot.document("live/manifest.json")
    if live:
        check(live["generation_config"], {k: v for k, v in config.items() if k != "device"}, "live config")
        check(live["generation_seeds"], exp["seeds"], "live seeds")
        if weights_info["hps_sha256"]:
            check(live["hps_sha256"], weights_info["hps_sha256"], "live HPS")
    models = models_and_thresholds(snapshot, exp["primary"], live, prompts)
    scorers = dict(hps="HPSv2.1", clip="openai/clip-vit-large-patch14", benchmark="T2I-CompBench", reports={})
    resources = list(samples)
    for split in SPLITS:
        for side in SIDES:
            generated = generation(snapshot, split, side, protocol, prompts)
            resources.append(generated)
            categories = data.get("categories", [])
            reports = scoring(snapshot, split, side, categories, sums, exp["seeds"])
            scorers["reports"][f"{split}/{side}"] = reports
            if categories and len(reports) == len(categories) and generated["count"]:
                check(sum(r["n_images"] for r in reports.values()), generated["count"], f"{split}/{side} scores")
        labels = snapshot.document(f"{split}/labels/manifest.json")
        if labels:
            snapshot.fingerprint("data_v3/prompts.jsonl", labels["prompts_sha256"])
            check(labels["seeds"], exp["seeds"], "label seeds")
            for side, digest in protocol["model_fingerprints"].items():
                check(labels["model_fingerprints"][side], digest, f"{side} label fingerprint")
        for name, count in (("labels", "output_rows"), ("requests", "request_rows")):
            path = f"{split}/labels/{name}.jsonl"
            n = sum(1 for _ in snapshot.rows(path))
            if labels and path in snapshot.files:
                check(n, labels[count], path)
    resources.extend(commands)
    resources.extend(live_usage(snapshot, live))
    if (snapshot.root / "classification/metrics.json").is_file():
        metrics = snapshot.document("classification/metrics.json")
        snapshot.fingerprint("test/labels/labels.jsonl", metrics["labels_sha256"])
        snapshot.fingerprint("models/predictions.jsonl", metrics["predictions_sha256"])
    results = {name: snapshot.fingerprint(name) for name in RESULTS}
    for folder in ("results", "classification", "live_audit", "examples"):
        for path in sorted((snapshot.root / folder).glob("*")):
            if path.is_file() and path.suffix in (".md", ".csv", ".json", ".png"):
                name = str(path.relative_to(snapshot.root))
                results[name] = snapshot.fingerprint(name)
    scopes = dict(sampling="All node processes. Node utilization averages simultaneous complete samples.",
                  generation="Sum of per-image wall seconds on each GPU. Load listed separately. Reuse excluded.",
                  command="Completed attempts only. Union of intervals for wall time, union per assigned GPU for GPU seconds.",
                  live="Serial request latencies, including nested CUDA events. No loading, warmup or I/O.",
                  overlap="Do not add scopes together. All and scoring rows include their component stages.")
    return dict(version=1, partial=snapshot.partial, created_utc=datetime.now(timezone.utc).isoformat(),
                pending=sorted(snapshot.pending), root=str(snapshot.root), files=snapshot.files,
                hardware=dict(sampled_gpus=[s["gpu"] for s in samples if s["gpu"] != "all"],
                              live_devices=live.get("models"), torch_version=live.get("torch_version"),
                              report_host=platform.node(), machine=platform.machine()),
                generation=protocol, data_v3=data, weights=weights_info, router=models, scorers=scorers,
                code_root=str(REPO), code=snapshot.code, command_source_sha256=sources, live=live,
                results=results, resource_scopes=scopes, resources=resources)


def markdown(report):
    rows = report["resources"]
    state = "阶段快照" if report["partial"] else "完整核验"
    lines = [f"# 路由实验资源账单 · {state}", "", f"采集于 {report['created_utc']}，"
             f"待齐项 {len(report['pending'])} 个，详见 `run_manifest.json`。"]

    def table(scope, title, note, labels, keys):
        lines.extend(["", f"## {title}", "", note, "", "| " + " | ".join(labels) + " |",
                      "|" + "---|" * len(keys)])
        for row in rows:
            if row["scope"] == scope:
                cells = [row[k] / 1024**3 if k.endswith("_bytes") else row.get(k, "") for k in keys]
                lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in cells) + " |")

    table("sampling", "整机采样", "包含节点上所有进程。all 仅取各卡同时有记录的时间点，利用率按卡平均，"
          "功率按卡求和，显存峰值取单卡最大值。均值按采样点计算。",
          ["GPU", "首条", "末条", "样本", "平均利用率 %", "峰值 MiB", "平均功率 W"],
          ["gpu", "start", "end", "samples", "mean_util_percent", "peak_used_mib", "mean_power_w"])
    table("generation", "正式生成", "仅累计逐张新图的 GPU 墙钟秒，模型加载另列。复用图不计历史耗时。"
          "各卡并行时间分别计入 GPU 秒，显存为进程单卡峰值。",
          ["集合", "端", "GPU", "新图", "复用", "生成 GPU 秒", "加载 GPU 秒", "分配峰值 GiB", "保留峰值 GiB"],
          ["split", "side", "gpu", "new", "reused", "gpu_s", "load_gpu_s", "peak_allocated_bytes", "peak_reserved_bytes"])
    table("command", "已结束命令", "按 commands.jsonl 汇总，包含重试。墙钟取时间并集，占卡秒按分配卡分别取并集再求和。"
          "空卡号表示 CPU。scoring 合并 bench 和 aux，all 合并全部命令。汇总行、生成明细和实跑明细不可相加。"
          "未结束及未登记命令不计入占卡范围。",
          ["阶段", "GPU", "命令数", "失败", "墙钟秒", "占卡秒"], ["stage", "gpu", "count", "failures", "wall_s", "gpu_s"])
    table("live", "双卡串行实跑", "逐请求累计 latency_s，排除加载、预热及写盘。云端 CUDA 事件已包含在生成时间内。"
          "all 为各策略合计。", ["策略", "请求", "失败", "墙钟秒"], ["stage", "count", "failures", "wall_s"])
    return "\n".join(lines) + "\n"


def run(root, partial=False):
    root = Path(root).resolve(strict=True)
    report = collect(Snapshot(root, partial))
    if report["pending"] and not partial:
        raise ValueError("incomplete run: " + ", ".join(report["pending"]))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        with (folder / "resources.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = dict.fromkeys(k for row in report["resources"] for k in row)
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(report["resources"])
        (folder / "resources.md").write_text(markdown(report), encoding="utf-8")
        report["resource_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
        (folder / "run_manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in ("resources.csv", "resources.md", "run_manifest.json"):
            (folder / name).replace(root / name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--partial", action="store_true", help="report incomplete stages and snapshot growing logs")
    args = parser.parse_args(argv)
    try:
        report = run(args.out, args.partial)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{len(report['files'])} files, {len(report['pending'])} pending -> {args.out / 'run_manifest.json'}")


if __name__ == "__main__":
    main()
