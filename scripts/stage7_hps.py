"""Stage 7 evaluation on the filtered four-category HPSv2 subset.

    python scripts/stage7_hps.py check
    python scripts/stage7_hps.py run n4_mix_s683_2400
    python scripts/stage7_hps.py summary

Only `run` uses the external scheduler's single visible GPU. The caller holds
the device lock and schedules each model once at a time.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_images import CHECKPOINTS, read, write  # noqa: E402
from stage7_train import ROOT, OUT  # noqa: E402


FOLDER = OUT / "hpsv2_filtered"
CATEGORIES = ("anime", "concept-art", "paintings", "photo")
EXCLUDE = ("bikini", "pinup", "pin-up", "pin up", "miniskirt", "curvy anime girl")
REVISION = "b9517430f34b1080d4f741118d2a440155a165cd"
ARMS = ("v4_mix", "n4_mix", "rf_mix")
SEEDS = (683, 684)
HISTORY = ("base", "pruned", "full", "cloud")
MODELS = {f"{arm}_s{seed}_2400": seed for arm in ARMS for seed in SEEDS}
MODELS.update(dict.fromkeys(HISTORY))
PRIMARY = "n4_mix-v4_mix"
METRICS = {"hps": "HPSv2.1", "clip": "CLIP"}
BATCH = 4
DRAWS = 10_000
BOOTSTRAP_SEED = 7241
HPS_WEIGHT = "hpsv2/HPS_v2.1_compressed.pt"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            sha.update(chunk)
    return sha.hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(text):
    return " ".join(text.casefold().split())


def text_stats(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[normalized(r["prompt"])].append(r["prompt_id"])
    return dict(count=len(rows), categories=dict(Counter(r["category"] for r in rows)),
                exact_distinct=len({r["prompt"] for r in rows}), normalized_distinct=len(groups),
                duplicate_groups=[ids for ids in groups.values() if len(ids) > 1])


def training_audit(rows, path, cache, count):
    sha = digest(path)
    if (cache / "source.sha256").read_text().strip() != sha:
        raise ValueError(f"training source receipt mismatch: {path}")
    texts = set()
    with path.open(encoding="utf-8") as stream:
        n = 0
        for n, line in enumerate(stream, 1):
            item = json.loads(line)
            text = item["caption"]
            if not isinstance(text, str) or not text.strip() or item.get("prompt", text) != text:
                raise ValueError(f"invalid caption at {path}:{n}")
            texts.add(normalized(text))
    if n != count:
        raise ValueError(f"expected {count} training rows at {path}, got {n}")
    overlap = [r["prompt_id"] for r in rows if normalized(r["prompt"]) in texts]
    if overlap:
        raise ValueError(f"{path} overlaps original HPSv2 at {overlap}")
    return dict(count=n, normalized_distinct=len(texts), sha256=sha, overlap=len(overlap))


def prompts():
    """Verify all source rows before filtering, retaining their one-based line IDs."""
    source = ROOT / "data/benchmarks/hpsv2"
    receipt = load(source / "receipt.json")
    if (receipt["repo"] != "zhwang/HPDv2" or receipt["revision"] != REVISION
            or set(receipt["benchmark"]) != set(CATEGORIES)):
        raise ValueError("unexpected HPSv2 receipt")
    original, hashes = [], {}
    for category in CATEGORIES:
        info = receipt["benchmark"][category]
        raw = source / "benchmark" / f"{category}.json"
        txt = source / f"{category}.txt"
        if info["count"] != 800 or info["sha256"] != digest(raw):
            raise ValueError(f"invalid HPSv2 receipt for {category}")
        texts = txt.read_text(encoding="utf-8").splitlines()
        # The receipt covers the JSON. Local TXT exports collapse internal whitespace.
        data = load(raw)
        if (not isinstance(data, list) or len(data) != 800
                or any(not isinstance(s, str) or not s.strip() for s in data)
                or texts != [" ".join(s.split()) for s in data]):
            raise ValueError(f"wrong text, count or order in {txt}")
        hashes[category] = digest(txt)
        original.extend(dict(category=category, line=line, prompt_id=f"{category}-{line:03d}", prompt=text)
                        for line, text in enumerate(texts, 1))

    training = {
        "train_A": training_audit(original, ROOT / "data/composition_followup/train_A.jsonl",
                                  ROOT / "data/cache/stage7_A", 51200),
        "synthetic": training_audit(original, OUT / "synthetic/train.jsonl", ROOT / "data/cache/stage7_B", 1024),
    }
    excluded = {cat: [] for cat in CATEGORIES}
    kept = []
    for r in original:
        text = normalized(r["prompt"])
        if any(term in text for term in EXCLUDE):
            excluded[r["category"]].append(r["line"])
        else:
            kept.append(dict(r, seed=42, batch_index=len(kept) % BATCH))
    if {r["category"] for r in kept} != set(CATEGORIES):
        raise ValueError("empty category after filtering")
    audit = dict(dataset="HPSv2 filtered subset", revision=REVISION, receipt_sha256=digest(source / "receipt.json"),
                 txt_sha256=hashes, category_order=list(CATEGORIES), training=training,
                 original=text_stats(original), filtered=text_stats(kept), exclude_terms=list(EXCLUDE),
                 excluded_lines=excluded, prompts_sha256=fingerprint(kept))
    return kept, audit


def weight_receipts(name, *, verify):
    """Hash large weights on the worker. Reports recheck the recorded receipts."""
    weights = ROOT / "weights"
    sums = {}
    for line in (weights / "MODEL_SHA256SUMS").read_text().splitlines():
        sha, key = line.split(maxsplit=1)
        if key in sums or not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError(f"invalid weight receipt for {key}")
        sums[key] = sha
    files = {}

    def add(key, path=None):
        if key not in sums:
            raise ValueError(f"missing weight receipt for {key}")
        files[path or weights / key] = sums[key]

    add(HPS_WEIGHT)
    add("clip-vit-large-patch14/model.safetensors")
    pipe = f"FLUX.2-klein-base-{'9B' if name == 'cloud' else '4B'}"
    parts = ["text_encoder", "vae"]
    if name in ("base", "cloud"):
        parts.append("transformer")
    for part in parts:
        prefix = f"{pipe}/{part}/"
        keys = {key for key in sums if key.startswith(prefix) and key.endswith(".safetensors")}
        if not keys or keys != {prefix + p.name for p in (weights / prefix).glob("*.safetensors")}:
            raise ValueError(f"inconsistent weight shards under {prefix}")
        for key in sorted(keys):
            add(key)
    if name in ("pruned", "full"):
        source = "stage5_main_pruned" if name == "pruned" else "stage5_main_long"
        for file in ("model.safetensors", "prune_spec.json"):
            add(f"hf_models/ecflux/{source}/{file}", ROOT / CHECKPOINTS[name] / file)
    elif name not in HISTORY:
        folder = OUT / "train" / name
        receipt = load(folder / "complete.json")
        config = load(folder / "run_config.json")["config"]
        distill = config["distill"]
        flags = (distill["use_vel"], distill["use_hid"], distill["use_attn"])
        arm = name.split("_")[0]
        if (config["seed"] != MODELS[name] or config["train"]["max_steps"] != 2400
                or config["data"]["fixed_mix_seed"] != 20261228
                or flags != (arm != "rf", arm == "n4", arm == "n4")
                or (arm != "rf" and config["paths"]["teacher_pipeline"] != f"weights/{pipe}")
                or not re.search(r"\bstep=2399\b", receipt["last_step"])
                or re.search(r"=(?:nan|[+-]?inf)\b", receipt["last_step"], re.I)
                or not re.fullmatch("[0-9a-f]{64}", receipt["sha256"])):
            raise ValueError(f"invalid training receipt for {name}")
        files[folder / "final/model.safetensors"] = receipt["sha256"]
        spec = folder / "final/prune_spec.json"
        files[spec] = digest(spec)
    for path, expected in files.items():
        if verify and digest(path) != expected:
            raise ValueError(f"weight SHA256 mismatch: {path}")
    return {str(path.relative_to(ROOT)): sha for path, sha in files.items()}


def settings(name, audit, *, verify):
    return dict(model=name, train_seed=MODELS[name], dataset=audit, batch=BATCH, seed=42,
                side=512, steps=20, cfg=4.0, samples=1, metrics=METRICS,
                weights=weight_receipts(name, verify=verify))


class GenerationGrid:
    """Adapt stage7_eval's sequential slices to durable per-batch receipts."""

    def __init__(self, folder, rows, config):
        self.folder = folder
        self.paths = [folder / f"{i:05d}/samples/0000.png" for i in range(len(rows))]
        self.config_sha = fingerprint(config)
        self.meta = [dict(r, model=folder.name, train_seed=config["train_seed"],
                          settings_sha256=self.config_sha, image_path=str(p.relative_to(ROOT)))
                     for r, p in zip(rows, self.paths, strict=True)]
        self.hashes = {}
        self.pending = None

    def __len__(self):
        return len(self.meta)

    def receipt(self, start):
        return self.folder / "batches" / f"{start:05d}.json"

    def check_batch(self, start, *, commit=False):
        paths = self.paths[start:start+BATCH]
        hashes = []
        for i, path in enumerate(paths, start):
            if load(path.parents[1] / "metadata.jsonl") != self.meta[i]:
                raise ValueError(f"wrong image metadata: {path}")
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing image: {path}")
            hashes.append(digest(path))
        receipt = dict(start=start, settings_sha256=self.config_sha, image_sha256=hashes)
        mark = self.receipt(start)
        if commit:
            write(mark, encode(receipt))
        elif load(mark) != receipt:
            raise ValueError(f"batch or image SHA256 mismatch: {mark}")
        self.hashes.update(enumerate(hashes, start))

    def scan(self, *, resume=False):
        for start in range(0, len(self), BATCH):
            if self.receipt(start).exists():
                self.check_batch(start)
            elif not resume:
                raise ValueError(f"missing batch receipt: {self.receipt(start)}")
            else:
                # generate skips a whole batch if every PNG exists. Never accept
                # an uncommitted batch after a crash, even with all PNGs present.
                paths = self.paths[start:start+BATCH]
                if all(p.is_file() for p in paths):
                    paths[0].unlink()

    def finish_batch(self):
        if self.pending is not None:
            self.check_batch(self.pending, commit=True)
            self.pending = None

    def __getitem__(self, batch):
        # generate asks for meta[i:i+4] only after atomically saving the prior
        # batch. Keep its generator loaded once and commit at that boundary.
        if not isinstance(batch, slice) or batch != slice(batch.start, batch.start + BATCH):
            raise ValueError("unexpected stage7_eval batch layout")
        self.finish_batch()
        if batch.start not in self.hashes:
            self.pending = batch.start
        return self.meta[batch]

    def records(self):
        if len(self.hashes) != len(self):
            raise ValueError(f"incomplete image grid: {self.folder}")
        return [dict(row, image_sha256=self.hashes[i]) for i, row in enumerate(self.meta)]


def scores(path, expected):
    """Return aligned HPS/CLIP vectors, allowing a different JSONL row order."""
    remaining = {r["prompt_id"]: (i, r) for i, r in enumerate(expected)}
    values = np.empty((len(expected), len(METRICS)))
    for row in read(path):
        item = remaining.pop(row["prompt_id"], None)
        if item is None:
            raise ValueError(f"unexpected or duplicate prompt in {path}")
        i, meta = item
        for j, key in enumerate(METRICS):
            val = row.pop(key, None)
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ValueError(f"invalid {key} in {path} at {i}")
            values[i, j] = val
        if encode(row) != encode(meta):
            raise ValueError(f"unpaired prompt or image in {path} at {i}")
    if remaining:
        raise ValueError(f"incomplete scores in {path}")
    return values


def evaluation(name, rows, audit, *, run=False):
    """Validate a completed run, or resume one externally scheduled worker."""
    folder = FOLDER / name
    config = settings(name, audit, verify=run)
    lock = folder / "settings.json"
    mark = folder / "complete.json"
    aux = folder / "aux.jsonl"
    if run and not lock.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise ValueError(f"missing settings in nonempty {folder}")
        write(lock, encode(config))
    if load(lock) != config:
        raise ValueError(f"changed evaluation settings: {folder}")
    grid = GenerationGrid(folder, rows, config)
    resume = run and not mark.exists()
    grid.scan(resume=resume and not aux.exists())
    if resume and not aux.exists():
        import stage7_eval

        if len(grid.hashes) != len(grid):
            (folder / "batches").mkdir(exist_ok=True)
            stage7_eval.generate(name, folder, grid, 1)
            grid.finish_batch()
        stage7_eval.image_scores(grid.records(), aux)
    values = scores(aux, grid.records())
    done = dict(model=name, count=len(grid), settings_sha256=grid.config_sha, aux_sha256=digest(aux))
    if resume:
        write(mark, encode(done))
    elif load(mark) != done:
        raise ValueError(f"wrong completion receipt: {mark}")
    return values


def bootstrap(rows, inputs, draws=DRAWS):
    """Keep all ten models and both metrics paired in each stratified draw."""
    if not inputs:
        return {}
    values = np.stack(list(inputs.values()), axis=1)
    if values.shape != (len(rows), len(inputs), len(METRICS)) or not np.isfinite(values).all():
        raise ValueError("invalid score grid")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    # Row zero holds the observed means. Bound the temporary gather to 128 draws.
    result = np.empty((draws + 1, len(CATEGORIES), len(inputs), len(METRICS)))
    for j, category in enumerate(CATEGORIES):
        group = values[[r["category"] == category for r in rows]]
        result[0, j] = group.mean(axis=0)
        for start in range(1, draws + 1, 128):
            n = min(128, draws + 1 - start)
            idx = rng.integers(len(group), size=(n, len(group)))
            result[start:start+n, j] = group[idx].mean(axis=1)
    return {name: result[:, :, i] for i, name in enumerate(inputs)}


def estimate(values):
    if values is None:
        return None
    macro = values.mean(axis=1)
    return dict(macro=float(macro[0]), ci95=np.quantile(macro[1:], [.025, .975]).tolist(),
                categories=dict(zip(CATEGORIES, values[0].tolist(), strict=True)))


def summarize(vectors):
    """Subtract and average paired draws before taking confidence limits."""
    def trained(arm, reference=None):
        paired = {}
        for seed in SEEDS:
            left = vectors.get(f"{arm}_s{seed}_2400")
            if left is None:
                continue
            if reference:
                key = reference if reference in HISTORY else f"{reference}_s{seed}_2400"
                if key not in vectors:
                    continue
                left = left - vectors[key]
            paired[str(seed)] = left
        average = np.mean(list(paired.values()), axis=0) if len(paired) == len(SEEDS) else None
        return dict(by_seed={s: estimate(v) for s, v in paired.items()}, mean=estimate(average))

    comparisons = [PRIMARY, "n4_mix-rf_mix", "v4_mix-rf_mix"]
    comparisons.extend(f"{arm}-{ref}" for arm in ARMS for ref in HISTORY)
    historical = {}
    for left, right in (("full", "pruned"), ("full", "base"), ("pruned", "base"), ("cloud", "full")):
        pair = vectors[left] - vectors[right] if left in vectors and right in vectors else None
        historical[f"{left}-{right}"] = estimate(pair)
    return dict(arms={arm: trained(arm) for arm in ARMS},
                contrasts={pair: trained(*pair.split("-")) for pair in comparisons},
                historical={name: estimate(vectors.get(name)) for name in HISTORY},
                historical_contrasts=historical)


def build_report(rows, audit):
    inputs, runs = {}, {}
    for name, seed in MODELS.items():
        folder = FOLDER / name
        complete = (folder / "complete.json").is_file()
        if complete:
            inputs[name] = evaluation(name, rows, audit)
        runs[name] = dict(train_seed=seed, complete=complete,
                          batches=len(list((folder / "batches").glob("*.json"))))
    draws = bootstrap(rows, inputs)
    metrics = {key: summarize({name: data[:, :, i] for name, data in draws.items()})
               for i, key in enumerate(METRICS)}
    return dict(dataset=audit, runs=runs, missing=[name for name in MODELS if name not in inputs],
                seeds=list(SEEDS), steps=2400, generation_seed=42, batch=BATCH,
                expected_batches=math.ceil(len(rows) / BATCH), primary=PRIMARY, draws=DRAWS,
                bootstrap_seed=BOOTSTRAP_SEED, metrics=metrics)


def markdown(report):
    audit = report["dataset"]
    before, after = audit["original"], audit["filtered"]
    lines = [
        "# Stage 7 · 筛选后的 HPSv2 子集",
        "",
        f"原始 {before['count']} 条，筛后 {after['count']} 条。历史模型也在同一子集重测，"
        "不能与历史全量成绩混用。",
        "出图前忽略大小写，排除包含 " + "、".join(f"`{s}`" for s in audit["exclude_terms"]) + " 的描述。",
        "",
        "| 类别 | 原始 | 保留 | 排除的原文件行号（从 1 起） |",
        "|---|---:|---:|---|",
    ]
    for cat in CATEGORIES:
        excluded = ", ".join(map(str, audit["excluded_lines"][cat])) or "无"
        lines.append(f"| {cat} | {before['categories'][cat]} | {after['categories'][cat]} | {excluded} |")
    lines.extend([
        "",
        f"原始及筛后精确去重分别为 {before['exact_distinct']} 和 {after['exact_distinct']} 条。"
        f"忽略大小写和空白差异后分别为 {before['normalized_distinct']} 和 {after['normalized_distinct']} 条。"
        "重复文本保留原始行号。原始集与本轮训练文本的规范化交集为 "
        + "、".join(f"{key} {v['overlap']} 条" for key, v in audit["training"].items()) + "。",
        "",
        f"每条 1 张，512 px，20 步，CFG 4.0，批量 {BATCH}，生成种子 42。"
        f"长训 2,400 步，主对照 `{PRIMARY}`。差值为左减右，其余对照为探索性。",
        f"每类按原始提示词行配对重抽 {report['draws']:,} 次（随机种子 {report['bootstrap_seed']}），"
        "四类等权。所有模型共用抽样索引，双种子齐全才报均值。95% 百分位区间不推断训练方差。",
        "",
        f"已完成 {len(report['runs']) - len(report['missing'])} / {len(report['runs'])} 个模型。"
        "未完成的模型不参与统计。",
    ])
    for name in report["missing"]:
        lines.append(f"- `{name}` 已记录 {report['runs'][name]['batches']} / {report['expected_batches']} 批")

    def cell(result):
        if result is None:
            return "缺"
        lo, hi = result["ci95"]
        return f"{result['macro']:.5f} [{lo:.5f}, {hi:.5f}]"

    for key, label in METRICS.items():
        metric = report["metrics"][key]
        lines.extend(["", f"## {label} 宏平均与配对差值 [95% CI]", "",
                      "| 组或对照 | 683 | 684 | 双种子均值 |", "|---|---:|---:|---:|"])
        for name, row in {**metric["arms"], **metric["contrasts"]}.items():
            cells = [cell(row["by_seed"].get(str(seed))) for seed in SEEDS] + [cell(row["mean"])]
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
        lines.extend(["", f"### {label} 分类得分与历史模型对照（历史模型无训练种子）", "",
                      "| 模型或对照 | 宏平均 [95% CI] | " + " | ".join(CATEGORIES) + " |",
                      "|---|---:|---:|---:|---:|---:|"])
        averages = {f"{arm} 双种子均值": v["mean"] for arm, v in metric["arms"].items()}
        for name, row in {**averages, **metric["historical"], **metric["historical_contrasts"]}.items():
            cells = [f"{row['categories'][cat]:.5f}" if row else "缺" for cat in CATEGORIES]
            lines.append(f"| `{name}` | {cell(row)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="validate prompts and print the audit without writing files")
    run = commands.add_parser("run", help="resume one model under an external GPU lock")
    run.add_argument("model", choices=MODELS)
    commands.add_parser("summary", help="write CPU-only Markdown and JSON reports")
    args = parser.parse_args(argv)
    if args.command == "run" and not os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit():
        parser.error("run requires a single externally selected CUDA_VISIBLE_DEVICES index")
    try:
        rows, audit = prompts()
        if args.command == "check":
            print(json.dumps(audit, ensure_ascii=False, indent=2))
        elif args.command == "run":
            os.chdir(ROOT)
            os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                              HF_HOME=str(ROOT / "weights/hf_home"), TORCH_HOME=str(ROOT / "weights/torch_home"),
                              HPSV2_CHECKPOINT=str(ROOT / "weights" / HPS_WEIGHT))
            evaluation(args.model, rows, audit, run=True)
            print(f"verified {len(rows)} records for {args.model}")
        else:
            report = build_report(rows, audit)
            FOLDER.mkdir(parents=True, exist_ok=True)
            write(FOLDER / "summary.json", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
            write(FOLDER / "summary.md", markdown(report))
            print(f"{FOLDER}/summary.{{json,md}} ({len(report['missing'])} pending)")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
