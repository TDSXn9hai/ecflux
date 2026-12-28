"""4.4.1 构造复杂度标签：端侧学生与云端教师在同一批 prompt 上的质量差距。

python scripts/build_router_labels.py --edge outputs/eval/edge/per_prompt.jsonl \
    --cloud outputs/eval/cloud/per_prompt.jsonl --config configs/router.yaml --out data/router
也可用 --t2icompbench_edge / --t2icompbench_cloud 接入 score_router_pairs.py attach 的输出。
可选 --geneval_edge / --geneval_cloud：GenEval 官方 results.jsonl（含 correct 字段），按 prompt 取平均正确率。

严格配对模式（测试集单独用 --splits test）：
python scripts/build_router_labels.py --prompts prompts.jsonl --pairs pairs --bench bench --aux aux \
    --seeds 701 702 703 704 --splits train dev calib --out labels
按清单和种子顺序输出 labels.jsonl、requests.jsonl。仅用 T2I-CompBench 原始分差，忽略旧版标签配置。
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.labels import (  # noqa: E402
    DEFAULT_WEIGHTS, METRICS, finite_score, image_key, make_labels, make_paired_labels,
)
from scripts.score_router_pairs import (  # noqa: E402
    MODELS, SPLITS, _atomic_write, _jsonl, _protect_inputs, _read_jsonl,
)

IDENTITY_FIELDS = ("prompt", "prompt_id", "category", "split")
SCORE_INPUTS = ("edge", "cloud", "t2icompbench_edge", "t2icompbench_cloud")


def merge_config(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_config(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path, overrides=()):
    # 标签构造只需要 YAML 继承和覆盖，无需模型运行时或随机种子。
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("_base_", None)
    if parent:
        cfg = merge_config(load_config(path.parent / parent), cfg)
    for override in overrides:
        key, sep, value = override.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {override!r}")
        *parents, field = key.strip().split(".")
        section = cfg
        for part in parents:
            section = section.setdefault(part, {})
        section[field] = yaml.safe_load(value)
    return cfg


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_scores(path, t2icompbench=False):
    records = {}
    for row in read_jsonl(path):
        identity = {field: row[field] for field in IDENTITY_FIELDS if field in row}
        key = ("prompt_id", row["prompt_id"]) if row.get("prompt_id") is not None else ("prompt", row["prompt"])
        if key in records:
            raise ValueError(f"{path}: duplicate key {key!r}")
        if t2icompbench:
            field = "score" if "score" in row else "t2icompbench"
            if field not in row:
                raise ValueError(f"{path}: missing T2I-CompBench score for {key!r}")
            scores = {"t2icompbench": finite_score(row[field], f"{path}: {key!r} {field}")}
        else:
            scores = {m: finite_score(row[m], f"{path}: {key!r} {m}") for m in ("clip", "hps") if m in row}
        records[key] = (identity, scores)
    return records


def merge_identity(left, right, key):
    for field in IDENTITY_FIELDS:
        if field in left and field in right and left[field] != right[field]:
            raise ValueError(f"identity mismatch for {key!r}: {field} {left[field]!r} != {right[field]!r}")
    return {**left, **right}


def merge_scores(target, source):
    for key, (identity, scores) in source.items():
        if key in target:
            other_identity, other_scores = target[key]
            identity = merge_identity(other_identity, identity, key)
            scores = {**other_scores, **scores}
        target[key] = (identity, scores)


def geneval_by_prompt(path):
    rows = read_jsonl(path)
    acc = defaultdict(list)
    for row in rows:
        value = finite_score(float(row["correct"]), f"{path}: {row['prompt']!r} correct")
        acc[row["prompt"]].append(value)
    return {key: sum(values) / len(values) for key, values in acc.items()}, len(rows)


def selected_images(paths, source, model_id, prompts, splits, expected):
    """Join by the frozen manifest. Other known splits may share these directories."""
    seen = set()
    for path in paths:
        for location, row in _read_jsonl(path):
            key = image_key(row, model_id, location)
            prompt = prompts.get(key[0])
            if prompt is None:
                raise ValueError(f"{location}: unknown prompt_id {key[0]!r}")
            if prompt["split"] not in splits:
                continue
            if key not in expected:
                raise ValueError(f"{location}: unexpected seed for {key!r}")
            if key in seen:
                raise ValueError(f"{location}: duplicate {source} key {key!r}")
            seen.add(key)
            for field in ("prompt", "category", "split", "group_id"):
                required = source == "pairs" and field != "group_id"
                if (required or field in row) and row.get(field) != prompt[field]:
                    raise ValueError(f"{location}: {field} mismatch for {key!r}")
            if source == "bench":
                if path.parent.name != prompt["category"]:
                    raise ValueError(f"{location}: category directory mismatch for {key!r}")
                if row.get("metric", "t2icompbench") != "t2icompbench":
                    raise ValueError(f"{location}: expected t2icompbench metric for {key!r}")
            yield key, row, location
    missing = expected - seen
    if missing:
        raise ValueError(f"missing {len(missing)} {source} rows, including {min(missing)!r}")


def build_paired(args):
    from ecflux.router.pairs import read_prompt_jsonl, sha256_file

    if len(set(args.splits)) != len(args.splits):
        raise ValueError("duplicate splits")
    if "test" in args.splits and len(args.splits) != 1:
        raise ValueError("test must be processed separately from development splits")
    prompts = {row["prompt_id"]: row for row in read_prompt_jsonl(args.prompts)}
    selected = [row for row in prompts.values() if row["split"] in args.splits]
    missing = set(args.splits) - {row["split"] for row in selected}
    if missing:
        raise ValueError(f"missing prompts for splits {sorted(missing)}")
    for prompt in selected:
        group = prompt.get("group_id")
        if type(group) is not int and (not isinstance(group, str) or not group.strip()):
            raise ValueError(f"invalid group_id for {prompt['prompt_id']!r}")

    scores = {}
    fingerprints = {}
    inputs = [args.prompts]
    for side in MODELS:
        expected = {(p["prompt_id"], seed, side) for p in selected for seed in args.seeds}
        for source, pattern, fields in (("pairs", "shard-*/index.jsonl", ()),
                                        ("bench", "*/per_image.jsonl", ("score",)),
                                        ("aux", "per_image.jsonl", ("hps", "clip"))):
            paths = sorted((getattr(args, source) / side).glob(pattern))
            inputs.extend(paths)
            for key, row, location in selected_images(paths, source, side, prompts, args.splits, expected):
                digest = row.get("image_sha256")
                if source == "pairs":
                    if not isinstance(digest, str) or not digest.strip():
                        raise ValueError(f"{location}: missing image_sha256 for {key!r}")
                    fingerprint = row.get("model_fingerprint")
                    if fingerprints.setdefault(side, fingerprint) != fingerprint:
                        raise ValueError(f"{location}: model_fingerprint mismatch for {key!r}")
                    scores[key] = {"image_sha256": digest}
                elif digest != scores[key]["image_sha256"]:
                    raise ValueError(f"{location}: image_sha256 mismatch for {key!r}")
                for field in fields:
                    scores[key][field] = row.get(field)

    labels, requests = make_paired_labels(selected, args.seeds, scores)
    manifest = {"mode": "paired", "prompts_sha256": sha256_file(args.prompts),
                "inputs": {name: str(getattr(args, name)) for name in ("prompts", "pairs", "bench", "aux")},
                "model_fingerprints": fingerprints, "splits": args.splits, "seeds": args.seeds,
                "output_rows": len(labels), "request_rows": len(requests),
                "labels": {"metric": "t2icompbench", "gap": "mean(score_cloud - score_edge)",
                           "norm": "none", "threshold": 0.0, "rule": "gap > 0"}}
    out = Path(args.out)
    outputs = {out / "labels.jsonl": _jsonl(labels), out / "requests.jsonl": _jsonl(requests),
               out / "manifest.json": json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"}
    _protect_inputs(outputs, inputs)
    out.mkdir(parents=True, exist_ok=True)
    for path, text in outputs.items():
        _atomic_write(path, text)
    print(f"{len(labels)} prompts, {len(requests)} paired requests -> {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/router.yaml", help="YAML 配置文件")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="覆盖配置，如 labels.norm=none")
    p.add_argument("--out", help="输出目录")
    for name in (*SCORE_INPUTS, "geneval_edge", "geneval_cloud"):
        p.add_argument(f"--{name}")
    paired = p.add_argument_group("严格逐图配对")
    for name in ("prompts", "pairs", "bench", "aux"):
        paired.add_argument(f"--{name}", type=Path)
    paired.add_argument("--seeds", type=int, nargs="+")
    paired.add_argument("--splits", choices=SPLITS, nargs="+")
    args = p.parse_args(argv)
    required = ("prompts", "pairs", "bench", "aux", "seeds", "splits")
    if any(getattr(args, name) is not None for name in required):
        missing = [f"--{name}" for name in (*required, "out") if not getattr(args, name)]
        if missing:
            p.error(f"paired mode requires {', '.join(missing)}")
        if any(getattr(args, name) for name in (*SCORE_INPUTS, "geneval_edge", "geneval_cloud")):
            p.error("cannot mix paired and per-prompt inputs")
        return build_paired(args)
    cfg = load_config(args.config, args.set)
    sides = {"edge": {}, "cloud": {}}
    inputs = {}
    for name in SCORE_INPUTS:
        path = getattr(args, name)
        if path:
            rows = read_scores(path, t2icompbench=name.startswith("t2icompbench_"))
            inputs[name] = {"path": path, "rows": len(rows)}
            merge_scores(sides[name.rsplit("_", 1)[-1]], rows)

    geneval = {"edge": {}, "cloud": {}}
    for side in geneval:
        name = f"geneval_{side}"
        path = getattr(args, name)
        if path:
            geneval[side], count = geneval_by_prompt(path)
            inputs[name] = {"path": path, "rows": count}

    edge, cloud = sides["edge"], sides["cloud"]
    skipped_edge_only = len(edge.keys() - cloud.keys())
    skipped_cloud_only = len(cloud.keys() - edge.keys())
    recs, paired_metrics = [], set()
    for key, (edge_identity, edge_scores) in edge.items():
        if key not in cloud:
            continue
        cloud_identity, cloud_scores = cloud[key]
        record = merge_identity(edge_identity, cloud_identity, key)
        prompt = record["prompt"]
        for metric in METRICS:
            if metric == "geneval":
                left, right, metric_key = geneval["edge"], geneval["cloud"], prompt
            else:
                left, right, metric_key = edge_scores, cloud_scores, metric
            if metric_key in left and metric_key in right:
                record[f"{metric}_edge"] = left[metric_key]
                record[f"{metric}_cloud"] = right[metric_key]
                paired_metrics.add(metric)
        recs.append(record)
    summary = f"{len(recs)} prompts, skipped_edge_only={skipped_edge_only}, skipped_cloud_only={skipped_cloud_only}"
    if not recs:
        raise ValueError(f"no common records: {summary}")
    if not paired_metrics:
        raise ValueError(f"no paired quality metrics: {summary}")

    lc = cfg["labels"]
    settings = {"weights": lc.get("weights") or DEFAULT_WEIGHTS, "norm": lc.get("norm", "zscore"),
                "threshold": lc.get("threshold", 0.0), "threshold_mode": lc.get("threshold_mode", "value")}
    y, gap = make_labels(recs, **settings, allow_partial=True)
    if not np.isfinite(gap).all():
        raise ValueError("non-finite quality gap")

    out = Path(args.out or "data/router")
    out.mkdir(parents=True, exist_ok=True)
    output = out / "labels.jsonl"
    with output.open("w", encoding="utf-8") as f:
        for r, yi, gi in zip(recs, y, gap):
            f.write(json.dumps({**r, "gap": float(gi), "label": int(yi)}, ensure_ascii=False) + "\n")
    manifest = {"config": args.config, "inputs": inputs, "output_rows": len(recs),
                "metrics": [m for m in METRICS if m in paired_metrics], "labels": settings,
                "skipped_edge_only": skipped_edge_only, "skipped_cloud_only": skipped_cloud_only}
    with (out / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    if args.out:
        with (out / "run_config.json").open("w", encoding="utf-8") as f:
            json.dump({"config": cfg, "argv": sys.argv if argv is None else [sys.argv[0], *argv]},
                      f, ensure_ascii=False, indent=2)
    print(f"{summary}, complex ratio={np.mean(y):.3f} -> {output}")


if __name__ == "__main__":
    main()
