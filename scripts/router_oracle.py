"""Post-hoc macro T2I bounds using test ground truth. Never use for tuning.

.venv/bin/python scripts/router_oracle.py --out outputs/router_20261225
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.replay_router import MODEL_FIELDS, PRIMARY, _jsonl, _number  # noqa: E402

STRATEGIES = ("direct", "cascade")
SEEDS_PER_PROMPT = 4
NOTICE = "上界使用测试真值，仅作事后诊断，禁止用于调参、选模或校准阈值。"


def _requests(path):
    requests = []
    categories = {}
    seeds = defaultdict(set)
    for loc, row in _jsonl(path):
        pid, category, seed = (row.get(key) for key in ("prompt_id", "category", "seed"))
        if (row.get("split") != "test" or row.get("status", "ok") != "ok"
                or row.get("failed") or row.get("error")):
            raise ValueError(f"{loc}: expected a successful test request")
        if (not all(isinstance(s, str) and s.strip() for s in (pid, category))
                or type(seed) is not int or seed < 0):
            raise ValueError(f"{loc}: invalid prompt_id, category or seed")
        if categories.setdefault(pid, category) != category:
            raise ValueError(f"{loc}: inconsistent category for {pid!r}")
        if seed in seeds[pid]:
            raise ValueError(f"{loc}: duplicate request {(pid, seed)!r}")
        seeds[pid].add(seed)
        edge = _number(row.get("score_edge"), f"{loc}: score_edge")
        cloud = _number(row.get("score_cloud"), f"{loc}: score_cloud")
        requests.append((pid, category, edge, cloud))

    if not requests:
        raise ValueError(f"{path}: no test requests")
    expected = next(iter(seeds.values()))
    for pid, actual in seeds.items():
        if len(actual) != SEEDS_PER_PROMPT or actual != expected:
            raise ValueError(f"{path}: expected the same four generation seeds for every prompt, got {pid!r} {actual}")
    return requests, sorted(expected)


def _policies(path, n):
    by_budget = defaultdict(dict)
    seen = set()
    for loc, row in _jsonl(path):
        strategy = row.get("strategy")
        if strategy not in STRATEGIES or tuple(row.get(key) for key in MODEL_FIELDS) != PRIMARY:
            continue
        name = row.get("policy_id")
        budget = _number(row.get("budget"), f"{loc}: budget")
        k = row.get("cloud_calls")
        if not isinstance(name, str) or not name.strip() or not 0 <= budget <= 1:
            raise ValueError(f"{loc}: invalid policy_id or budget")
        if name in seen or strategy in by_budget[budget]:
            raise ValueError(f"{loc}: duplicate primary policy for {strategy} at budget {budget}")
        seen.add(name)
        if type(row.get("n")) is not int or row["n"] != n:
            raise ValueError(f"{loc}: request count mismatch, expected n={n}")
        if type(k) is not int or not 0 <= k <= n:
            raise ValueError(f"{loc}: expected integer cloud_calls in [0, {n}]")
        if "cloud_rate" in row and row["cloud_rate"] != k / n:
            raise ValueError(f"{loc}: inconsistent cloud_rate")
        by_budget[budget][strategy] = row

    if not by_budget:
        raise ValueError(f"{path}: missing primary direct and cascade policies")
    for budget, policies in sorted(by_budget.items()):
        for strategy in STRATEGIES:
            if strategy not in policies:
                raise ValueError(f"{path}: missing primary {strategy} policy at budget {budget}")
            yield policies[strategy]


def compute(out):
    """Maximize the macro score at each observed global cloud count."""
    out = Path(out)
    requests, seeds = _requests(out / "test/labels/requests.jsonl")
    n = len(requests)
    counts = Counter(category for _, category, _, _ in requests)
    weights = {c: 1 / (len(counts) * size) for c, size in counts.items()}
    edge = math.fsum(weights[c] * e for _, c, e, _ in requests)
    cloud = math.fsum(weights[c] * v for _, c, _, v in requests)

    by_prompt = defaultdict(list)
    for pid, category, e, v in requests:
        by_prompt[pid].append(weights[category] * (v - e))
    # Summing four contributions equals the mean raw gain times the prompt's macro weight.
    prompt_gains = sorted((math.fsum(g) for g in by_prompt.values()), reverse=True)
    request_gains = sorted((x for g in by_prompt.values() for x in g), reverse=True)

    def bound(gains, count):
        if count == len(gains):
            return cloud
        return edge + math.fsum(gains[:count])

    methods = []
    for p in _policies(out / "replay/policies.jsonl", n):
        k = p["cloud_calls"]
        prompt_bound = None
        if p["strategy"] == "direct" and k % SEEDS_PER_PROMPT == 0:
            prompt_bound = bound(prompt_gains, k // SEEDS_PER_PROMPT)
        row = {field: p[field] for field in ("policy_id", "strategy", *MODEL_FIELDS, "budget")}
        row.update(n=n, matched_k=k, cloud_rate=k / n, edge_t2i=edge, cloud_t2i=cloud,
                   random_exact_t2i=(n - k) / n * edge + k / n * cloud,
                   request_oracle_t2i=bound(request_gains, k), prompt_oracle_t2i=prompt_bound,
                   notice=NOTICE)
        methods.append(row)
    metadata = dict(metric="macro_t2i", n=n, prompts=len(by_prompt), generation_seeds=seeds,
                    requests_by_category=dict(sorted(counts.items())), uses_test_ground_truth=True,
                    notice=NOTICE, weighted_gain="(score_cloud - score_edge) / (categories * requests_in_category)",
                    matched_k="observed test cloud_calls, including cascade cloud calls",
                    random="uniform global sample of exactly K requests without replacement",
                    request_oracle="all-edge plus the K largest weighted gains, including negatives",
                    prompt_oracle="direct only when K is divisible by 4, top K/4 sums of four weighted gains")
    return dict(metadata=metadata, methods=methods)


def _markdown(report):
    meta = report["metadata"]
    first = report["methods"][0]
    lines = [
        "# 路由回放的事后上界", "", f"**{NOTICE}**", "",
        f"主模型为 `{first['objective']}/{first['features']}`，训练种子 {first['train_seed']}。"
        f"测试集含 {len(meta['requests_by_category'])} 类、{meta['prompts']:,} 条提示词、"
        f"{meta['n']:,} 次请求。T2I-CompBench 先按类求均值，再对各类等权平均。", "",
        f"全端（K = 0）为 **{first['edge_t2i']:.6f}**，"
        f"全云（K = {meta['n']:,}）为 **{first['cloud_t2i']:.6f}**。", "",
        "| 策略 | 名义预算 | 实际 K | 实际云率 | 同 K 随机期望 | 请求上界 | 整提示词上界 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["methods"]:
        prompt = row["prompt_oracle_t2i"]
        value = "不适用" if prompt is None else f"{prompt:.6f}"
        lines.append(f"| {row['strategy']} | {row['budget']:.2%} | {row['matched_k']} | {row['cloud_rate']:.2%} | "
                     f"{row['random_exact_t2i']:.6f} | {row['request_oracle_t2i']:.6f} | {value} |")
    lines.extend([
        "",
        "K 取自测试回放的 `cloud_calls`，包含直接转云和级联转云。全局无放回均匀抽取 K 个请求时，"
        "精确期望为 `全端 + (K/N) × (全云 − 全端)`，N 为请求总数。", "",
        "每个请求对宏平均的增益为 `(云分 − 端分) / (类别数 × 该类请求数)`。"
        "请求上界在全端分数上加全局最大的 K 项增益，即使含负收益也取满 K 次。", "",
        "仅当 direct 的 K 能被 4 整除时，整提示词上界将每条提示词的四个种子一起分配。"
        "按四种子平均真实收益除以 `类别数 × 该类提示词数` 排序，取满前 K/4 条，累加到全端分数。", "",
    ])
    return "\n".join(lines)


def analyze(out):
    report = compute(out)
    dest = Path(out) / "results"
    dest.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        (root / "oracle.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                          encoding="utf-8")
        with (root / "oracle.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report["methods"][0]))
            writer.writeheader()
            writer.writerows(report["methods"])
        (root / "oracle.md").write_text(_markdown(report), encoding="utf-8")
        for file in root.iterdir():
            file.replace(dest / file.name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Experiment root containing test/ and replay/")
    args = parser.parse_args(argv)
    try:
        report = analyze(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Reported {len(report['methods'])} policies in {args.out / 'results/oracle.md'}. {NOTICE}")


if __name__ == "__main__":
    main()
