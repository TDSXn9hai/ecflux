"""Check live routing and write live_audit/{differences.json,latency.csv,latency.md}.

python scripts/audit_router_live.py --out outputs/router_20261225 [--partial]

Missing inputs or unfinished coverage are pending in partial mode. Observed
contradictions fail in either mode. No generation, CUDA or model loading.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.policies import decide, random_mask, resolve  # noqa: E402
from scripts.replay_router import MODEL_FIELDS, PRIMARY  # noqa: E402

MODEL = dict(zip(MODEL_FIELDS, PRIMARY))
SEEDS = [701, 702, 703, 704]
ROUTED = ("direct", "cascade")
STAGES = ("edge_encode_s", "router_s", "edge_generate_s", "hps_s", "cloud_generate_s", "cloud_gpu_s")
FLAGS = ("edge_called", "cloud_called", "hps_called")
PROMPTS = "data_v3/latency_prompts.jsonl"
PREDICTIONS = "models/predictions.jsonl"
LABELS = "test/labels/requests.jsonl"


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def parse_json(text):
    # Keep invalid numbers visible in the diff while emitting standards-compliant JSON.
    def number(raw):
        value = float(raw)
        return value if math.isfinite(value) else raw

    return json.loads(text, parse_constant=str, parse_float=number)


def stats(values):
    if not values:
        return dict(n=0, mean_s=None, p50_s=None, p95_s=None)
    p50, p95 = np.percentile(values, [50, 95])
    return dict(n=len(values), mean_s=sum(values) / len(values), p50_s=float(p50), p95_s=float(p95))


def summarize(rows):
    """Recompute the live summary from recorded attempts independently of the runner."""
    ok = [r for r in rows if r.get("status") == "ok"]
    routes = Counter(str(r.get("route")) for r in ok)
    calls = Counter(k for r in rows for k in FLAGS if r.get(k) is True)
    cloud = [r for r in rows if r.get("cloud_called") is True]
    gpu = [r.get("cloud_gpu_s") for r in cloud]
    latency = stats([r["latency_s"] for r in ok if finite(r.get("latency_s"))])
    return dict(
        n=len(rows), successes=len(ok), failures=len(rows) - len(ok), failure_rate=1 - len(ok) / len(rows),
        failed_stages=dict(Counter(str(r.get("failed_stage")) for r in rows if r.get("status") != "ok")),
        edge_calls=calls["edge_called"], cloud_calls=len(cloud), hps_calls=calls["hps_called"],
        direct_cloud_calls=sum(r.get("decision") == "cloud" for r in cloud),
        cascade_cloud_calls=sum(r.get("decision") == "cascade" for r in cloud),
        cloud_call_rate=len(cloud) / len(rows), cloud_gpu_s=sum(gpu) if all(map(finite, gpu)) else None,
        avg_latency_s=latency["mean_s"], p50_latency_s=latency["p50_s"], p95_latency_s=latency["p95_s"],
        routes=dict(routes),
        by_route={k: stats([r["latency_s"] for r in ok if r.get("route") == k and finite(r.get("latency_s"))])
                  for k in routes},
        by_stage={k: stats([r[k] for r in ok if finite(r.get(k))]) for k in STAGES},
    )


class Audit:
    def __init__(self, root, partial):
        self.root, self.partial = Path(root), partial
        self.differences, self.pending = [], []
        self.prompts, self.scores, self.hps, self.params = {}, {}, {}, {}
        self.rows = defaultdict(list)
        self.unique = defaultdict(set)
        self.compared = Counter()

    def missing(self, field, **info):
        (self.pending if self.partial else self.differences).append(dict(field=field, **info))

    def check(self, field, expected, actual, where, tol=0):
        if finite(expected) and finite(actual):
            if abs(expected - actual) <= tol:
                return
        elif type(expected) is type(actual) and expected == actual:
            return
        self.differences.append(dict(where, field=field, expected=expected, actual=actual))

    def read(self, name):
        path = self.root / name
        if not path.is_file():
            self.missing("missing_file", file=name)
            return {}
        try:
            data = parse_json(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
            raise ValueError("expected object")
        except ValueError as exc:
            self.differences.append(dict(file=name, field="invalid_json", actual=str(exc)))
            return {}

    def records(self, name):
        path = self.root / name
        if not path.is_file():
            self.missing("missing_file", file=name)
            return
        with path.open("rb") as stream:
            for i, line in enumerate(stream, 1):
                where = dict(file=name, line=i)
                try:
                    row = parse_json(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected object")
                except ValueError as exc:
                    if self.partial and not line.endswith(b"\n"):
                        self.missing("unfinished_line", **where)
                    else:
                        self.differences.append(dict(where, field="invalid_json", actual=str(exc)))
                    continue
                yield row, where

    def references(self):
        self.manifest = self.read("live/manifest.json")
        frozen = self.read("replay/thresholds.json")
        if frozen:
            self.check("split", "calib", frozen.get("split"), {"file": "replay/thresholds.json"})
        for policy in self.policy_list(frozen, "replay/thresholds.json"):
            name = policy.get("strategy")
            if name not in ROUTED or any(policy.get(k) != v for k, v in dict(MODEL, budget=0.3).items()):
                continue
            if name in self.params:
                self.differences.append(dict(field="duplicate_threshold", policy_id=name))
            if not valid_params(policy):
                self.differences.append(dict(field="invalid_threshold", policy_id=name))
                continue
            self.params[name] = policy
        for name in ROUTED:
            if name not in self.params:
                self.missing("missing_threshold", policy_id=name)
        for row, where in self.records(PROMPTS):
            pid = row.get("prompt_id")
            if not isinstance(pid, str) or not pid or pid in self.prompts or row.get("split") != "test":
                self.differences.append(dict(where, field="invalid_or_duplicate_prompt", actual=pid))
                continue
            self.prompts[pid] = row
        if not self.prompts:
            self.missing("no_prompts")
        self.keys = [(pid, seed) for pid in sorted(self.prompts) for seed in SEEDS]
        if self.manifest:
            expected = dict(generation_seeds=SEEDS, objective="bce", hps_version="v2.1")
            if self.prompts:
                expected["prompts_sha256"] = hashlib.sha256((self.root / PROMPTS).read_bytes()).hexdigest()
            if "direct" in self.params:
                expected["tau"] = self.params["direct"]["tau"]
            if "cascade" in self.params:
                p = self.params["cascade"]
                expected.update(cascade_tau=p["tau"], band=p["band"], hps_gate=p["hps_gate"])
            for k, value in expected.items():
                if k not in self.manifest:
                    self.missing("missing_manifest_field", key=k)
                else:
                    self.check(k, value, self.manifest[k], {"file": "live/manifest.json"})
        for name, dest, metric in ((PREDICTIONS, self.scores, "score"), (LABELS, self.hps, "hps_edge")):
            for row, where in self.records(name):
                pid = row.get("prompt_id")
                if not isinstance(pid, str) or (self.prompts and pid not in self.prompts):
                    continue
                if not self.prompts and row.get("split") != "test":
                    continue
                if name == PREDICTIONS and any(row.get(k) != v for k, v in MODEL.items()):
                    continue
                key = pid if name == PREDICTIONS else (pid, row.get("seed"))
                if name == LABELS and (type(key[1]) is not int or key[1] not in SEEDS):
                    self.differences.append(dict(where, field="label_seed", actual=row.get("seed")))
                    continue
                self.check("split", "test", row.get("split"), where)
                if name == LABELS:
                    self.identity(row, where)
                if key in dest:
                    self.differences.append(dict(where, field="duplicate_reference", actual=key))
                value = row.get(metric)
                if not finite(value) or (metric == "score" and not 0 <= value <= 1):
                    self.differences.append(dict(where, field=metric, actual=value))
                else:
                    dest[key] = value
            required = self.prompts if name == PREDICTIONS else self.keys
            if (self.root / name).is_file() and (missing := sorted(set(required) - dest.keys())):
                self.missing("missing_reference", file=name, keys=missing)

    def policy_list(self, data, name):
        policies = data.get("policies", [])
        if not isinstance(policies, list) or not all(isinstance(p, dict) for p in policies):
            self.differences.append(dict(file=name, field="invalid_policies"))
            return []
        return policies

    def identity(self, row, where):
        prompt = self.prompts.get(row["prompt_id"])
        if prompt:
            for k in ("category", "prompt", "group_id", "split", "official_idx"):
                if k in prompt and (k != "official_idx" or where["file"] != LABELS):
                    self.check(k, prompt[k], row.get(k), where)

    def request(self, row, where, strategy, key):
        """Check physical execution against the recorded route and the frozen replay separately."""
        ok = row.get("status") == "ok"
        if not ok or row.get("error") or row.get("failed_stage"):
            self.differences.append(dict(where, field="failed_request", stage=row.get("failed_stage"),
                                         error=row.get("error"), actual=row.get("status")))
        for field in FLAGS:
            if type(row.get(field)) is not bool:
                self.differences.append(dict(where, field=field, expected="bool", actual=row.get(field)))
        times = dict(edge_generate_s=row.get("edge_called"), cloud_generate_s=row.get("cloud_called"),
                     hps_s=row.get("hps_called"), edge_encode_s=strategy in ROUTED or row.get("edge_called"),
                     router_s=strategy in ROUTED)
        for k in ("latency_s", *STAGES):
            value = row.get(k)
            if value is not None and (not finite(value) or value < 0):
                self.differences.append(dict(where, field=k, expected="finite nonnegative seconds", actual=value))
            if k in times and ok:
                self.check(k + ".present", bool(times[k]), value is not None, where)
        if row.get("latency_s") is None:
            self.check("latency_s.present", True, False, where)
        elif finite(row["latency_s"]) and all(row.get(k) is None or finite(row[k]) for k in times):
            elapsed = sum(row.get(k) or 0 for k in times)
            if elapsed > row["latency_s"] + 1e-6:
                self.differences.append(dict(where, field="stage_sum_s", expected=row["latency_s"], actual=elapsed))
        if not row.get("cloud_called"):
            self.check("cloud_gpu_s", None, row.get("cloud_gpu_s"), where)
        elif ok and str(self.manifest.get("models", {}).get("cloud", {}).get("device")).startswith("cuda"):
            self.check("cloud_gpu_s.present", True, finite(row.get("cloud_gpu_s")), where)
        if not ok:
            return

        route = row.get("route")
        for k, value in zip(FLAGS, physical(route)):
            self.check(k, value, row.get(k), where)
        hps = row.get("hps_edge")
        if row.get("decision") == "cascade":
            self.check("hps_edge.present", True, finite(hps), where)
            if key in self.hps and finite(hps):
                self.compared["hps_edge"] += 1
                self.check("hps_edge", self.hps[key], hps, where, 1e-6)
        else:
            self.check("hps_edge", None, hps, where)
        if strategy not in ROUTED:
            action = row.get("decision") if strategy == "random" else strategy
            if action not in ("edge", "cloud"):
                self.differences.append(dict(where, field="invalid_baseline_decision", actual=action))
            self.check("decision", action, row.get("decision"), where)
            self.check("route", action, route, where)
            return

        for k, value in MODEL.items():
            self.check(k, value, row.get(k), where)
        params = self.params.get(strategy)
        if params:
            for k in ("tau", "band", "hps_gate"):
                self.check(k, params[k], row.get(k), where)
        elif valid_params(row):
            params = row
        else:
            self.missing("no_usable_threshold", **where)
            return
        score = row.get("router_score")
        if not finite(score) or not 0 <= score <= 1:
            self.differences.append(dict(where, field="router_score", expected="BCE probability", actual=score))
        else:
            if "prob" in row:
                self.check("prob", score, row["prob"], where, 1e-6)
            action = decide(score, params["tau"], params["band"])
            self.check("decision", action, row.get("decision"), where)
            if action != "cascade" or finite(hps):
                self.check("route", resolve(action, hps, params["hps_gate"]), route, where)
        if key[0] in self.scores:
            self.compared[strategy] += 1
            predicted = self.scores[key[0]]
            self.check("router_score", predicted, score, where, 1e-6)
            action = decide(predicted, params["tau"], params["band"])
            self.check("replay.decision", action, row.get("decision"), where)
            if action != "cascade" or key in self.hps:
                expected = resolve(action, self.hps.get(key), params["hps_gate"])
                self.check("replay.route", expected, route, where)
                for k, value in zip(FLAGS, physical(expected)):
                    self.check("replay." + k, value, row.get(k), where)

    def routes(self):
        for row, where in self.records("live/routes.jsonl"):
            name = row.get("policy_id")
            pid, seed = row.get("prompt_id"), row.get("seed")
            where.update(policy_id=name, prompt_id=pid, seed=seed)
            if not isinstance(name, str) or not isinstance(pid, str) or type(seed) is not int:
                self.differences.append(dict(where, field="invalid_key"))
                continue
            strategy = "random" if re.fullmatch(r"random-\d+--?\d+", name) else name
            if strategy not in ("edge", "cloud", "random", *ROUTED) or name == "random":
                self.differences.append(dict(where, field="unknown_policy"))
                continue
            self.check("strategy", strategy, row.get("strategy"), where)
            key = pid, seed
            if seed not in SEEDS or (self.prompts and pid not in self.prompts):
                self.differences.append(dict(where, field="unexpected_request"))
            if key in self.unique[name]:
                self.differences.append(dict(where, field="duplicate_request"))
            self.unique[name].add(key)
            self.rows[name].append(row)
            self.identity(row, where)
            self.request(row, where, strategy, key)
        if not self.rows:
            self.missing("no_live_requests")
        self.summaries = {name: summarize(rows) for name, rows in self.rows.items()}
        for name in sorted(set(self.rows) | {"edge", "cloud", *ROUTED}):
            if name not in self.rows:
                self.missing("missing_policy", policy_id=name)
            elif missing := sorted(set(self.keys) - self.unique[name]):
                self.missing("missing_requests", policy_id=name, keys=missing)

    def random(self):
        targets = defaultdict(list)
        for name in ROUTED:
            if self.keys and self.unique[name] == set(self.keys):
                targets[self.summaries[name]["cloud_calls"]].append(name)
        seeds = self.manifest.get("random_seeds")
        if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
            self.missing("random_seeds")
            seeds = []
        elif len(set(seeds)) != len(seeds):
            self.differences.append(dict(field="duplicate_random_seeds", actual=seeds))
        for k in targets:
            for seed in seeds:
                if f"random-{k}-{seed}" not in self.rows:
                    self.missing("missing_random", policy_id=f"random-{k}-{seed}")
        complete = sum(map(len, targets.values())) == len(ROUTED)
        for name, rows in self.rows.items():
            match = re.fullmatch(r"random-(\d+)-(-?\d+)", name)
            if not match:
                continue
            k, seed = map(int, match.groups())
            where = dict(policy_id=name)
            if seeds and seed not in seeds:
                self.differences.append(dict(where, field="unexpected_random_seed", actual=seed))
            if complete and k not in targets:
                self.differences.append(dict(where, field="random_target", expected=sorted(targets), actual=k))
            mask = {}
            if self.keys:
                if k > len(self.keys):
                    self.differences.append(dict(where, field="invalid_quota", actual=k))
                    continue
                mask = dict(zip(self.keys, random_mask(len(self.keys), k, seed)))
            actual = self.summaries[name]["cloud_calls"]
            if actual > k or (self.keys and self.unique[name] == set(self.keys)):
                self.check("random_quota", k, actual, where)
            for row in rows:
                key = row["prompt_id"], row["seed"]
                loc = dict(where, prompt_id=key[0], seed=key[1])
                self.check("random_seed", seed, row.get("random_seed"), loc)
                if complete:
                    self.check("matched_to", targets.get(k), row.get("matched_to"), loc)
                if key in mask:
                    self.check("random_mask", mask[key], row.get("cloud_called"), loc)

    def compare_summary(self):
        data = self.read("live/summary.json")
        if not data:
            if (self.root / "live/summary.json").is_file():
                self.missing("empty_summary")
            return
        if self.keys:
            self.check("n_requests_per_policy", len(self.keys), data.get("n_requests_per_policy"),
                       {"file": "live/summary.json"})
        seen = set()
        for policy in self.policy_list(data, "live/summary.json"):
            name = policy.get("policy_id")
            if not isinstance(name, str) or name in seen or name not in self.summaries:
                self.differences.append(dict(field="duplicate_or_extra_summary", policy_id=name))
                continue
            seen.add(name)
            self.compare_fields(self.summaries[name], policy, name, "summary")
        for name in sorted(self.summaries.keys() - seen):
            self.missing("missing_summary", policy_id=name)

    def compare_fields(self, expected, actual, name, prefix):
        for k, v in expected.items():
            field = f"{prefix}.{k}"
            if k not in actual:
                self.differences.append(dict(policy_id=name, field=field, expected=v, actual="missing"))
            elif isinstance(v, dict) and isinstance(actual[k], dict):
                self.compare_fields(v, actual[k], name, field)
                for extra in actual[k].keys() - v.keys():
                    self.differences.append(dict(policy_id=name, field=f"{field}.{extra}", actual="unexpected"))
            else:
                self.check(field, v, actual[k], {"policy_id": name}, 1e-9)


def valid_params(row):
    band = row.get("band")
    if not finite(row.get("tau")) or not finite(band) or band < 0 or "hps_gate" not in row:
        return False
    if row.get("strategy") == "direct":
        return band == 0 and row["hps_gate"] is None
    return finite(row["hps_gate"])


def physical(route):
    return (route in ("edge", "cascade_edge", "cascade_cloud"), route in ("cloud", "cascade_cloud"),
            route in ("cascade_edge", "cascade_cloud"))


def write_tables(directory, report):
    costs = ("n", "successes", "failures", "failure_rate", "edge_calls", "hps_calls", "direct_cloud_calls",
             "cascade_cloud_calls", "cloud_calls", "cloud_call_rate", "cloud_gpu_s")
    columns = ("policy_id", *costs, "avg_latency_s", "p50_latency_s", "p95_latency_s")
    detail = ("policy_id", "condition", "n", "mean_s", "p50_s", "p95_s")
    overall, conditional = [], []
    for policy_id, summary in report["policies"].items():
        overall.append(dict(policy_id=policy_id, **{k: summary[k] for k in columns[1:]}))
        for group in ("by_stage", "by_route"):
            for name, values in summary[group].items():
                conditional.append(dict(policy_id=policy_id, condition=name, **values))
    with (directory / "latency.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=(*columns, "condition", "mean_s", "p50_s", "p95_s"))
        writer.writeheader()
        writer.writerows(overall)
        writer.writerows(conditional)
    with (directory / "latency.md").open("w", encoding="utf-8") as f:
        f.write(f"# Live latency ({report['status']})\n\n")
        f.write("Calls include failed attempts. Latency uses successful requests only, in seconds. "
                "Stage and route statistics include only requests using that stage or route. "
                "CUDA event time overlaps cloud generation.\n")
        for heading, keys, rows in (("Policies", columns, overall), ("Conditional latency", detail, conditional)):
            f.write(f"\n## {heading}\n\n| " + " | ".join(keys) + " |\n|" + " --- |" * len(keys) + "\n")
            for row in rows:
                values = ["-" if v is None else f"{v:.6f}" if isinstance(v, float) else str(v)
                          for v in (row[k] for k in keys)]
                f.write("| " + " | ".join(values) + " |\n")


def audit(root, partial=False):
    check = Audit(root, partial)
    check.references()
    check.routes()
    check.random()
    check.compare_summary()
    report = dict(status="failed" if check.differences else "partial" if check.pending else "ok",
                  partial=partial, primary=dict(MODEL, budget=0.3), requests_per_policy=len(check.keys) or None,
                  compared=dict(check.compared), policies=check.summaries,
                  differences=check.differences, pending=check.pending)
    out = check.root / "live_audit"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        directory = Path(tmp)
        write_tables(directory, report)
        (directory / "differences.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                               allow_nan=False) + "\n", encoding="utf-8")
        for path in directory.iterdir():
            path.replace(out / path.name)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Experiment root")
    parser.add_argument("--partial", action="store_true", help="Allow missing inputs and unfinished coverage")
    args = parser.parse_args(argv)
    result = audit(args.out, args.partial)
    print(f"{result['status']}  differences={len(result['differences'])}  pending={len(result['pending'])}  "
          f"{args.out / 'live_audit'}")
    return int(bool(result["differences"]))


if __name__ == "__main__":
    sys.exit(main())
