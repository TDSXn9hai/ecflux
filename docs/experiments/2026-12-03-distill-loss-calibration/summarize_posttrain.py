"""Aggregate completed saved diagnostics; no training, inference or model loading."""
import json
from pathlib import Path
import statistics
import hashlib

ROOT = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/outputs/task1_20261204")
summary = {"note": "Six fixed samples per checkpoint; subset cosines are not full-model cosines.",
           "groups": {}, "input_identity_verified": True}
inputs = None
for cfg in ("V", "Legacy", "F"):
    for seed in (42, 43):
        for step in (200, 800):
            path = ROOT / f"posttrain_v2_{cfg}_{seed}_{step}"
            progress = json.loads((path / "progress.json").read_text())
            if progress != {"status": "completed", "count": 6, "expected": 6}:
                raise ValueError(f"incomplete {path}")
            manifest = json.loads((path / "manifest.json").read_text())
            records = [json.loads(line) for line in (path / "records.jsonl").open()]
            if [r["sample"] for r in records] != [0, 1, 16, 17, 32, 33]:
                raise ValueError("unexpected diagnostic sample IDs")
            identity = {k: v for k, v in manifest["sources"].items()
                        if "/prepared_verified/" in k or "/FLUX.2-klein-base-9B/transformer/" in k}
            if inputs is None:
                inputs = identity
            if inputs != identity:
                raise ValueError("paired diagnostic inputs/teacher differ")
            for r in records:
                if r["weights"] != manifest["weights"] or r["projector_source"]["mode"] != "checkpoint":
                    raise ValueError("weights or restored projectors differ")
                for term, norm in r["full_gradient_norm"].items():
                    actual = r["weighted_full_gradient_norm"][term]
                    if abs(actual - norm * manifest["weights"][term]) > 1e-12:
                        raise ValueError("weighted full norm mismatch")
            ratios = {}
            for term in ("hid", "attn"):
                values = [r["weighted_full_gradient_norm"][term] / r["weighted_full_gradient_norm"]["vel"] for r in records]
                ratios[term] = {"median": statistics.median(values), "min": min(values), "max": max(values)}
            summary["groups"][f"{cfg}/{seed}/{step}"] = {
                "ratio_to_vel": ratios,
                "raw_full_norm_median": {t: statistics.median(r["full_gradient_norm"][t] for r in records)
                                         for t in ("vel", "hid", "attn")},
                "subset_raw_cos_median": {t: statistics.median(r["subset_gradient"]["pairwise_cosine"][t] for r in records)
                                          for t in ("vel_hid", "vel_attn")},
                "projector_hid_raw_full_norm_median": statistics.median(r["full_projector_norm"]["hid"] for r in records),
                "source_records_sha256": hashlib.sha256((path / "records.jsonl").read_bytes()).hexdigest(),
                "source_manifest_sha256": hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()}
summary["shared_input_identity"] = inputs
out = ROOT / "posttrain_summary_v2.json"
with out.open("x") as stream:
    json.dump(summary, stream, indent=2, allow_nan=False)
for group, values in summary["groups"].items():
    print(group, json.dumps(values["ratio_to_vel"], sort_keys=True))
