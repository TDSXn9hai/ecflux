"""Summarize persisted complete diagnostic records; never claim partial is final."""
import json
from pathlib import Path
import statistics

root = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/outputs/task1_20261204/real_diagnostics")
progress = json.loads((root / "progress.json").read_text())
lines = (root / "records.jsonl").read_text().splitlines()
rows = []
for i, line in enumerate(lines):
    try:
        rows.append(json.loads(line))
    except json.JSONDecodeError:
        if i != len(lines) - 1:
            raise

def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None

summary = {"status": progress["status"], "persisted_records": len(rows), "expected": progress["expected"]}
summary["raw_loss_median"] = {key: median([r["raw"][key] for r in rows]) for key in ("vel", "hid", "attn")}
summary["weighted_loss_median"] = {key: median([r["weighted"][key] for r in rows]) for key in ("vel", "hid", "attn")}
summary["subset_weighted_gradient_median"] = {
    key: median([r["subset_gradient"]["items"][key]["weighted_norm"] for r in rows])
    for key in ("vel", "hid", "attn")}
summary["subset_cosine_median"] = {
    key: median([r["subset_gradient"]["pairwise_cosine"][key] for r in rows])
    for key in ("vel_hid", "vel_attn", "hid_attn")}
summary["padding_error_fraction_median"] = {
    layer: median([r["padding"][layer]["padding_error_fraction"] for r in rows]) for layer in ("0", "1")}
summary["full_norm_examples"] = [
    {"sample": r["sample"], "stratum": r["stratum"], "norms": r["full_gradient_norm"]}
    for r in rows if "full_gradient_norm" in r]
summary["notes"] = ["No DiT updates; fresh initial projectors.", "Subset medians are not full-model norms.",
                    "Weight choice still requires training-time and independent quality checks."]
path = root / "partial_summary.json"
temporary = path.with_suffix(".tmp")
temporary.write_text(json.dumps(summary, indent=2))
temporary.replace(path)
print(json.dumps(summary, indent=2))
