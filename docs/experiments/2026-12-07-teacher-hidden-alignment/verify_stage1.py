"""Read-only audit of stage-1 budgets, original calibration provenance and evaluation."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0, "/root/paddlejob/workspace/env_run/ecflux/ecflux_distill_worktree")
from scripts.prepare_teacher_alignment import sha
from scripts.calibrate_teacher_alignment import choose_hidden_weight
root = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/outputs/teacher_align_20261207")
code = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_distill_worktree/scripts/calibrate_teacher_alignment.py")
historical = code.read_text().replace('if value <= 1e-8:', 'if value <= 0:').replace('has near-zero {name}', 'has zero {name}')
historical_sha = hashlib.sha256(historical.encode()).hexdigest()
calibrations = {}
for size in (4, 9):
    path = root / f"calibration_{size}"
    manifest = json.loads((path / "manifest.json").read_text())
    expected = manifest["identity"]["sources"][str(code)]
    assert expected == historical_sha, "historical calibration code cannot be reconstructed from only near-zero guard change"
    records = [json.loads(line) for line in (path / "records.jsonl").open()]
    summary = json.loads((path / "summary.json").read_text())
    assert choose_hidden_weight(records)["weight"] == summary["lambda_hid"]
    calibrations[str(size)] = {"historical_code_sha": expected, "guarded_current_code_sha": sha(code),
                              "all_prior_records_pass_near_zero_guard": True}
selection = [json.loads(line) for line in (root / "data/selection.jsonl").open()]
expected_hps = {"pexels-" + r["image_sha256"]: r["caption"] for r in selection}
comp_rows = [json.loads(line) for line in (root / "data/composition_selection.jsonl").open()]
expected_comp = {r["id"]: r for r in comp_rows}
all_results = {}
for seed in (173, 174):
    plans = []
    for group in ("V4", "V4H4", "V9", "V9H9"):
        base = root / f"stage1/{group}/seed_{seed}"
        qdir = base / "evaluation/seed_2001"
        q, hps, comp, manifest = [json.loads((qdir / name).read_text())
                                 for name in ("quality.json", "hps.json", "composition.json", "quality_manifest.json")]
        assert manifest["checkpoint_sha256"] == sha(base / "training/final/model.safetensors")
        assert q["protocol_sha256"] == hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        hm = {r["id"]: r for r in hps["records"]}
        assert len(hm) == len(hps["records"]) == 528
        assert set(hm) == set(expected_hps) | set(expected_comp)
        assert all(hm[i]["prompt"] == prompt and hm[i]["seed"] == 2001 for i, prompt in expected_hps.items())
        H = statistics.mean(hm[i]["hps"] for i in expected_hps)
        assert abs(H - q["H"]) < 1e-12
        cm = {r["id"]: r for r in comp["results"]}
        assert len(cm) == len(comp["results"]) == 128 and set(cm) == set(expected_comp)
        categories = {c: statistics.mean(cm[i]["correct"] for i, r in expected_comp.items() if r["category"] == c)
                      for c in ("counting", "position", "attribute_binding", "multi_object")}
        assert categories == q["categories"] and statistics.mean(categories.values()) == q["C"]
        metrics = [json.loads(line) for line in (base / "training/train_metrics.jsonl").open()]
        assert metrics[-1]["step"] == 799 and all(r["optimizer"] == "AdamW8bit" for r in metrics)
        plans.append(json.loads((base / "training/resume/stochastic_plan.json").read_text()))
        all_results[f"{group}/{seed}"] = {"H": H, "C": q["C"], "model_sha": manifest["checkpoint_sha256"]}
    assert all(p == plans[0] for p in plans)
with (root / "stage1_audit.json").open("x") as stream:
    json.dump({"status": "verified", "calibrations": calibrations, "results": all_results,
               "note": "Historical calibration code reconstructed by reversing only the near-zero rejection added after calibration; all records pass the new guard. HPS uses 400 Pexels records, not all 528 records."}, stream, indent=2)
print("PASS eight stage1 models/budgets/plans, 400 HPS +128 composition records, calibration source guard-only provenance and lambda recomputation")
