"""Read-only verification of the nine independent confirmation runs."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0, "/root/paddlejob/workspace/env_run/ecflux/ecflux_distill_worktree")
from scripts.prepare_teacher_alignment import sha

root = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/outputs/teacher_align_20261207")
base = root / "confirmation"
manifest = json.loads((base / "manifest.json").read_text())
for source, expected in manifest["sources"].items():
    assert sha(Path(source)) == expected, f"source changed: {source}"
pexels = [json.loads(line) for line in (root / "data/confirmation.jsonl").open()]
comp = [json.loads(line) for line in (root / "data/composition_confirmation.jsonl").open()]
expected_hps = {"pexels-" + r["image_sha256"]: r["caption"] for r in pexels}
expected_comp = {r["id"]: r for r in comp}
assert len(expected_hps) == 600 and len(expected_comp) == 128
results = json.loads((base / "results.json").read_text())
checked = 0
for group in ("V4", "V4H4", "V9"):
    for seed in (273, 274, 275):
        run = base / group / f"seed_{seed}"
        metrics = [json.loads(line) for line in (run / "training/train_metrics.jsonl").open()]
        assert metrics[-1]["step"] == 1999, "training did not reach step 1999"
        assert all(r["optimizer"] == "AdamW8bit" for r in metrics)
        assert not (run / "training/deadline_stop.json").exists()
        plan = json.loads((run / "training/resume/stochastic_plan.json").read_text())
        assert plan["version"] == 1 and plan["seed"] == seed and plan["length"] == 147760
        values = []
        for gen in (2001, 2002):
            qdir = run / f"evaluation/seed_{gen}"
            q, hps, comp_result, qmanifest = [json.loads((qdir / name).read_text()) for name in
                                              ("quality.json", "hps.json", "composition.json", "quality_manifest.json")]
            assert qmanifest["checkpoint_sha256"] == sha(run / "training/final/model.safetensors")
            assert q["protocol_sha256"] == hashlib.sha256(json.dumps(qmanifest, sort_keys=True).encode()).hexdigest()
            assert qmanifest["pexels_sha256"] == sha(root / "data/confirmation.jsonl")
            assert qmanifest["composition_sha256"] == sha(root / "data/composition_confirmation.jsonl")
            assert qmanifest["counting_policy"] == "target_only_v2"
            hm = {r["id"]: r for r in hps["records"]}
            assert len(hm) == len(hps["records"]) == 728
            assert set(hm) == set(expected_hps) | set(expected_comp)
            assert all(hm[i]["prompt"] == p and hm[i]["seed"] == gen for i, p in expected_hps.items())
            H = statistics.mean(hm[i]["hps"] for i in expected_hps)
            assert abs(H - q["H"]) < 1e-12
            cm = {r["id"]: r for r in comp_result["results"]}
            assert len(cm) == len(comp_result["results"]) == 128 and set(cm) == set(expected_comp)
            categories = {c: statistics.mean(cm[i]["correct"] for i, r in expected_comp.items() if r["category"] == c)
                          for c in ("counting", "position", "attribute_binding", "multi_object")}
            assert categories == q["categories"]
            assert statistics.mean(categories.values()) == q["C"]
            values.append((H, q["C"]))
        recorded = results["per_run"][f"{group}/{seed}"]
        assert abs(recorded["H"] - statistics.mean(v[0] for v in values)) < 1e-12
        assert abs(recorded["C"] - statistics.mean(v[1] for v in values)) < 1e-12
        checked += 1
print(f"PASS {checked}/9 runs: 2000 optimizer steps, AdamW8bit, same 600+128 frozen inputs, "
      f"728 HPS records with H from 400 Pexels only, 128 composition, checkpoint and protocol hashes, recorded aggregates")
