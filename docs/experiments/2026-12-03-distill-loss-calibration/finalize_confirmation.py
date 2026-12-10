"""Validate frozen confirmation outcomes and save paired descriptive statistics."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_repo/outputs/task1_20261204")
CODE = Path("/root/paddlejob/workspace/env_run/ecflux/ecflux_distill_worktree")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    result = [json.loads(line) for line in path.open()]
    if len({r.get("id", r.get("image_sha256")) for r in result}) != len(result):
        raise ValueError("duplicate IDs")
    return result


pexels_path = ROOT / "prepared_verified/confirmation.jsonl"
comp_path = ROOT / "composition_calibration/confirmation.jsonl"
pexels = {f"pexels-{r['image_sha256']}": r["caption"] for r in rows(pexels_path)}
comp = {r["id"]: r for r in rows(comp_path)}
if len(pexels) != 600 or len(comp) != 128:
    raise ValueError("wrong frozen confirmation size")
summary = {"note": "Descriptive two-training-seed results; two generation seeds do not increase training replication. C is an operational detector/VQA proxy and does not verify 'no other objects'. No statistical significance claim.",
           "groups": {}, "paired_vs_V": {}, "source_sha256": {}, "inputs": {str(p): sha(p) for p in (pexels_path, comp_path)}}
protocol = None
for cfg in ("V", "Legacy", "F"):
    means = []
    for seed in (42, 43):
        values = []
        checkpoint = ROOT / f"screen/{cfg}/seed_{seed}/training/final/model.safetensors"
        checkpoint_sha = sha(checkpoint)
        summary["source_sha256"][str(checkpoint)] = checkpoint_sha
        for gen in (1001, 1002):
            base = ROOT / f"confirmation_v2/{cfg}/seed_{seed}/seed_{gen}"
            q, hps, c, manifest = [read(base / name) for name in ("quality.json", "hps.json", "composition.json", "quality_manifest.json")]
            if q["student"] != str(checkpoint.parent) or q["seed"] != gen or manifest["checkpoint_sha256"] != checkpoint_sha:
                raise ValueError("checkpoint/seed mismatch")
            if q["protocol_sha256"] != hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest():
                raise ValueError("quality identity mismatch")
            common = {k: v for k, v in manifest.items() if k not in ("checkpoint_sha256", "seed")}
            if protocol is None:
                protocol = common
            if common != protocol or common["counting_policy"] != "target_only_v2":
                raise ValueError("evaluation protocol mismatch")
            if common["pexels_sha256"] != sha(pexels_path) or common["composition_sha256"] != sha(comp_path):
                raise ValueError("frozen input identity mismatch")
            provenance = c["provenance"]
            if any(provenance[k] != expected for k, expected in {
                    "detector_threshold": .5, "nms_iou": .5, "vqa_yes_threshold": .5,
                    "counting_policy": "target_only_v2", "geometric_rule": "strict box-center ordering"}.items()):
                raise ValueError("composition rules mismatch")
            record_map = {r["id"]: r for r in hps["records"]}
            if len(record_map) != len(hps["records"]) or set(record_map) != set(pexels) | set(comp):
                raise ValueError("HPS IDs incomplete")
            for identity, prompt in pexels.items():
                r = record_map[identity]
                if r["category"] != "pexels" or r["prompt"] != prompt or r["seed"] != gen:
                    raise ValueError("Pexels record mismatch")
            H = statistics.mean(record_map[i]["hps"] for i in pexels)
            Cmap = {r["id"]: r for r in c["results"]}
            if len(Cmap) != len(c["results"]) or set(Cmap) != set(comp) or c["probe"]:
                raise ValueError("composition IDs incomplete")
            categories = {}
            for category in ("counting", "position", "attribute_binding", "multi_object"):
                selected = [r for i, r in Cmap.items() if comp[i]["category"] == category]
                if len(selected) != 32 or any(r["category"] != category or type(r["correct"]) is not bool for r in selected):
                    raise ValueError("composition categories incomplete")
                categories[category] = statistics.mean(r["correct"] for r in selected)
            C = statistics.mean(categories.values())
            if abs(H - q["H"]) > 1e-12 or abs(H - hps["H"]) > 1e-12 or C != q["C"] or C != c["C"]:
                raise ValueError("reported quality mismatch")
            if categories != q["categories"] or categories != c["categories"]:
                raise ValueError("reported category mismatch")
            values.append({"generation_seed": gen, "H": H, "C": C, "categories": categories})
            for name in ("quality.json", "hps.json", "composition.json", "quality_manifest.json"):
                p = base / name
                summary["source_sha256"][str(p)] = sha(p)
        means.append({"training_seed": seed, "H": statistics.mean(v["H"] for v in values),
                      "C": statistics.mean(v["C"] for v in values), "generation_results": values})
    summary["groups"][cfg] = {"H": statistics.mean(v["H"] for v in means),
                              "C": statistics.mean(v["C"] for v in means), "training_results": means}
for cfg in ("Legacy", "F"):
    delta = [{"training_seed": seed, **{metric:
              summary["groups"][cfg]["training_results"][index][metric] -
              summary["groups"]["V"]["training_results"][index][metric] for metric in ("H", "C")}}
             for index, seed in enumerate((42, 43))]
    summary["paired_vs_V"][cfg] = {"per_training_seed": delta,
                                   "H": statistics.mean(d["H"] for d in delta),
                                   "C": statistics.mean(d["C"] for d in delta)}
summary["protocol"] = protocol
with (ROOT / "confirmation_summary_v2.json").open("x") as stream:
    json.dump(summary, stream, indent=2, allow_nan=False)
for cfg, value in summary["groups"].items():
    print(cfg, value["H"], value["C"])
print(json.dumps(summary["paired_vs_V"], indent=2))
