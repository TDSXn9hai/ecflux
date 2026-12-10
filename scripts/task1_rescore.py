"""CPU-only versioned reassessment of saved detections; no models or generation."""
import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path

CODE = Path(__file__).with_name("task1_composition.py")
spec = importlib.util.spec_from_file_location("rescore_composition", CODE)
composition = importlib.util.module_from_spec(spec)
spec.loader.exec_module(composition)
CONFIGS = ("V", "Legacy", "VH_low", "VH_high", "VA_low", "VA_high", "F")
NOTE = "target_only_v2 checks requested counts, relations and colors; does not verify 'no other objects'. Operational detector/VQA proxy, not official GenEval or human truth."


def indexed(records):
    result = {r["id"]: r for r in records}
    if len(result) != len(records) or not result:
        raise ValueError("empty or duplicate IDs")
    return result


def aggregate(records):
    counts = Counter(r["category"] for r in records)
    categories = {c: sum(r["correct"] for r in records if r["category"] == c) / n
                  for c, n in sorted(counts.items())}
    return categories, sum(categories.values()) / len(categories)


def near(a, b):
    if not math.isfinite(float(a)) or not math.isclose(a, b, rel_tol=0, abs_tol=1e-12):
        raise ValueError("nonfinite or inconsistent aggregate")


def validate_student_identity(quality, manifest, checkpoint):
    if Path(quality["student"]).resolve() != checkpoint.resolve() or quality["seed"] != 1001:
        raise ValueError("group/student identity mismatch")
    if manifest["checkpoint_sha256"] != composition.sha(checkpoint / "model.safetensors"):
        raise ValueError("group/checkpoint identity mismatch")


def validate_rules(provenance):
    rules = {"detector_threshold": .5, "nms_iou": .5, "vqa_yes_threshold": .5,
             "geometric_rule": "strict box-center ordering"}
    if any(provenance.get(k) != v for k, v in rules.items()):
        raise ValueError("legacy scoring rule mismatch")


def validate_hps_records(records, expected):
    actual = indexed(records)
    if set(actual) != set(expected):
        raise ValueError("missing/extra HPS IDs")
    for identity, row in actual.items():
        if row["prompt"] != expected[identity]["prompt"] or row["seed"] != 1001:
            raise ValueError("HPS prompt/seed mismatch")
        if not math.isfinite(float(row["hps"])):
            raise ValueError("nonfinite HPS score")


def rescore_records(prompts, old):
    metas, previous = indexed(prompts), indexed(old["results"])
    if set(metas) != set(previous):
        raise ValueError("missing/extra IDs")
    revised, changed = [], []
    for record in old["results"]:
        meta = metas[record["id"]]
        if record["category"] != meta["category"]:
            raise ValueError("category mismatch")
        legacy = composition.check_composition(meta, record["detections"], record["color_yes"])
        if type(record["correct"]) is not bool or legacy != record["correct"]:
            raise ValueError("legacy result not reproducible")
        correct = composition.check_composition(meta, record["detections"], record["color_yes"],
                                                counting_policy="target_only_v2")
        revised.append(dict(copy.deepcopy(record), correct=correct, legacy_correct=legacy))
        if correct != legacy:
            changed.append(record["id"])
    categories, legacy_C = aggregate(old["results"])
    if set(categories) != set(old["categories"]):
        raise ValueError("category keys differ")
    for c in categories:
        near(categories[c], old["categories"][c])
    near(legacy_C, old["C"])
    new_categories, score = aggregate(revised)
    return {"metric": "operational_composition_correctness", "policy": "target_only_v2",
            "note": NOTE, "legacy_C": legacy_C, "legacy_categories": categories,
            "C": score, "categories": new_categories, "results": revised, "changed_ids": changed}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.open()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.root.is_absolute() or not args.out.is_absolute() or args.out.exists():
        parser.error("absolute root and new absolute output directory required")
    if not args.out.parent.is_dir():
        parser.error("output parent must exist")
    selection = args.root / "composition_calibration/selection.jsonl"
    pexels_selection = args.root / "prepared_verified/selection.jsonl"
    expected_pexels = indexed([{"id": "pexels-" + r["image_sha256"], "prompt": r["caption"]}
                               for r in rows(pexels_selection)])
    if len(expected_pexels) != 400:
        raise ValueError("complete fixed Pexels selection required")
    prompts = rows(selection)
    metas = indexed(prompts)
    if Counter(r["category"] for r in prompts) != {
            "counting": 32, "position": 32, "attribute_binding": 32, "multi_object": 32}:
        raise ValueError("complete balanced 128-prompt selection required")
    groups = {}
    common_protocol = None
    for config in CONFIGS:
        for seed in (42, 43):
            base = args.root / "screen" / config / f"seed_{seed}" / "evaluation/seed_1001"
            paths = [base / name for name in ("composition.json", "quality.json", "hps.json",
                                             "quality_manifest.json", "composition_images.jsonl")]
            old, quality, hps, manifest = map(read, paths[:4])
            checkpoint = args.root / "screen" / config / f"seed_{seed}" / "training/final"
            validate_student_identity(quality, manifest, checkpoint)
            image_rows = rows(paths[4])
            if set(indexed(image_rows)) != set(metas) or old.get("probe"):
                raise ValueError("incomplete image IDs or probe result")
            provenance = old["provenance"]
            validate_rules(provenance)
            if manifest["pexels_sha256"] != composition.sha(pexels_selection):
                raise ValueError("Pexels selection source mismatch")
            source_hash = composition.sha(selection)
            if provenance["prompt_sha256"] != source_hash or manifest["composition_sha256"] != source_hash:
                raise ValueError("selection provenance mismatch")
            if provenance["image_index_sha256"] != composition.sha(paths[4]):
                raise ValueError("image index provenance mismatch")
            # Old evaluator hashes must agree with each other, not the edited v2 code.
            if provenance["code_sha256"] != manifest["composition_code_sha256"]:
                raise ValueError("legacy evaluator provenance mismatch")
            identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
            if quality["protocol_sha256"] != identity or manifest["seed"] != 1001:
                raise ValueError("quality protocol mismatch")
            protocol = {k: v for k, v in manifest.items() if k != "checkpoint_sha256"}
            if common_protocol is None:
                common_protocol = protocol
            if protocol != common_protocol:
                raise ValueError("inconsistent evaluation protocols across groups")
            for key in ("detector_sha256", "blip_sha256"):
                if manifest[key] != provenance[key]:
                    raise ValueError("evaluation model provenance mismatch")
            rescored = rescore_records(prompts, old)
            near(quality["C"], rescored["legacy_C"])
            if quality["categories"] != rescored["legacy_categories"]:
                raise ValueError("quality category mismatch")
            near(quality["H"], hps["H"])
            all_hps = indexed(hps["records"])
            if set(all_hps) != set(expected_pexels) | set(metas):
                raise ValueError("incomplete joint HPS IDs")
            validate_hps_records([r for r in hps["records"] if r["category"] == "pexels"], expected_pexels)
            pexels = [r["hps"] for r in hps["records"] if r["category"] == "pexels"]
            if len(pexels) != 400:
                raise ValueError("complete 400-image HPS selection required")
            near(hps["H"], sum(pexels) / len(pexels))
            image_hashes = {}
            for row in image_rows:
                meta = metas[row["id"]]
                if row["prompt"] != meta["prompt"] or row["category"] != meta["category"] or row["seed"] != 1001:
                    raise ValueError("image/prompt identity mismatch")
                image = Path(row["image"])
                if not image.is_absolute() or not image.is_file():
                    raise ValueError("missing absolute image")
                if image.resolve() != (base / "images" / f"{row['id']}.png").resolve():
                    raise ValueError("cross-group image mismatch")
                if any(all_hps[row["id"]].get(k) != row[k] for k in ("prompt", "category", "image", "seed")):
                    raise ValueError("composition HPS identity mismatch")
                image_hashes[row["id"]] = composition.sha(image)
            rescored.update(H=quality["H"], config=config, training_seed=seed,
                            source_sha256={str(p): composition.sha(p) for p in paths + [selection, pexels_selection,
                                              checkpoint / "model.safetensors"]},
                            image_sha256=image_hashes,
                            code_sha256={str(p): composition.sha(p) for p in (CODE, Path(__file__))})
            groups[f"{config}/{seed}"] = rescored
    summary = {"note": NOTE, "groups": {}, "paired_vs_V": {}}
    for config in CONFIGS:
        pair = [groups[f"{config}/{s}"] for s in (42, 43)]
        summary["groups"][config] = {
            "H": sum(p["H"] for p in pair) / 2, "C": sum(p["C"] for p in pair) / 2,
            "counting": sum(p["categories"]["counting"] for p in pair) / 2,
            "per_seed": [{"seed": p["training_seed"], "H": p["H"], "C": p["C"],
                          "categories": p["categories"]} for p in pair]}
        delta = [{"seed": s, "H": groups[f"{config}/{s}"]["H"] - groups[f"V/{s}"]["H"],
                  "C": groups[f"{config}/{s}"]["C"] - groups[f"V/{s}"]["C"]} for s in (42, 43)]
        summary["paired_vs_V"][config] = {
            "deltas": delta, "worthwhile_sensitivity": all(d["H"] >= -.003 and d["C"] >= 0 for d in delta)
            and sum(d["C"] for d in delta) / 2 >= .01}
    # All fourteen groups have passed preflight before any output is created.
    args.out.mkdir()
    for key, value in groups.items():
        with (args.out / (key.replace("/", "_seed_") + ".json")).open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
    with (args.out / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
