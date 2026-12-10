"""Freeze teacher experiment splits without modifying the original dataset."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def normalized(value):
    return " ".join(value.casefold().split())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def partition_records(rows, seen, fit_count, val_count, confirm_count):
    if len({r["image_sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate source images")
    seen_captions = {normalized(rows[i]["caption"]) for i in seen}
    candidates = sorted((r for i, r in enumerate(rows) if i not in seen
                         and normalized(r["caption"]) not in seen_captions), key=lambda r: r["image_sha256"])
    selected, captions = [], set()
    total = fit_count + val_count + confirm_count
    for row in candidates:
        caption = normalized(row["caption"])
        if caption and caption not in captions:
            selected.append(row)
            captions.add(caption)
        if len(selected) == total:
            break
    if len(selected) != total:
        raise ValueError("insufficient unseen unique candidates")
    return {"fit": selected[:fit_count], "feature_val": selected[fit_count:fit_count + val_count],
            "confirmation": selected[fit_count + val_count:],
            "train": [r for r in rows if normalized(r["caption"]) not in captions]}


def read_rows(path):
    return [json.loads(line) for line in path.open()]


def absolute_records(records, source_root):
    return [dict(r, image=str((source_root / r["image"]).resolve())) for r in records]


def validate_output(repo, out):
    if not repo.is_absolute() or out.resolve() != repo.resolve() / "outputs/teacher_align_20261207":
        raise ValueError("output must be the approved experiment root")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    repo, out = args.repo_root, args.out
    validate_output(repo, out)
    if out.exists() or not out.is_absolute() or not out.parent.is_dir():
        raise ValueError("new absolute output and existing parent required")
    source = repo / "data/pexels_aes/index_train.jsonl"
    metadata = json.loads((source.parent / "metadata.json").read_text())
    if sha(source) != metadata["index_hashes"]["index_train.jsonl"]:
        raise ValueError("source index checksum mismatch")
    records = absolute_records(read_rows(source), source.parent)
    from ecflux.distill.stochastic import StochasticPlan
    seen = set()
    old = repo / "outputs/task1_20261204"
    plan_identities = {}
    for seed in (42, 43):
        plan = StochasticPlan(seed, len(records), 64, 1, 2)
        for group in ("V", "Legacy", "VH_low", "VH_high", "VA_low", "VA_high", "F"):
            plan_path = old / f"screen/{group}/seed_{seed}/training/resume/stochastic_plan.json"
            if json.loads(plan_path.read_text()) != plan.state_dict():
                raise ValueError("old training stochastic plan mismatch")
            plan_identities[str(plan_path)] = sha(plan_path)
        for step in range(800):
            for micro in range(64):
                seen.update(plan.batch_indices(step, micro))
    diag = json.loads((old / "prepared_verified/manifest.json").read_text())["diagnostics"]
    diagnostic_ids = {r["image_sha256"] for r in diag}
    seen.update(i for i, r in enumerate(records) if r["image_sha256"] in diagnostic_ids)
    splits = partition_records(records, seen, 512, 128, 600)
    for row in splits["fit"] + splits["feature_val"] + splits["confirmation"]:
        path = Path(row["image"])
        if not path.is_file() or sha(path) != row["image_sha256"]:
            raise ValueError("heldout source image checksum mismatch")
    excluded = {normalized(r["caption"]) for r in records}
    excluded.update(normalized(r["prompt"]) for name in ("selection", "confirmation")
                    for r in read_rows(old / f"composition_calibration/{name}.jsonl"))
    candidates = []
    styles = ("A sharp documentary photograph", "A bright photorealistic scene",
              "A carefully composed illustration", "A high-detail realistic rendering")
    nouns = (("cat", "cats"), ("dog", "dogs"), ("horse", "horses"), ("bird", "birds"))
    pairs = (("cat", "dog"), ("car", "bicycle"), ("chair", "clock"), ("horse", "bird"))
    for (noun, plural), count, style in itertools.product(nouns, (1, 2, 3, 4), styles):
        candidates.append({"category": "counting", "objects": {noun: count},
                           "prompt": f"{style} containing exactly {count} {noun if count == 1 else plural}."})
    for (a, b), relation, style in itertools.product(pairs, ("left of", "right of", "above", "below"), styles):
        candidates.append({"category": "position", "objects": {a: 1, b: 1}, "relation": [a, relation, b],
                           "prompt": f"{style}: one {a} clearly {relation} one {b}."})
    for (a, b), (ca, cb), style in itertools.product(pairs, (("red", "blue"), ("green", "yellow"),
                                                            ("blue", "red"), ("yellow", "green")), styles):
        candidates.append({"category": "attribute_binding", "objects": {a: 1, b: 1}, "colors": {a: ca, b: cb},
                           "prompt": f"{style} containing a {ca} {a} together with a {cb} {b}."})
    for objects, style, qualifier in itertools.product(
            (("cat", "dog", "bird"), ("car", "bicycle", "chair"), ("horse", "cat", "clock"), ("bird", "chair", "dog")),
            styles, ("all visible and separated", "each clearly distinguishable",
                     "with no occlusion between them", "all shown in full")):
        a, b, c = objects
        candidates.append({"category": "multi_object", "objects": {o: 1 for o in objects},
                           "prompt": f"{style} containing one {a}, one {b}, and one {c}, {qualifier}."})
    composition = []
    for category in ("counting", "position", "attribute_binding", "multi_object"):
        group = sorted((r for r in candidates if r["category"] == category),
                       key=lambda r: hashlib.sha256(normalized(r["prompt"]).encode()).hexdigest())
        group = [r for r in group if normalized(r["prompt"]) not in excluded]
        if len(group) < 32:
            raise ValueError("insufficient independent composition prompts")
        composition.extend(group[:32])
    for i, row in enumerate(composition):
        row["id"] = f"teacher-align-confirm-{i:03d}"
    if len({normalized(r["prompt"]) for r in composition}) != 128:
        raise ValueError("duplicate confirmation prompts")
    # All source checks finish before the new directory is created.
    out.mkdir()
    data = out / "data"
    data.mkdir()
    for name, rows in splits.items():
        with (data / f"{name}.jsonl").open("x") as stream:
            stream.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for name, rows in (("selection", read_rows(old / "prepared_verified/selection.jsonl")),
                       ("composition_selection", read_rows(old / "composition_calibration/selection.jsonl")),
                       ("composition_confirmation", composition)):
        with (data / f"{name}.jsonl").open("x") as stream:
            stream.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    manifest = {"source_sha256": sha(source), "split_counts": {k: len(v) for k, v in splits.items()},
                "old_seen_indices_count": len(seen), "old_seen_index_set_sha256":
                hashlib.sha256(json.dumps(sorted(seen)).encode()).hexdigest(),
                "preparation_code_sha256": sha(Path(__file__)),
                "stochastic_code_sha256": sha(Path(__file__).resolve().parents[1] / "ecflux/distill/stochastic.py"),
                "old_plan_sources": plan_identities,
                "diagnostics_manifest_sha256": sha(old / "prepared_verified/manifest.json"),
                "files": {p.name: sha(p) for p in data.glob("*.jsonl")},
                "note": "New confirmation drawn from old-training unseen images; development inputs reused, not independent confirmation."}
    with (out / "data_manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
