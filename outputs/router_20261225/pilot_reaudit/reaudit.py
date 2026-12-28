"""Run from the repo with .venv/bin/python -B outputs/router_20261225/pilot_reaudit/reaudit.py."""

import json
import math
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(OUT))
sys.path.insert(0, str(ROOT))

from ecflux.router.pairs import read_prompt_jsonl, sha256_file
from scripts import _router_bench_eval as ev, score_router_pairs as bridge
from scripts.aggregate_router_complex_pilot import COMPONENT_FILES, complex_groups, complex_score

BASE = OUT.parent
OLD = ROOT / "outputs"
PAIRS = OLD / "router_pairs_20261221"
SCORES = OLD / "router_scores_20261221"
STAGE = OLD / "router_bench_stage_20261221"
LEGACY = OLD / "router_labels_pilot_20261221/all"
SEEDS = [701, 702]
SIDES = ("edge", "cloud")
PILOT = ROOT / "data/router_20261221/prompts.jsonl"
FINAL = BASE / "data_v3/prompts.jsonl"


def require(ok, context):
    if not ok:
        raise ValueError(context)


def close(a, b, context):
    require(math.isclose(a, b, rel_tol=0, abs_tol=1e-12), (context, a, b))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def keyed(path, *fields):
    result = {}
    for loc, row in bridge._read_jsonl(path):
        key = tuple(row[f] for f in fields) if len(fields) > 1 else row[fields[0]]
        require(key not in result, (loc, key))
        result[key] = row
    return result


def write(path, data):
    require(path.resolve().is_relative_to(OUT), path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        data = bridge._jsonl(data)
    elif path.suffix == ".json":
        data = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    bridge._atomic_write(path, data)


def audit_side(side, prompts):
    index = {}
    for shard in sorted((PAIRS / side).glob("shard-*/index.jsonl")):
        for loc, row in bridge._read_jsonl(shard):
            key = row["prompt_id"], row["seed"]
            require(key not in index and row["model_id"] == side and row["status"] == "ok", loc)
            bridge.image_source(shard, loc, row)
            index[key] = row
    expected = {(pid, seed) for pid in prompts for seed in SEEDS}
    require(index.keys() == expected, side)
    meta = read(BASE / "development" / f"generation_{side}.json")
    require(meta["input_sha256"] == sha256_file(FINAL) and set(SEEDS) <= set(meta["seeds"]), side)
    formal = next((BASE / "development/pairs" / side).glob("shard-*/index.jsonl"))
    with formal.open() as stream:
        reference = json.loads(next(stream))
    for field in ("model_fingerprint", "generation_config"):
        require(all(r[field] == reference[field] for r in index.values()), (side, field))
    checks, old, new = {}, {}, {}
    for cat, names in ev.TASKS.items():
        raw = STAGE / side / cat
        mapping = bridge._mapping_by_id(raw / "mapping.jsonl")
        manifest = read(raw / "stage_manifest.json")
        require(sha256_file(raw / "mapping.jsonl") == manifest["mapping_sha256"], raw)
        retained = keyed(SCORES / side / cat / "per_image.jsonl", "question_id")
        require(mapping.keys() == retained.keys() and len(mapping) == 20, raw)
        parts, audit = {}, {}
        for name in names:
            parts[name], check = ev.verify(name, raw, mapping)
            check["result_sha256"] = sha256_file(check["result_path"])
            check["summary_sha256"] = sha256_file(check["summary_path"])
            audit[name] = check
        checks[cat] = audit
        if cat == "complex":
            groups = complex_groups(ev.DATA, "train", {q: r["prompt"] for q, r in mapping.items()})
            with tempfile.TemporaryDirectory(dir=OUT) as tmp:
                directory = Path(tmp)
                ev.prepare_complex(directory, mapping, parts, "train", SEEDS)
                ev.execute("complex", "complex", directory, SEEDS)
                corrected, result = ev.verify("complex", directory, mapping)
                ev.check_complex(groups, {**parts, "complex": corrected})
                audit["train_reduction"] = {k: v for k, v in result.items() if not k.endswith("_path")}
                audit["group_counts"] = dict(Counter(groups.values()))
                audit["changed_images"] = sum(corrected[q][0] != parts["complex"][q][0] for q in mapping)
        output = []
        for qid, mapped in sorted(mapping.items()):
            r = retained[qid]
            key = r["prompt_id"], r["seed"]
            require(key not in old and r["category"] == cat and r["model_id"] == side, key)
            require(all(mapped[k] == r[k] == index[key][k] for k in bridge.PAIR_FIELDS), key)
            require(Path(mapped["sample_path"]).resolve() == Path(index[key]["image_path"]).resolve(), key)
            score, record = parts[names[-1]][qid]
            require(record == r["raw_score"] and score == r["score"], (side, cat, qid))
            old[key] = score
            if cat == "complex":
                values = {name: parts[name][qid][0] for name in COMPONENT_FILES}
                close(score, complex_score("spatialaction", **values), key)
                r = dict(r, score=corrected[qid][0], raw_score=corrected[qid][1],
                         legacy_score=score, legacy_raw_score=record, complex_group=groups[qid],
                         raw_components={name: parts[name][qid][1] for name in COMPONENT_FILES})
            output.append(r)
            new[key] = r["score"]
        write(OUT / "bench" / side / cat / "per_image.jsonl", output)
    require(old.keys() == new.keys() == expected, side)
    return checks, old, new


def strict_labels():
    cmd = [".venv/bin/python", "-B", "scripts/build_router_labels.py", "--prompts", OUT / "prompts.jsonl",
           "--pairs", PAIRS, "--bench", OUT / "bench", "--aux", BASE / "aux_pilot",
           "--seeds", *map(str, SEEDS), "--splits", "train", "--out", OUT / "labels"]
    subprocess.run(cmd, cwd=ROOT, check=True)
    return [str(a) for a in cmd]


def main():
    final_meta = read(FINAL.with_name("split_manifest.json"))
    require(sha256_file(FINAL) == final_meta["inventory_sha256"], FINAL)
    require(sha256_file(PILOT) == final_meta["original_inventory_sha256"], PILOT)
    final = keyed(FINAL, "prompt_id")
    pilot = {r["prompt_id"]: r for r in read_prompt_jsonl(PILOT) if r["pilot"]}
    require(Counter(r["category"] for r in pilot.values()) == {cat: 10 for cat in ev.TASKS}, PILOT)
    require(all(r["split"] == "train" for r in pilot.values()), PILOT)
    write(OUT / "prompts.jsonl", pilot.values())
    checks, old, new = {}, {}, {}
    for side in SIDES:
        checks[side], old[side], new[side] = audit_side(side, pilot)
    cmd = strict_labels()
    labels = keyed(OUT / "labels/labels.jsonl", "prompt_id")
    requests = keyed(OUT / "labels/requests.jsonl", "prompt_id", "seed")
    past = keyed(LEGACY / "labels.jsonl", "prompt_id")
    require(past.keys() == labels.keys() == pilot.keys() and requests.keys() == old["edge"].keys(), "coverage")
    require(read(LEGACY / "manifest.json")["labels"]["norm"] == "zscore", "legacy norm")
    means = {side: {p: mean(old[side][p, s] for s in SEEDS) for p in pilot} for side in SIDES}
    differences = {p: means["cloud"][p] - means["edge"][p] for p in pilot}
    center, scale = mean(differences.values()), pstdev(differences.values()) + 1e-8
    comparison = []
    for p, prompt in pilot.items():
        for side in SIDES:
            close(means[side][p], past[p]["t2icompbench_" + side], p)
            for seed in SEEDS:
                close(requests[p, seed]["score_" + side], new[side][p, seed], (p, seed))
        z = (differences[p] - center) / scale
        close(z, past[p]["gap"], p)
        require(int(z > 0) == past[p]["label"], p)
        before, after = [math.fsum(d["cloud"][p, s] - d["edge"][p, s] for s in SEEDS) / 2
                         for d in (old, new)]
        close(after, labels[p]["gap"], p)
        require(labels[p]["label"] == int(after > 0), p)
        if p in final:
            require(final[p]["pilot"] and all(prompt[k] == final[p][k]
                    for k in ("prompt", "category", "official_idx", "split")), p)
        comparison.append(dict(prompt_id=p, prompt=prompt["prompt"], category=prompt["category"],
                               legacy_z_gap=past[p]["gap"], legacy_positive=past[p]["label"],
                               old_raw_gap=before, old_raw_positive=int(before > 0),
                               corrected_gap=after, corrected_positive=labels[p]["label"],
                               retained_in_v3=p in final, final_split=final.get(p, {}).get("split")))
    write(OUT / "comparison.jsonl", comparison)
    write(OUT / "raw_checks.json", checks)
    raw_errors = [checks[s][cat][name]["abs_error"] for s in SIDES
                  for cat, names in ev.TASKS.items() for name in names]

    def stats(items):
        return dict(prompts=len(items), images=4 * len(items),
                    **{k: sum(r[k] for r in items) for k in
                       ("legacy_positive", "old_raw_positive", "corrected_positive", "retained_in_v3")},
                    corrected_ties=sum(r["corrected_gap"] == 0 for r in items),
                    legacy_flips=sum(r["legacy_positive"] != r["corrected_positive"] for r in items),
                    group_flips=sum(r["old_raw_positive"] != r["corrected_positive"] for r in items))

    summary = dict(all=stats(comparison), retained=stats([r for r in comparison if r["retained_in_v3"]]),
                   excluded_ids=[r["prompt_id"] for r in comparison if not r["retained_in_v3"]],
                   by_category={cat: stats([r for r in comparison if r["category"] == cat]) for cat in ev.TASKS},
                   original_inventory_sha256=sha256_file(PILOT), final_inventory_sha256=sha256_file(FINAL),
                   legacy_z_center=center, legacy_z_scale=scale, seeds=SEEDS, strict_command=cmd,
                   train_groups_sha256={f.name: sha256_file(f) for f in sorted(ev.DATA.glob("complex_train_*.txt"))},
                   aux_sha256={s: sha256_file(BASE / "aux_pilot" / s / "per_image.jsonl") for s in SIDES},
                   raw_checks=len(raw_errors), max_raw_mean_error=max(raw_errors))
    write(OUT / "summary.json", summary)
    print(bridge._json(summary["all"]), bridge._json(summary["retained"]))


if __name__ == "__main__":
    main()
