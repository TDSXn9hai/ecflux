"""Summarize saved Task 1 composition pilot evaluations on CPU."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from statistics import fmean
from tempfile import NamedTemporaryFile


CATEGORIES = ("counting", "position", "attribute_binding", "multi_object")
STRATA = (*CATEGORIES, "pexels")
ARMS = {
    "A": "Pure Pexels, GT-RF",
    "B": "20% first teacher images mixed with Pexels, GT-RF",
    "C": "20% verified teacher images mixed with Pexels, GT-RF",
    "V": "Pure Pexels, 4B vel-only",
}
CONTRASTS = (("C", "B"), ("B", "A"), ("C", "A"), ("V", "A"))
FILES = ("quality.json", "composition.json", "hps.json")
PROTOCOL_FIELDS = {
    "prompt_sha256": str, "counting_policy": str, "code_sha256": str,
    "detector_sha256": str, "blip_sha256": str, "geometric_rule": str,
    "detector_threshold": float, "nms_iou": float, "vqa_yes_threshold": float,
}
METRIC_NOTE = (
    "C is an operational detector/VQA proxy. Official GenEval and human judgments require "
    "separate evaluation. The target_only_v2 counting policy checks requested labels only "
    "and cannot establish that other objects are absent. H is mean HPS on held-out Pexels prompts."
)
METHOD = (
    "Within each training seed, average the two paired generation-seed differences for each "
    "prompt. Resample these prompt differences with replacement within each category at its "
    "observed size for percentile 95% intervals. C gives each of the four categories equal "
    "weight. H uses a separate Pexels prompt stratum. Intervals are conditional on the saved "
    "training run pair and generation seeds. Pooled values are descriptive means of the two "
    "training-seed estimates. There are two training replicates per arm."
)


@dataclass
class Evaluation:
    prompts: dict[str, tuple[str, str]]
    correct: dict[str, bool]
    hps: dict[str, float]
    protocol: dict
    scores: dict


def read_object(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return value


def index_rows(rows, source):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{source}: expected a nonempty list of records")
    index = {}
    for number, row in enumerate(rows, 1):
        identity = row.get("id") if isinstance(row, dict) else None
        if not isinstance(identity, str) or not identity.strip():
            raise ValueError(f"{source}: record {number} has no valid prompt ID")
        if identity in index:
            raise ValueError(f"{source}: duplicate prompt ID {identity!r}")
        index[identity] = row
    return index


def prompt_index(rows, source, categories):
    prompts = {}
    for identity, row in rows.items():
        category, text = row.get("category"), row.get("prompt")
        if category not in categories or not isinstance(text, str) or not text.strip():
            raise ValueError(f"{source}: invalid category or prompt text for {identity!r}")
        prompts[identity] = (category, text)
    absent = set(categories) - {category for category, _ in prompts.values()}
    if absent:
        raise ValueError(f"{source}: missing categories {', '.join(sorted(absent))}")
    return prompts


def read_prompt_manifest(path, categories):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if categories == ("pexels",):
        pexels = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("image_sha256"), str) or not row["image_sha256"]:
                raise ValueError("Pexels manifest rows require image_sha256")
            pexels.append({"id": "pexels-" + row["image_sha256"], "category": "pexels", "prompt": row.get("caption")})
        rows = pexels
    return prompt_index(index_rows(rows, path.name), path.name, categories)


def coverage_difference(expected, actual):
    differences = {
        "missing": expected.keys() - actual.keys(),
        "extra": actual.keys() - expected.keys(),
        "changed category or text": {key for key in expected.keys() & actual.keys()
                                     if expected[key] != actual[key]},
    }
    return ", ".join(f"{len(ids)} {kind} (e.g. {', '.join(map(repr, sorted(ids)[:3]))})"
                     for kind, ids in differences.items() if ids)


def check_score(value, expected, source):
    if type(value) not in (float, int) or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{source}: expected {expected:.15g} from the records, got {value!r}")


def read_evaluation(directory, seed, checkpoint, run):
    quality, composition, hps = (read_object(directory / name) for name in FILES)
    if type(quality.get("seed")) is not int or quality["seed"] != seed:
        raise ValueError(f"quality.json: expected generation seed {seed}")
    if "student" in quality:
        student = quality["student"]
        relative_final = (run / "training/final").parts
        if not isinstance(student, str) or not student or (
            Path(student).parts[-len(relative_final):] != relative_final
            and Path(student).resolve() != checkpoint.parent.resolve()
        ):
            raise ValueError(f"quality.json: student does not point to {run / 'training/final'}")
    if composition.get("probe", False) is not False:
        raise ValueError("composition.json: probe or subset evaluation")
    if composition.get("metric", "operational_composition_correctness") != "operational_composition_correctness":
        raise ValueError("composition.json: unexpected composition metric")
    provenance = composition.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("composition.json: invalid provenance")
    protocol = {key: provenance[key] for key in PROTOCOL_FIELDS if key in provenance}
    for key, value in protocol.items():
        if PROTOCOL_FIELDS[key] is str:
            valid = isinstance(value, str) and bool(value.strip())
        else:
            valid = type(value) in (int, float) and math.isfinite(value)
        if not valid:
            raise ValueError(f"composition.json: invalid provenance value for {key}")

    records = index_rows(hps.get("records"), "hps.json")
    prompts = prompt_index(records, "hps.json", STRATA)
    hps_values = {}
    for identity, row in records.items():
        if type(row.get("seed")) is not int or row["seed"] != seed:
            raise ValueError(f"hps.json: expected generation seed {seed} for {identity!r}")
        score = row.get("hps")
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError(f"hps.json: invalid HPS for {identity!r}")
        if row["category"] == "pexels":
            hps_values[identity] = score

    results = index_rows(composition.get("results"), "composition.json")
    expected = {identity: text for identity, text in prompts.items() if text[0] != "pexels"}
    actual = {identity: (row.get("category"), row.get("prompt", prompts.get(identity, (None, None))[1]))
              for identity, row in results.items()}
    if difference := coverage_difference(expected, actual):
        raise ValueError(f"composition.json vs hps.json: {difference}")
    correct = {}
    for identity, row in results.items():
        if type(row.get("correct")) is not bool:
            raise ValueError(f"composition.json: expected boolean correctness for {identity!r}")
        correct[identity] = row["correct"]

    categories = {category: fmean(correct[i] for i in results if results[i]["category"] == category)
                  for category in CATEGORIES}
    scores = {"C": fmean(categories.values()), "H": fmean(hps_values.values()),
              "categories": categories}
    for name, document in (("quality.json", quality), ("composition.json", composition)):
        check_score(document.get("C"), scores["C"], f"{name} C")
        reported = document.get("categories")
        if not isinstance(reported, dict) or reported.keys() != categories.keys():
            raise ValueError(f"{name}: expected the four Task 1 categories")
        for category, score in categories.items():
            check_score(reported[category], score, f"{name} {category}")
    check_score(quality.get("H"), scores["H"], "quality.json H")
    check_score(hps.get("H"), scores["H"], "hps.json H")
    return Evaluation(prompts, correct, hps_values, protocol, scores)


def mean_scores(rows):
    return {
        "C": fmean(row["C"] for row in rows),
        "H": fmean(row["H"] for row in rows),
        "categories": {category: fmean(row["categories"][category] for row in rows)
                       for category in CATEGORIES},
    }


def percentile(sorted_values, fraction):
    position = fraction * (len(sorted_values) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    return sorted_values[lower] + (position - lower) * (sorted_values[upper] - sorted_values[lower])


def paired_bootstrap(pairs, reps, rng_seed):
    # Sort IDs so reordering JSON rows does not change the bootstrap draws.
    strata = {category: [] for category in STRATA}
    for identity, (category, _) in sorted(pairs[0][0].prompts.items()):
        if category == "pexels":
            differences = [left.hps[identity] - right.hps[identity] for left, right in pairs]
        else:
            differences = [left.correct[identity] - right.correct[identity] for left, right in pairs]
        strata[category].append(fmean(differences))

    rng = random.Random(rng_seed)
    draws = {category: [] for category in (*STRATA, "C")}
    for _ in range(reps):
        sampled = {category: fmean(rng.choices(values, k=len(values)))
                   for category, values in strata.items()}
        for category, value in sampled.items():
            draws[category].append(value)
        draws["C"].append(fmean(sampled[category] for category in CATEGORIES))

    point = {category: fmean(values) for category, values in strata.items()}
    point["C"] = fmean(point[category] for category in CATEGORIES)
    estimates = {}
    for category, values in draws.items():
        values.sort()
        estimates[category] = {"delta": point[category],
                               "ci95": [percentile(values, p) for p in (0.025, 0.975)],
                               "n_prompts": (sum(len(strata[c]) for c in CATEGORIES)
                                             if category == "C" else len(strata[category]))}
    return {"C": estimates["C"], "H": estimates["pexels"],
            "categories": {category: estimates[category] for category in CATEGORIES}}


def delta_scores(estimate):
    return {"C": estimate["C"]["delta"], "H": estimate["H"]["delta"],
            "categories": {c: estimate["categories"][c]["delta"] for c in CATEGORIES}}


def summarize(root, train_seeds, gen_seeds, reps, rng_seed, manifests):
    missing, issues, evaluations, runs = [], [], {}, {}
    for arm in ARMS:
        runs[arm] = {}
        for train in train_seeds:
            run = Path("runs") / arm / f"seed_{train}"
            checkpoint = run / "training/final/model.safetensors"
            trained = (root / checkpoint).is_file()
            if not trained:
                missing.append(str(checkpoint))
            run_report = {"checkpoint": str(checkpoint), "checkpoint_present": trained, "evaluations": {}}
            runs[arm][str(train)] = run_report
            for gen in gen_seeds:
                path = run / "evaluation" / f"seed_{gen}"
                cell = {"path": str(path)}
                run_report["evaluations"][str(gen)] = cell
                absent = [name for name in FILES if not (root / path / name).is_file()]
                if absent:
                    missing.extend(str(path / name) for name in absent)
                    cell.update(status="missing", missing_files=absent)
                    continue
                try:
                    evaluation = read_evaluation(root / path, gen, root / checkpoint, run)
                except (OSError, ValueError, OverflowError, RuntimeError) as exc:
                    issues.append({"path": str(path), "message": str(exc)})
                    cell.update(status="invalid")
                    continue
                evaluations[arm, train, gen] = evaluation
                cell.update(status="valid", scores=evaluation.scores)

    coverage_ok = True
    parts = {"composition": CATEGORIES, "pexels": ("pexels",)}
    references = {}
    for name, categories in parts.items():
        manifest = manifests.get(name)
        if manifest is None:
            continue
        path = str(manifest)
        try:
            references[name] = (path, read_prompt_manifest(manifest, categories))
        except FileNotFoundError:
            missing.append(path)
            coverage_ok = False
        except (OSError, ValueError) as exc:
            issues.append({"path": path, "message": str(exc)})
            coverage_ok = False

    protocol_reference, protocol_path = None, None
    for (arm, train, gen), evaluation in evaluations.items():
        path = runs[arm][str(train)]["evaluations"][str(gen)]["path"]
        if protocol_reference is None:
            protocol_reference, protocol_path = evaluation.protocol, path
        for name, categories in parts.items():
            actual = {key: meta for key, meta in evaluation.prompts.items() if meta[0] in categories}
            if name not in manifests:
                references.setdefault(name, (path, actual))
            if name in references:
                source, expected = references[name]
                if difference := coverage_difference(expected, actual):
                    issues.append({"path": path, "message": f"prompt coverage vs {source}: {difference}"})
                    coverage_ok = False
        if evaluation.protocol != protocol_reference:
            keys = evaluation.protocol.keys() | protocol_reference.keys()
            changed = sorted(k for k in keys if k not in evaluation.protocol or k not in protocol_reference
                             or evaluation.protocol[k] != protocol_reference[k])
            issues.append({"path": path, "message": f"composition protocol vs {protocol_path}: {', '.join(changed)}"})
            coverage_ok = False

    ready = set()
    if coverage_ok:
        for arm in ARMS:
            for train in train_seeds:
                run = runs[arm][str(train)]
                if run["checkpoint_present"] and all((arm, train, gen) in evaluations for gen in gen_seeds):
                    run["mean_across_generation_seeds"] = mean_scores(
                        [evaluations[arm, train, gen].scores for gen in gen_seeds])
                    ready.add((arm, train))

    contrasts = {}
    for left, right in CONTRASTS:
        per_seed = {}
        for train in train_seeds:
            result = None
            if (left, train) in ready and (right, train) in ready:
                pairs = [(evaluations[left, train, gen], evaluations[right, train, gen]) for gen in gen_seeds]
                result = paired_bootstrap(pairs, reps, rng_seed)
            per_seed[str(train)] = result
        complete = all(result is not None for result in per_seed.values())
        contrasts[f"{left}-{right}"] = {
            "priority": "primary" if (left, right) == CONTRASTS[0] else "secondary",
            "per_training_seed": per_seed,
            "pooled_descriptive": mean_scores([delta_scores(r) for r in per_seed.values()]) if complete else None,
        }

    return {
        "root": str(root),
        "status": "invalid" if issues else "incomplete" if missing else "complete",
        "training_seeds": train_seeds, "generation_seeds": gen_seeds, "arms": ARMS,
        "metric_note": METRIC_NOTE, "method": METHOD,
        "bootstrap": {"replicates": reps, "seed": rng_seed},
        "progress": {
            "checkpoints_present": sum(run["checkpoint_present"] for arm in runs.values() for run in arm.values()),
            "checkpoints_expected": len(ARMS) * len(train_seeds),
            "evaluations_valid": len(evaluations),
            "evaluations_expected": len(ARMS) * len(train_seeds) * len(gen_seeds),
        },
        "coverage": {
            "consistent_across_valid_evaluations": coverage_ok if evaluations else None,
            "references": {name: source for name, (source, _) in references.items()},
            "prompt_manifests": {name: str(path) for name, path in manifests.items()},
            "prompt_counts": dict(Counter(category for _, prompts in references.values()
                                          for category, _ in prompts.values())),
            "composition_protocol": protocol_reference,
        },
        "missing_inputs": missing, "validation_issues": issues, "runs": runs, "contrasts": contrasts,
    }


def markdown(report):
    progress = report["progress"]
    lines = ["# EC-FLUX composition pilot", "", f"Input root `{report['root']}`.", "",
             f"**{report['status'].capitalize()}** · "
             f"{progress['checkpoints_present']}/{progress['checkpoints_expected']} final checkpoints · "
             f"{progress['evaluations_valid']}/{progress['evaluations_expected']} evaluations pass local checks · "
             f"{len(report['missing_inputs'])} missing inputs.", "",
             " · ".join(f"**{arm}** {label}" for arm, label in ARMS.items()), "",
             METRIC_NOTE, "", METHOD, ""]
    coverage = report["coverage"]
    for name in ("composition", "pexels"):
        if name in coverage["prompt_manifests"]:
            lines.append(f"{name.capitalize()} prompt inventory `{coverage['prompt_manifests'][name]}`.")
        else:
            lines.append(f"{name.capitalize()} coverage uses the first locally valid evaluation as its reference.")
    lines.append("")
    if coverage["consistent_across_valid_evaluations"] is False:
        lines += ["Contrasts are pending a consistent shared prompt set and composition protocol.", ""]
    if report["missing_inputs"] or report["validation_issues"]:
        lines += ["## Input progress", "", "| Arm | Training seed | Final checkpoint | Generation evaluations |",
                  "| --- | ---: | --- | --- |"]
        for arm, seeds in report["runs"].items():
            for seed, run in seeds.items():
                cells = []
                for gen, cell in run["evaluations"].items():
                    status = cell["status"]
                    if status == "missing":
                        status = "missing " + ", ".join(cell["missing_files"])
                    cells.append(f"{gen} {status}")
                checkpoint = "present" if run["checkpoint_present"] else "missing"
                lines.append(f"| {arm} | {seed} | {checkpoint} | {' / '.join(cells)} |")
        lines.append("")
        for path in coverage["prompt_manifests"].values():
            if path in report["missing_inputs"]:
                lines += [f"Missing prompt manifest `{path}`.", ""]
        for issue in report["validation_issues"]:
            lines.append(f"- `{issue['path']}` — {issue['message']}")
        lines.append("")

    def interval(result):
        low, high = result["ci95"]
        return f"{result['delta']:+.4f} [{low:+.4f}, {high:+.4f}]"

    lines += ["## Paired contrasts", "",
              "| Contrast | Training seed | ΔC [95%] | ΔH [95%] | ΔCounting | ΔPosition | ΔBinding | ΔMulti-object |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, contrast in report["contrasts"].items():
        label = f"**{name}** (primary)" if contrast["priority"] == "primary" else name
        for seed, result in contrast["per_training_seed"].items():
            if result is None:
                lines.append(f"| {label} | {seed} | pending | | | | | |")
                continue
            categories = " | ".join(f"{result['categories'][c]['delta']:+.4f}" for c in CATEGORIES)
            lines.append(f"| {label} | {seed} | {interval(result['C'])} | {interval(result['H'])} | {categories} |")
        if (pooled := contrast["pooled_descriptive"]) is not None:
            categories = " | ".join(f"{pooled['categories'][c]:+.4f}" for c in CATEGORIES)
            lines.append(f"| {label} | Pooled descriptive | {pooled['C']:+.4f} | {pooled['H']:+.4f} | {categories} |")
    return "\n".join(lines) + "\n"


def write_report(path, text):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="pilot output root containing runs/")
    parser.add_argument("--train-seeds", "--training-seeds", type=int, nargs=2, required=True)
    parser.add_argument("--gen-seeds", "--generation-seeds", type=int, nargs=2, required=True)
    parser.add_argument("--composition-prompts", type=Path, help="frozen Task 1 composition prompt JSONL")
    parser.add_argument("--pexels", type=Path, help="frozen Pexels holdout JSONL (auto-detects data/hps_holdout.jsonl)")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown", help="stdout format")
    parser.add_argument("--out", type=Path, help="also write summary.json and summary.md to this directory")
    args = parser.parse_args(argv)
    if any(len(set(seeds)) != 2 for seeds in (args.train_seeds, args.gen_seeds)):
        parser.error("each seed list must contain two distinct seeds")
    if args.bootstrap_reps < 2:
        parser.error("--bootstrap-reps must be at least 2")
    root = args.root.resolve()
    manifests = {}
    if args.composition_prompts is not None:
        manifests["composition"] = args.composition_prompts.resolve()
    default_pexels = root / "data/hps_holdout.jsonl"
    if args.pexels is not None:
        manifests["pexels"] = args.pexels.resolve()
    elif default_pexels.is_file():
        manifests["pexels"] = default_pexels.resolve()
    if args.out is not None:
        out = args.out.resolve()
        if out.is_relative_to(root / "runs") or out.is_relative_to((root / "runs").resolve()):
            parser.error("--out must be outside the run input tree")
        if set(manifests.values()) & {out / "summary.json", out / "summary.md"}:
            parser.error("--out would replace the prompt manifest")
    report = summarize(root, args.train_seeds, args.gen_seeds, args.bootstrap_reps,
                       args.bootstrap_seed, manifests)
    json_report = json.dumps(report, indent=2, allow_nan=False) + "\n"
    md_report = markdown(report)
    if args.out is not None:
        out.mkdir(parents=True, exist_ok=True)
        write_report(out / "summary.json", json_report)
        write_report(out / "summary.md", md_report)
    print(json_report if args.format == "json" else md_report, end="")
    return int(report["status"] == "invalid")


if __name__ == "__main__":
    raise SystemExit(main())
