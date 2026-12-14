"""Freeze training and held-out composition prompts for the synthetic pilot."""

import argparse
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
from itertools import combinations, permutations, zip_longest
import json
from pathlib import Path
import pickletools
from zipfile import ZipFile


CATEGORIES = ("counting", "position", "attribute_binding", "multi_object")
TRAIN_PER_CATEGORY = 250
EVAL_PER_CATEGORY = 64
EVAL_SMALL_PER_CATEGORY = 32
SEEDS = {"train": 2026121101, "eval": 2026121102, "image": 2026121103}

TEACHER = Path("outputs/teacher_align_20261207")
TASK1 = Path("outputs/task1_20261204")
GENEVAL = Path("data/benchmarks/geneval/prompts")
GENEVAL_PREFIX = "a photo of "
UNIDET = Path("data/benchmarks/T2I-CompBench/UniDet_eval/dataset/detection_features.pt")
# The evaluator in task1_composition.py accepts this alias for the detector label.
LABEL_ALIASES = {"wild bird": "bird"}

ANIMALS = ("bird", "cat", "dog", "horse", "sheep", "elephant", "zebra", "giraffe",
           "rabbit", "squirrel", "deer", "goat", "pig", "kangaroo", "camel", "penguin",
           "swan", "duck", "chicken")
VEHICLES = ("bicycle", "car", "motorcycle", "bus", "truck", "skateboard", "ambulance",
            "van", "taxi", "airplane", "helicopter")
FURNISHINGS = ("chair", "clock", "bench", "lamp", "pillow", "book", "candle", "vase")
GEAR = ("backpack", "suitcase", "umbrella", "helmet", "camera", "flashlight", "lantern",
        "handbag", "guitar", "drum", "microphone", "volleyball", "basketball", "frisbee")
KITCHEN = ("bottle", "bowl", "cup", "kettle", "toaster", "spoon", "fork", "plate", "blender")
PRODUCE = ("apple", "banana", "orange", "carrot", "broccoli", "strawberry", "pear",
           "pineapple", "peach", "lemon", "tomato", "cucumber", "cabbage", "potato",
           "watermelon", "avocado", "mango", "cherry", "radish", "onion", "garlic",
           "lettuce", "pumpkin")
OBJECT_POOLS = (ANIMALS, VEHICLES, FURNISHINGS, GEAR, KITCHEN, PRODUCE)
COLOR_POOLS = (VEHICLES, FURNISHINGS, GEAR, KITCHEN)
CONFUSABLE_PAIRS = {frozenset(pair) for pair in (("car", "taxi"), ("car", "van"),
                                               ("van", "ambulance"), ("truck", "ambulance"),
                                               ("bowl", "cup"), ("basketball", "volleyball"))}

COLORS = ("red", "blue", "green", "yellow", "orange", "purple")
NUMBERS = {2: "two", 3: "three", 4: "four"}
SINGULARS = {"broccoli": "head of broccoli", "lettuce": "head of lettuce", "garlic": "bulb of garlic"}
PLURALS = {"sheep": "sheep", "deer": "deer", "bus": "buses",
           "bench": "benches", "strawberry": "strawberries", "cherry": "cherries",
           "peach": "peaches", "tomato": "tomatoes", "potato": "potatoes",
           "radish": "radishes", "lettuce": "heads of lettuce", "garlic": "bulbs of garlic",
           "broccoli": "heads of broccoli"}
DIRECTIONS = {"left of": "to the left of", "right of": "to the right of",
              "above": "above", "below": "below"}
REVERSED_DIRECTIONS = {"right of": "left of", "below": "above"}

TEMPLATES = {
    "train": {
        "counting": (
            "Take a clear photograph showing exactly {number} {plural}, each fully visible.",
            "Frame exactly {number} {plural} in a single image with room to see each one.",
            "Show exactly {number} {plural} in a well-lit photograph, with each one easy to count.",
            "Compose a photograph of exactly {number} {plural} with space between them.",
        ),
        "position": (
            "Compose a photograph with {a} {direction} {b}. Keep both subjects in view.",
            "In a single image, show {a} clearly {direction} {b}.",
        ),
        "attribute_binding": (
            "Compose a photograph that shows {a} together with {b}.",
            "Show {a} and {b} together in a well-lit image.",
        ),
        "multi_object": (
            "Compose one photograph that shows {a}, {b}, and {c} together.",
            "Include {a}, {b}, and {c} in the same image, keeping all three in full view.",
        ),
    },
    "eval": {
        "counting": (
            "Exactly {number} {plural} are visible in the frame of this photograph.",
            "The photograph shows exactly {number} {plural}. Each is separately visible.",
        ),
        "position": (
            "Both subjects are fully visible in the photograph, with {a} {direction} {b}.",
            "The arrangement in this photograph places {a} {direction} {b}.",
        ),
        "attribute_binding": (
            "Both colors are easy to see in the photograph featuring {a} and {b}.",
            "The frame contains {a} and {b}, with both colors visible.",
        ),
        "multi_object": (
            "The photograph keeps three subjects in view: {a}, {b}, and {c}.",
            "All three subjects are visible within the frame: {a}, {b}, and {c}.",
        ),
    },
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def seeded_hash(seed, *values):
    return digest(compact([seed, *values]).encode("utf-8"))


def normalized(text):
    return " ".join(text.casefold().split())


def canonical_label(label):
    label = normalized(label)
    return LABEL_ALIASES.get(label, label)


def semantic_signature(row):
    objects = sorted((canonical_label(label), count) for label, count in row["objects"].items())
    colors = sorted((canonical_label(label), normalized(color)) for label, color in row.get("colors", {}).items())
    relation = None
    if row.get("relation"):
        subject, direction, reference = row["relation"]
        direction = normalized(direction)
        if direction in REVERSED_DIRECTIONS:
            subject, reference = reference, subject
            direction = REVERSED_DIRECTIONS[direction]
        if direction not in DIRECTIONS:
            raise ValueError(f"Unknown position direction {direction!r}")
        relation = [canonical_label(subject), direction, canonical_label(reference)]
    return compact({"objects": objects, "colors": colors, "relation": relation})


def group_signatures(row):
    objects = sorted((canonical_label(label), count) for label, count in row["objects"].items())
    if len(objects) == 1:
        label, count = objects[0]
        return (compact(["count", label, count]),)
    # Every pair in a triple belongs to the same split as that triple.
    return tuple(compact(["pair", a, b]) for (a, _), (b, _) in combinations(objects, 2))


def read_source(repo, path, hashes, expected=None):
    data = (repo / path).read_bytes()
    hashes[path.as_posix()] = digest(data)
    if expected is not None and hashes[path.as_posix()] != expected:
        raise ValueError(f"Archived checksum mismatch for {path}")
    return data


def jsonl(data):
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


def detector_labels(data):
    # Inspect the string-list opcodes in the local torch archive without loading tensors.
    with ZipFile(BytesIO(data)) as archive:
        payload = archive.read("archive/data.pkl")
    ops = ((op.name, value) for op, value, _ in pickletools.genops(payload)
           if op.name not in {"BINPUT", "LONG_BINPUT", "MEMOIZE"})
    if [next(ops, None) for _ in range(6)] != [
        ("PROTO", 2), ("EMPTY_DICT", None), ("MARK", None), ("BINUNICODE", "labels"),
        ("EMPTY_LIST", None), ("MARK", None),
    ]:
        raise ValueError("Unexpected UniDet label archive header")
    labels = []
    for opcode, label in ops:
        if opcode == "APPENDS":
            break
        if opcode != "BINUNICODE":
            raise ValueError("Unexpected value in UniDet label list")
        labels.append(label)
    if len(labels) != 722 or next(ops, None) != ("BINUNICODE", "features"):
        raise ValueError("Unexpected UniDet label archive layout")
    return labels


def geneval_scene(row):
    included = row["include"]
    scene = {"objects": {}, "colors": {}}
    for obj in included:
        label = obj["class"]
        scene["objects"][label] = obj["count"]
        if "color" in obj:
            scene["colors"][label] = obj["color"]
        if "position" in obj:
            direction, reference = obj["position"]
            scene["relation"] = [label, direction, included[reference]["class"]]
    return scene


def comparison_index(texts, scenes):
    return {
        "prompts": {normalized(text) for text in texts},
        "semantic_signatures": {semantic_signature(row) for row in scenes},
        "group_signatures": {group for row in scenes for group in group_signatures(row)},
    }


def load_references(repo):
    hashes = {}
    teacher_manifest = json.loads(read_source(repo, TEACHER / "data_manifest.json", hashes))["files"]
    calibration = TASK1 / "composition_calibration"
    task1_manifest = json.loads(read_source(repo, calibration / "manifest.json", hashes))["files"]
    selection, confirmation = [
        jsonl(read_source(repo, TEACHER / "data" / name, hashes, teacher_manifest[name]))
        for name in ("composition_selection.jsonl", "composition_confirmation.jsonl")
    ]
    old_scenes = selection + confirmation
    old_scenes.extend(row for name in ("selection.jsonl", "confirmation.jsonl")
                      for row in jsonl(read_source(repo, calibration / name, hashes, task1_manifest[name])))
    old_texts = [row["prompt"] for row in old_scenes]
    for name in ("selection.jsonl", "confirmation.jsonl"):
        old_texts.extend(row["caption"] for row in
                         jsonl(read_source(repo, TEACHER / "data" / name, hashes, teacher_manifest[name])))
        old_texts.extend(row["caption"] for row in
                         jsonl(read_source(repo, TASK1 / "prepared_verified" / name, hashes)))

    benchmark_rows = jsonl(read_source(repo, GENEVAL / "evaluation_metadata.jsonl", hashes))
    native_prompts = read_source(repo, GENEVAL / "generation_prompts.txt", hashes).decode("utf-8").splitlines()
    read_source(repo, GENEVAL / "create_prompts.py", hashes)
    if (not native_prompts or native_prompts != [row["prompt"] for row in benchmark_rows]
            or any(not normalized(text).startswith(GENEVAL_PREFIX) for text in native_prompts)):
        raise ValueError("Local GenEval text, metadata, or template prefix differs from the expected format")
    indexes = {
        "historical": comparison_index(old_texts, old_scenes),
        "geneval": comparison_index(native_prompts, [geneval_scene(row) for row in benchmark_rows]),
    }
    known = {canonical_label(label) for row in selection for label in row["objects"]}
    labels = detector_labels(read_source(repo, UNIDET, hashes))
    vocabulary = {label for pool in OBJECT_POOLS for label in pool}
    missing = vocabulary - {canonical_label(label) for label in labels}
    if missing or not known <= vocabulary:
        raise ValueError(f"Vocabulary mismatch. Missing from UniDet: {sorted(missing)}. "
                         f"Missing from pilot: {sorted(known - vocabulary)}.")
    return indexes, hashes, known


def combinations_in(pools, size):
    for pool in pools:
        for labels in combinations(pool, size):
            if all(frozenset(pair) not in CONFUSABLE_PAIRS for pair in combinations(labels, 2)):
                yield labels


def candidate_scenes():
    return {
        "counting": [{"objects": {label: count}} for pool in OBJECT_POOLS for label in pool
                     for count in NUMBERS],
        "position": [{"objects": {a: 1, b: 1}, "relation": [a, direction, b]}
                     for a, b in combinations_in(OBJECT_POOLS, 2) for direction in DIRECTIONS],
        "attribute_binding": [{"objects": {a: 1, b: 1}, "colors": {a: color_a, b: color_b}}
                              for a, b in combinations_in(COLOR_POOLS, 2)
                              for color_a, color_b in permutations(COLORS, 2)],
        "multi_object": [{"objects": dict.fromkeys(labels, 1)}
                         for labels in combinations_in(OBJECT_POOLS, 3)],
    }


def with_article(text):
    return f"{'an' if text[0] in 'aeiou' else 'a'} {text}"


def render(row, category, template):
    if category == "counting":
        (label, count), = row["objects"].items()
        return template.format(number=NUMBERS[count], plural=PLURALS.get(label, label + "s"))
    if category == "position":
        a, direction, b = row["relation"]
        return template.format(a=with_article(SINGULARS.get(a, a)), direction=DIRECTIONS[direction],
                               b=with_article(SINGULARS.get(b, b)))
    colors = row.get("colors", {})
    subjects = []
    for label in row["objects"]:
        noun = SINGULARS.get(label, label)
        subjects.append(with_article(f"{colors[label]} {noun}" if label in colors else noun))
    return template.format(**dict(zip("abc", subjects)))


def stratum(row):
    if row["category"] == "counting":
        return next(iter(row["objects"].values()))
    if row["category"] == "position":
        return row["relation"][1]
    return "all"


def order_scenes(rows, seed):
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        strata[stratum(row)][tuple(row["group_signatures"])].append(row)
    ordered = []
    for _, groups in sorted(strata.items()):
        batches = [sorted(groups[key], key=lambda row: seeded_hash(seed, row["semantic_signature"]))
                   for key in sorted(groups, key=lambda key: seeded_hash(seed, key))]
        ordered.append([row for batch in zip_longest(*batches) for row in batch if row is not None])
    return [row for batch in zip_longest(*ordered) for row in batch if row is not None]


def make_split(scenes, indexes, split, per_category, heldout_groups=()):
    prior, benchmark = indexes["historical"], indexes["geneval"]
    excluded_text = prior["prompts"] | benchmark["prompts"]
    excluded_semantics = benchmark["semantic_signatures"]
    excluded_groups = set(heldout_groups) | benchmark["group_signatures"]
    if split == "eval":
        excluded_semantics = excluded_semantics | prior["semantic_signatures"]
        excluded_groups.update(prior["group_signatures"])

    seed = SEEDS[split]
    output = []
    for category in CATEGORIES:
        candidates = []
        for scene in scenes[category]:
            signature = semantic_signature(scene)
            groups = group_signatures(scene)
            if signature not in excluded_semantics and not excluded_groups.intersection(groups):
                candidates.append(dict(scene, category=category, semantic_signature=signature,
                                       group_signatures=groups))
        ordered = order_scenes(candidates, seed)
        templates = TEMPLATES[split][category]
        selected = []
        # Exhaust distinct scenes before reusing one with another training template.
        # Evaluation uses a single wording per semantic signature at both sizes.
        for variant in range(len(templates) if split == "train" else 1):
            for scene in ordered:
                start = int(seeded_hash(seed, "template", scene["semantic_signature"])[:8], 16)
                template_index = (start + variant) % len(templates)
                prompt = render(scene, category, templates[template_index])
                text_key = normalized(prompt)
                if text_key in excluded_text or text_key.startswith(GENEVAL_PREFIX):
                    continue
                index = len(selected) + 1
                row_id = f"composition-pilot-{split}-{category}-{index:03d}"
                selected.append(dict(scene, id=row_id, prompt=prompt, template_index=template_index,
                                     seed=int(seeded_hash(SEEDS["image"], row_id)[:8], 16)))
                excluded_text.add(text_key)
                if len(selected) == per_category:
                    break
            if len(selected) == per_category:
                break
        if len(selected) != per_category:
            raise ValueError(f"{split}/{category} has {len(selected)} prompts, needs {per_category}")
        output.extend(selected)
    return output


def overlaps(rows, index):
    return {
        "exact_normalized_prompts": sum(normalized(row["prompt"]) in index["prompts"] for row in rows),
        "semantic_signatures": sum(row["semantic_signature"] in index["semantic_signatures"] for row in rows),
        "group_signatures": sum(not index["group_signatures"].isdisjoint(row["group_signatures"]) for row in rows),
    }


def describe(rows, historical_labels):
    by_category = {category: [row for row in rows if row["category"] == category] for category in CATEGORIES}
    return {
        category: {"count": len(group),
                   "unique_semantics": len({row["semantic_signature"] for row in group}),
                   "unique_groups": len({key for row in group for key in row["group_signatures"]}),
                   "labels": sorted({label for row in group for label in row["objects"]}),
                   "prompts_with_historical_labels": sum(bool(historical_labels.intersection(row["objects"]))
                                                        for row in group),
                   "strata": dict(Counter(str(stratum(row)) for row in group))}
        for category, group in by_category.items()
    }


def build_manifests(repo):
    indexes, sources, historical_labels = load_references(repo)
    scenes = candidate_scenes()
    eval_large = make_split(scenes, indexes, "eval", EVAL_PER_CATEGORY)
    eval_small = [row for start in range(0, len(eval_large), EVAL_PER_CATEGORY)
                  for row in eval_large[start:start + EVAL_SMALL_PER_CATEGORY]]
    eval_index = comparison_index([row["prompt"] for row in eval_large], eval_large)
    train = make_split(scenes, indexes, "train", TRAIN_PER_CATEGORY, eval_index["group_signatures"])
    combined = train + eval_large
    for field in ("id", "seed"):
        if len({row[field] for row in combined}) != len(combined):
            raise ValueError(f"Duplicate {field} across training and evaluation")
    cross_split = overlaps(train, eval_index)
    if any(cross_split.values()) or len(eval_index["semantic_signatures"]) != len(eval_large):
        raise ValueError("Evaluation semantic uniqueness or split isolation failed")

    splits = {"train.jsonl": train, "eval.jsonl": eval_small, "eval_256.jsonl": eval_large}
    audit = {name: {source: overlaps(rows, index) for source, index in indexes.items()}
             for name, rows in splits.items()}
    for name, comparisons in audit.items():
        historical = comparisons["historical"]
        if (any(comparisons["geneval"].values()) or historical["exact_normalized_prompts"]
                or (name != "train.jsonl" and any(historical.values()))):
            raise ValueError(f"Reference overlap in {name}: {comparisons}")

    payloads = {name: "".join(compact(row) + "\n" for row in rows).encode("utf-8")
                for name, rows in splits.items()}
    manifest = {
        "schema_version": 1,
        "files": {name: digest(data) for name, data in payloads.items()},
        "counts": {name: len(rows) for name, rows in splits.items()},
        "categories": {name: describe(rows, historical_labels) for name, rows in splits.items()},
        "seeds": SEEDS,
        "templates": TEMPLATES,
        "historical_selection_labels": sorted(historical_labels),
        "sources_sha256": sources,
        "builder_sha256": digest(Path(__file__).read_bytes()),
        "overlap": {"train_vs_eval_256": cross_split, "references": audit},
        "reference_index_sizes": {name: {key: len(values) for key, values in index.items()}
                                  for name, index in indexes.items()},
        "protocol": {
            "evaluation": "eval.jsonl contains the first 32 rows of every category in eval_256.jsonl.",
            "teacher_competition": "Sample 32 rows per category from train.jsonl using stable IDs.",
            "semantic_signature": "Sorted label counts and object-color bindings plus position normalized to left of or above.",
            "group_signatures": "Single-label scenes share an object/count group. Each unordered pair, including pairs inside triples, shares a group across direction, color, and category.",
            "historical_scope": "Structured composition selection and confirmation are checked from Teacher Align and Task 1. Pexels selection and confirmation captions receive normalized-text checks only.",
            "geneval_scope": "Compared against local published generation text and evaluation metadata. Pilot templates avoid the native 'a photo of' prefix. Scene comparison uses included labels, exact target counts, bound colors, and position references.",
            "geneval_limits": "The audit covers the frozen classic GenEval release. Shared labels, count values, colors, and position primitives remain possible, as do semantic relationships outside the structured metadata.",
            "proxy": "Compatible with the Task 1 UniDet and BLIP-VQA composition proxy and target_only_v2 counting. Label membership checks vocabulary coverage. Empirical detector and VQA accuracy require image evaluation.",
            "image_seed": "A reproducible per-prompt default derived from the image seed namespace and stable ID.",
        },
    }
    payloads["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return payloads, manifest["counts"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True,
                        help="repository containing the archived experiments and local benchmark data")
    parser.add_argument("--out", type=Path, required=True, help="new directory for prompt manifests")
    args = parser.parse_args()
    payloads, counts = build_manifests(args.repo_root)
    args.out.mkdir(parents=True)
    created = []
    try:
        for name, data in payloads.items():
            path = args.out / name
            with path.open("xb") as stream:
                created.append(path)
                stream.write(data)
    except BaseException:
        for path in created:
            path.unlink()
        args.out.rmdir()
        raise
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
