"""Freeze the CPU-side OCAT prompt inventory, held-outs and paired training index."""

import argparse
from collections import Counter, defaultdict
import hashlib
from heapq import nsmallest
from itertools import combinations, permutations
import json
import os
from pathlib import Path
import random
import re
from tempfile import NamedTemporaryFile

from composition_pilot_candidates import DRAW_SEEDS, TEACHERS
import prepare_composition_pilot as pilot_builder


STEPS, BATCH, MICRO = 800, 64, 4
TOTAL = STEPS * BATCH
SYNTHETIC = TOTAL // 5
HPS_COUNT = 200
EVAL_PER_CATEGORY = 64
MIN_VERIFIED = {"position": 24, "attribute_binding": 16}
INVERSE_DIRECTION = {"left of": "right of", "right of": "left of", "above": "below", "below": "above"}
SEEDS = {"eval": 2026121121, "image": 2026121122, "hps": 2026121123, "mix": 2026121124}

PAIR_PROMPTS = "prompts/paired_prompts.jsonl"
NEW_PROMPTS = "prompts/new_candidate_prompts.jsonl"
EVAL_PROMPTS = "prompts/eval_256.jsonl"
HPS = "data/hps_holdout.jsonl"
PREPARED = "prompts/manifest.json"
PAIR_SELECTIONS = "data/pair_selections.jsonl"
TRAIN = "data/train.jsonl"
MIX = "data/training_mix.json"
PAIR_COVERAGE = "data/pair_coverage.json"

# Concrete labels registered by UniDet. Preserve the pilot's counts of two, three and four.
COUNTING_LABELS = (
    "bagel", "balloon", "barrel", "basket", "beaker", "bow tie", "broom", "calculator", "cello", "coin",
    "croissant", "cymbal", "flute", "flowerpot", "hammer", "ladder", "marker", "medal", "mop", "muffin",
    "paint brush", "pancake", "pomelo", "pretzel", "ruler", "saxophone", "screwdriver", "stapler",
    "stool", "sunflower", "tennis ball", "traffic cone", "trumpet", "violin", "waffle", "wrench",
)
COUNTING_PLURALS = {"paint brush": "paint brushes", "wrench": "wrenches"}
# Small objects that plausibly appear together in each setting, including across the original pools.
EVAL_POOLS = {
    "workshop": ("barrel", "broom", "electric drill", "flashlight", "hammer", "marker", "mop", "paint brush",
                 "ruler", "screwdriver", "stool", "wrench"),
    "kitchen": ("apple", "blender", "bowl", "frying pan", "kettle", "pitcher", "plate", "serving tray",
                "spoon", "toaster", "wok"),
    "picnic": ("bagel", "balloon", "bottle", "croissant", "frisbee", "pear",
               "picnic basket", "pretzel", "sandwich", "towel", "umbrella"),
    "music": ("accordion", "cello", "cymbal", "drum", "flute", "guitar", "microphone", "saxophone",
              "trombone", "trumpet", "violin"),
    "sports": ("backpack", "baseball bat", "baseball glove", "basketball", "golf ball", "golf club",
               "helmet", "skateboard", "tennis ball", "tennis racket", "volleyball", "bottle"),
    "desk": ("book", "calculator", "camera", "envelope", "folder", "globe", "laptop", "marker",
             "pencil case", "ruler", "stapler"),
}
EVAL_COLOR_POOLS = {
    "workshop": ("barrel", "broom", "electric drill", "flashlight", "marker", "mop", "paint brush", "ruler",
                 "stool", "screwdriver"),
    "kitchen": ("blender", "bowl", "kettle", "pitcher", "plate", "serving tray", "toaster"),
    "picnic": ("balloon", "bottle", "frisbee", "picnic basket", "towel", "umbrella"),
    "sports": ("backpack", "baseball glove", "basketball", "helmet", "skateboard", "tennis racket",
               "volleyball"),
    "desk": ("book", "calculator", "envelope", "folder", "globe", "marker", "pencil case", "ruler",
              "stapler"),
    "wardrobe": ("belt", "boot", "bow tie", "bracelet", "jacket", "scarf", "shirt", "skirt", "sock", "sun hat"),
    "travel": ("camera", "handbag", "parachute", "suitcase", "tent", "umbrella"),
}
EVAL_CONFUSABLE = pilot_builder.CONFUSABLE_PAIRS | {
    frozenset(pair) for pair in (("cello", "violin"), ("trombone", "trumpet"), ("croissant", "pretzel"),
                                ("golf ball", "tennis ball"), ("broom", "mop"), ("frying pan", "wok"),
                                ("plate", "serving tray"))
}


def encode_rows(rows):
    return "".join(pilot_builder.compact(row) + "\n" for row in rows).encode("utf-8")


def file_sha(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def checked_bytes(path, expected):
    contents = path.read_bytes()
    if pilot_builder.digest(contents) != expected:
        raise ValueError(f"Frozen checksum mismatch: {path}")
    return contents


def publish(root, payloads, manifest_path, manifest):
    # The manifest is the commit marker. An interrupted run can resume with identical data files.
    manifest = dict(manifest, schema_version=1,
                    files={name: pilot_builder.digest(data) for name, data in payloads.items()})
    outputs = {**payloads, manifest_path: (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()}
    for name, data in outputs.items():
        path = root / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"Frozen output differs: {path}")
    for name, data in outputs.items():
        path = root / name
        if path.exists():
            if path.read_bytes() != data:
                raise ValueError(f"Frozen output differs: {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    if path.read_bytes() != data:
                        raise ValueError(f"Frozen output differs: {path}") from None
            finally:
                temporary.unlink()
    return manifest


def freeze_prompt(scene, category, prompt, identity, template_index):
    return dict(scene, category=category, prompt=prompt, id=identity, template_index=template_index,
                seed=int(pilot_builder.seeded_hash(SEEDS["image"], identity)[:8], 16),
                semantic_signature=pilot_builder.semantic_signature(scene),
                group_signatures=pilot_builder.group_signatures(scene))


def swap_colors(row):
    a, b = sorted(row["objects"])
    return {"objects": row["objects"], "colors": {a: row["colors"][b], b: row["colors"][a]}}


def render_reversed_colors(row, scene):
    # Swap the bindings in the actual archived wording, preserving template and object order.
    text = row["prompt"]
    replacements = {}
    for label, new_color in scene["colors"].items():
        noun = pilot_builder.SINGULARS.get(label, label)
        old_phrase = pilot_builder.with_article(f"{row['colors'][label]} {noun}")
        if text.count(old_phrase) != 1:
            raise ValueError(f"Cannot swap the frozen color wording for {row['id']}")
        replacements[old_phrase] = pilot_builder.with_article(f"{new_color} {noun}")
    return re.sub("|".join(map(re.escape, replacements)), lambda match: replacements[match[0]], text)


def pair_inventory(train):
    positions = {tuple(row["relation"]): row for row in train if row["category"] == "position"}
    color_groups = defaultdict(list)
    for row in train:
        if row["category"] == "attribute_binding":
            (group,) = pilot_builder.group_signatures(row)
            color_groups[group].append(row)

    pairs, new_prompts = [], []

    def add_pair(first, second, second_source="round1"):
        category = first["category"]
        pairs.append({"source_pair_id": f"ocat-{category}-{len(pairs) + 1:03d}", "category": category,
                      "group_signature": pilot_builder.group_signatures(first)[0],
                      "members": [{"source": "round1", "prompt": first},
                                  {"source": second_source, "prompt": second}]})

    for (a, direction, b), row in sorted(positions.items()):
        opposite = positions[a, INVERSE_DIRECTION[direction], b]
        if row["id"] < opposite["id"]:
            add_pair(row, opposite)
    for _, members in sorted(color_groups.items()):
        members.sort(key=lambda row: row["id"])
        by_signature = {row["semantic_signature"]: row for row in members}
        for first in members:
            second = by_signature.get(pilot_builder.semantic_signature(swap_colors(first)))
            if second is not None:
                add_pair(first, second)
                break
        else:
            first = members[0]
            scene = swap_colors(first)
            identity = f"ocat-reversal-{first['id']}"
            second = freeze_prompt(scene, first["category"], render_reversed_colors(first, scene),
                                   identity, first["template_index"])
            add_pair(first, second, "reversal")
            new_prompts.append(second)

    counts = dict(Counter(pair["category"] for pair in pairs))
    if counts != {"position": 125, "attribute_binding": 125} or len(new_prompts) != 120:
        raise ValueError(f"Round-1 intervention inventory differs from the frozen design: {counts}, "
                         f"{len(new_prompts)} missing color swaps")
    return pairs, new_prompts


def extended_scenes(category):
    if category == "counting":
        for label in COUNTING_LABELS:
            for count in pilot_builder.NUMBERS:
                yield {"objects": {label: count}}
        return
    pools = EVAL_COLOR_POOLS if category == "attribute_binding" else EVAL_POOLS
    for pool in pools.values():
        for labels in combinations(sorted(pool), 3 if category == "multi_object" else 2):
            if any(frozenset(pair) in EVAL_CONFUSABLE for pair in combinations(labels, 2)):
                continue
            objects = dict.fromkeys(labels, 1)
            if category == "position":
                for direction in pilot_builder.DIRECTIONS:
                    yield {"objects": objects, "relation": [labels[0], direction, labels[1]]}
            elif category == "attribute_binding":
                for colors in permutations(pilot_builder.COLORS, 2):
                    yield {"objects": objects, "colors": dict(zip(labels, colors))}
            else:
                yield {"objects": objects}


def fresh_eval(repo, indexes, historical_labels, used_ids, used_seeds):
    vocabulary = set(COUNTING_LABELS)
    for pool in (*EVAL_POOLS.values(), *EVAL_COLOR_POOLS.values()):
        vocabulary.update(pool)
    registered = {pilot_builder.canonical_label(label) for label in
                  pilot_builder.detector_labels((repo / pilot_builder.UNIDET).read_bytes())}
    if vocabulary - registered:
        raise ValueError(f"Unregistered labels in the OCAT evaluation pools: {sorted(vocabulary - registered)}")

    original = pilot_builder.candidate_scenes()
    excluded = {key: set().union(*(index[key] for index in indexes.values()))
                for key in ("prompts", "semantic_signatures", "group_signatures")}
    eligible_counts, selected = {}, {}
    # Triples consume three label pairs each. Reserve those groups before selecting two-object scenes.
    for category in ("counting", "multi_object", "position", "attribute_binding"):
        eligible_counts[category] = {}
        by_signature = {}
        for source, scenes in (("pilot_recipe", original[category]), ("extension", extended_scenes(category))):
            eligible = {}
            for scene in scenes:
                signature = pilot_builder.semantic_signature(scene)
                groups = pilot_builder.group_signatures(scene)
                if signature not in excluded["semantic_signatures"] and excluded["group_signatures"].isdisjoint(groups):
                    eligible[signature] = dict(scene, category=category, semantic_signature=signature,
                                               group_signatures=groups, scene_source=source)
            eligible_counts[category][source] = {"scenes": len(eligible), "groups": len({
                tuple(row["group_signatures"]) for row in eligible.values()})}
            for signature, row in eligible.items():
                by_signature.setdefault(signature, row)

        rows, direction_counts = [], Counter()
        for row in pilot_builder.order_scenes(list(by_signature.values()), SEEDS["eval"]):
            if not excluded["group_signatures"].isdisjoint(row["group_signatures"]):
                continue
            if category == "position" and direction_counts[row["relation"][1]] >= EVAL_PER_CATEGORY // 4:
                continue
            templates = pilot_builder.TEMPLATES["eval"][category]
            template_index = int(pilot_builder.seeded_hash(SEEDS["eval"], row["semantic_signature"])[:8], 16) % len(templates)
            template = templates[template_index]
            label = next(iter(row["objects"]))
            if category == "counting" and label in COUNTING_PLURALS:
                prompt = template.format(number=pilot_builder.NUMBERS[row["objects"][label]],
                                         plural=COUNTING_PLURALS[label])
            else:
                prompt = pilot_builder.render(row, category, template)
            text = pilot_builder.normalized(prompt)
            if text in excluded["prompts"] or text.startswith(pilot_builder.GENEVAL_PREFIX):
                continue
            identity = f"composition-ocat-eval-{category}-{len(rows) + 1:03d}"
            rows.append(freeze_prompt(row, category, prompt, identity, template_index))
            if category == "position":
                direction_counts[row["relation"][1]] += 1
            excluded["prompts"].add(text)
            excluded["group_signatures"].update(row["group_signatures"])
            if len(rows) == EVAL_PER_CATEGORY:
                break
        if len(rows) != EVAL_PER_CATEGORY:
            raise ValueError(f"Fresh evaluation has {len(rows)}/{EVAL_PER_CATEGORY} groups for {category}; "
                             f"eligible scene counts: {eligible_counts[category]}")
        selected[category] = rows
    rows = [row for category in pilot_builder.CATEGORIES for row in selected[category]]
    audit = {name: pilot_builder.overlaps(rows, index) for name, index in indexes.items()}
    if (any(any(counts.values()) for counts in audit.values())
            or len(used_ids | {row["id"] for row in rows}) != len(used_ids) + len(rows)
            or len(used_seeds | {row["seed"] for row in rows}) != len(used_seeds) + len(rows)):
        raise ValueError("Fresh evaluation failed the overlap, ID or seed audit")
    return rows, {"overlap": audit, "eligible": eligible_counts,
                  "categories": pilot_builder.describe(rows, historical_labels),
                  "scene_sources": {cat: dict(Counter(row["scene_source"] for row in selected[cat]))
                                    for cat in pilot_builder.CATEGORIES},
                  "extension": {"counting_labels": COUNTING_LABELS, "counting_plurals": COUNTING_PLURALS,
                                "object_pools": EVAL_POOLS, "color_pools": EVAL_COLOR_POOLS,
                                "confusable_pairs_excluded": sorted(sorted(pair) for pair in EVAL_CONFUSABLE),
                                "all_labels_verified_in_unidet": True}}


def prior_pexels(pilot):
    paths = ("data/train_A.jsonl", "data/hps_holdout.jsonl")
    data = {name: (pilot / name).read_bytes() for name in paths}
    base, heldout = (pilot_builder.jsonl(data[name]) for name in paths)
    if len(base) != TOTAL or len(heldout) != HPS_COUNT:
        raise ValueError("Unexpected sizes for the frozen round-1 Pexels indices")
    if len({row["image_sha256"] for row in base + heldout}) != TOTAL + HPS_COUNT:
        raise ValueError("Round-1 Pexels training and holdout images must be distinct")
    return base, heldout, {name: pilot_builder.digest(contents) for name, contents in data.items()}


def fresh_hps(source, prior):
    blocked_sha = {row["image_sha256"] for row in prior}
    blocked_caption = {pilot_builder.normalized(row["caption"]) for row in prior}
    seen_sha, seen_caption = set(), set()
    source_sha, stats = hashlib.sha256(), Counter()

    def eligible_rows():
        with source.open("rb") as stream:
            for line in stream:
                source_sha.update(line)
                row = json.loads(line)
                sha, caption = row["image_sha256"], pilot_builder.normalized(row["caption"])
                stats["source_rows"] += 1
                if sha in blocked_sha or caption in blocked_caption:
                    stats["excluded_prior_sha"] += sha in blocked_sha
                    stats["excluded_prior_caption"] += caption in blocked_caption
                    continue
                if not caption or sha in seen_sha or caption in seen_caption:
                    stats["excluded_empty_or_duplicate"] += 1
                    continue
                stats["eligible"] += 1
                seen_sha.add(sha)
                seen_caption.add(caption)
                yield row

    selected = nsmallest(HPS_COUNT, eligible_rows(), key=lambda row: pilot_builder.seeded_hash(SEEDS["hps"], row["image_sha256"]))
    if len(selected) != HPS_COUNT:
        raise ValueError(f"Only {len(selected)} disjoint Pexels HPS rows found")
    heldout = []
    for row in selected:
        image = (source.parent / row["image"]).resolve()
        if file_sha(image) != row["image_sha256"]:
            raise ValueError(f"Pexels HPS image checksum mismatch: {image}")
        heldout.append({"image": str(image), "caption": row["caption"], "image_sha256": row["image_sha256"]})
    return heldout, {"source_sha256": source_sha.hexdigest(), "selection": dict(stats),
                     "overlap_with_round1_A_or_hps": {"image_sha256": 0, "normalized_caption": 0}}


def compare_index(rows):
    return pilot_builder.comparison_index([row["prompt"] for row in rows], rows)


def round1_train(pilot, manifest):
    name = "train.jsonl"
    path = pilot / "prompts" / name
    train = pilot_builder.jsonl(checked_bytes(path, manifest["files"][name]))
    if (Counter(row["category"] for row in train) != dict.fromkeys(pilot_builder.CATEGORIES, 250)
            or len({row["id"] for row in train}) != len(train)):
        raise ValueError(f"Unexpected frozen training inventory: {path}")
    return train


def prepare(repo, pilot, out):
    round1 = json.loads((pilot / "prompts/manifest.json").read_bytes())
    train = round1_train(pilot, round1)
    holdout, holdout_full = (pilot_builder.jsonl(checked_bytes(pilot / "prompts" / name, round1["files"][name]))
                             for name in ("eval.jsonl", "eval_256.jsonl"))
    frozen_full = {row["id"]: row for row in holdout_full}
    if (Counter(row["category"] for row in holdout_full) != dict.fromkeys(pilot_builder.CATEGORIES, 64)
            or Counter(row["category"] for row in holdout) != dict.fromkeys(pilot_builder.CATEGORIES, 32)
            or any(frozen_full.get(row["id"]) != row for row in holdout)):
        raise ValueError("Round-1 holdout files do not match the frozen 128/256 protocol")
    pairs, reversals = pair_inventory(train)
    references, reference_hashes, historical_labels = pilot_builder.load_references(repo)
    indexes = {**references, "round1_train": compare_index(train), "round1_eval": compare_index(holdout + holdout_full),
               "reversals": compare_index(reversals)}
    all_prompts = train + holdout_full + reversals
    for key in ("id", "seed"):
        if len({row[key] for row in all_prompts}) != len(all_prompts):
            raise ValueError(f"Round-1 and reversal prompts share {key}")
    evaluation, eval_stats = fresh_eval(repo, indexes, historical_labels,
                                        {row["id"] for row in all_prompts}, {row["seed"] for row in all_prompts})
    base, previous_hps, pexels_hashes = prior_pexels(pilot)
    heldout, hps_stats = fresh_hps(repo / "data/pexels_aes/index_train.jsonl", base + previous_hps)

    payloads = {PAIR_PROMPTS: encode_rows(pairs), NEW_PROMPTS: encode_rows(reversals),
                EVAL_PROMPTS: encode_rows(evaluation), HPS: encode_rows(heldout)}
    pair_stats = {}
    for category in MIN_VERIFIED:
        group = [pair for pair in pairs if pair["category"] == category]
        pair_stats[category] = {"pairs": len(group), "distinct_label_groups": len({p["group_signature"] for p in group}),
                                "member_sources": dict(Counter(m["source"] for p in group for m in p["members"]))}
    return publish(out, payloads, PREPARED, {
        "phase": "prepare", "counts": {PAIR_PROMPTS: len(pairs), NEW_PROMPTS: len(reversals),
                                       EVAL_PROMPTS: len(evaluation), HPS: len(heldout)},
        "pair_inventory": pair_stats, "evaluation": eval_stats, "hps": hps_stats, "seeds": SEEDS,
        "candidate_draw_seeds": DRAW_SEEDS,
        "round1_sha256": {"prompts/manifest.json": file_sha(pilot / "prompts/manifest.json"), **pexels_hashes,
                          **{f"prompts/{name}": sha for name, sha in round1["files"].items()}},
        "references_sha256": reference_hashes,
        "builder_sha256": {"ocat": file_sha(Path(__file__)), "pilot": file_sha(Path(pilot_builder.__file__))},
    })


def candidate_pool(directory, prompts, prompt_sha, teacher):
    metadata = json.loads((directory / "candidate_protocol.json").read_bytes())
    expected = {"model": teacher, "prompt_sha256": prompt_sha, "draw_seeds": list(DRAW_SEEDS),
                "resolution": 512, "steps": 20, "cfg": 4.0}
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Unexpected candidate-generation protocol: {directory}")

    index_path = directory / "candidates.jsonl"
    index_data = index_path.read_bytes()
    candidates = pilot_builder.jsonl(index_data)
    scores_path = directory / "scores.json"
    scores_data = scores_path.read_bytes()
    scores = json.loads(scores_data)
    provenance = scores["provenance"]
    if (provenance["image_index_sha256"] != pilot_builder.digest(index_data)
            or provenance["counting_policy"] != "target_only_v2" or scores.get("probe", False)):
        raise ValueError(f"Scores do not match the frozen candidate index and scoring policy: {directory}")

    by_id = {row["id"]: row for row in scores["results"]}
    if (len(by_id) != len(scores["results"]) or len(by_id) != len(candidates)
            or by_id.keys() != {row["id"] for row in candidates}):
        raise ValueError(f"Candidate and score IDs do not match one-to-one: {directory}")

    original = {row["id"]: row for row in prompts}
    draws = {identity: {} for identity in original}
    score_prompts = hashlib.sha256()
    for row in candidates:
        parent, draw, key = row["prompt_id"], row["draw"], row["id"]
        prompt = original[parent]
        score = by_id[key]
        if (type(draw) is not int or not 0 <= draw < len(DRAW_SEEDS) or draw in draws[parent]
                or key != f"{parent}-d{draw}" or row["seed"] != DRAW_SEEDS[draw]
                or row["prompt"] != prompt["prompt"] or row["category"] != prompt["category"]
                or score["category"] != prompt["category"] or type(score["correct"]) is not bool):
            raise ValueError(f"Candidate metadata or score mismatch: {index_path}, {key}")
        draws[parent][draw] = dict(row, correct=score["correct"])
        line = json.dumps(dict(prompt, id=key), sort_keys=True) + "\n"
        score_prompts.update(line.encode("utf-8"))
    if any(len(group) != len(DRAW_SEEDS) for group in draws.values()):
        raise ValueError(f"Expected four draws per prompt: {directory}")
    if provenance["prompt_sha256"] != score_prompts.hexdigest():
        raise ValueError(f"Scores do not match the candidate prompt metadata: {directory}")

    report = {"protocol": metadata, "index_sha256": pilot_builder.digest(index_data),
              "scores_sha256": pilot_builder.digest(scores_data), "scoring_provenance": provenance,
              "prompts": len(prompts), "candidates": len(candidates),
              "accepted_candidates": sum(row["correct"] for row in by_id.values())}
    return draws, report


def select_pairs(inventory, pools):
    selections, counts = [], {category: Counter(dict.fromkeys((
        "total_pairs", "round1_only_pairs", "new_reversal_pairs", "candidate_images", "accepted_candidate_images",
        "neither_accepted", "one_side_accepted", "both_accepted", "same_draw", "different_draw"), 0))
        for category in MIN_VERIFIED}
    for pair in inventory:
        stats = counts[pair["category"]]
        stats["total_pairs"] += 1
        stats["new_reversal_pairs" if pair["members"][1]["source"] == "reversal" else "round1_only_pairs"] += 1
        stats["candidate_images"] += len(DRAW_SEEDS) * 2
        members, accepted = [], []
        for member in pair["members"]:
            source, prompt = member["source"], member["prompt"]
            draws = pools[source][prompt["id"]]
            passing = {index: draws[index] for index in sorted(draws) if draws[index]["correct"]}
            members.append({"source": source, "prompt_id": prompt["id"], "caption": prompt["prompt"],
                            "accepted_draws": list(passing), "selected": None})
            accepted.append(passing)
            stats["accepted_candidate_images"] += len(passing)

        common = accepted[0].keys() & accepted[1].keys()
        if common:
            status = "same_draw"
            chosen = [min(common)] * 2
        elif all(accepted):
            status = "different_draw"
            chosen = [min(draws) for draws in accepted]
        else:
            status = "one_side_accepted" if any(accepted) else "neither_accepted"
            chosen = []
        stats[status] += 1
        if chosen:
            stats["both_accepted"] += 1
            for member, draws, draw in zip(members, accepted, chosen):
                image = Path(draws[draw]["image"]).resolve()
                sha = file_sha(image)
                if draws[draw].get("image_sha256", sha) != sha:
                    raise ValueError(f"Candidate image checksum mismatch: {image}")
                member["selected"] = {"candidate_id": draws[draw]["id"], "draw": draw, "seed": DRAW_SEEDS[draw],
                                      "image": str(image), "image_sha256": sha}
            if members[0]["selected"]["image_sha256"] == members[1]["selected"]["image_sha256"]:
                raise ValueError(f"Both sides of {pair['source_pair_id']} use identical image content")

        selections.append({"source_pair_id": pair["source_pair_id"], "category": pair["category"],
                           "group_signature": pair["group_signature"], "status": status, "members": members})
    return selections, counts


def training_rows(base, selections):
    synth_micros = SYNTHETIC // MICRO
    rng = random.Random(SEEDS["mix"])
    by_category = {category: [pair for pair in selections if pair["category"] == category and
                              pair["status"] in ("same_draw", "different_draw")] for category in MIN_VERIFIED}
    schedules = {}
    for category, pairs in by_category.items():
        if not pairs:
            raise ValueError(f"No verified pairs to schedule for {category}")
        schedule = []
        while len(schedule) < synth_micros:
            schedule.extend(rng.sample(pairs, len(pairs)))
        schedules[category] = iter(schedule)

    training, exposures, match_exposures = [], Counter(), Counter()
    real = iter(base)
    occurrence = 0
    for micro in range(TOTAL // MICRO):
        if micro % 5 != 4:
            training.extend(next(real) for _ in range(MICRO))
            continue
        # Each synthetic micro has one pair per intervention, with varied ordering.
        for category in rng.sample(list(MIN_VERIFIED), 2):
            source = next(schedules[category])
            occurrence += 1
            exposures[source["source_pair_id"]] += 1
            match_exposures[source["status"]] += 1
            for member in source["members"]:
                selected = member["selected"]
                training.append({"image": selected["image"], "caption": member["caption"],
                                 "image_sha256": selected["image_sha256"], "category": category,
                                 "pair_id": f"ocat-pair-{occurrence:05d}", "source_pair_id": source["source_pair_id"],
                                 "synthetic_id": selected["candidate_id"]})
    return training, {"rows": len(training), "micros": TOTAL // MICRO, "synthetic_rows": SYNTHETIC,
                      "synthetic_micros": synth_micros, "pexels_rows": TOTAL - SYNTHETIC,
                      "pexels_micros": (TOTAL - SYNTHETIC) // MICRO, "pair_occurrences": occurrence,
                      "synthetic_rows_by_category": dict.fromkeys(MIN_VERIFIED, synth_micros * 2),
                      "pair_occurrences_by_draw_match": dict(match_exposures),
                      "pair_occurrences_by_source": dict(exposures),
                      "steps": STEPS, "global_batch_size": BATCH, "micro_batch_size": MICRO}


def assemble(pilot, out):
    # Reuse the driver's audited gate, also when this CLI is invoked directly.
    from run_composition_ocat import frozen_gate

    if not all((pilot / name).is_file() for name in ("summary.json", "audit.json")):
        raise ValueError("Round-1 C−B gate is pending; assembly requires the completed summary and audit")
    gate = frozen_gate(pilot)
    if not gate["passed"]:
        raise ValueError("Round-1 C−B gate failed; OCAT assembly is unavailable")

    manifest_data = (out / PREPARED).read_bytes()
    prepared = json.loads(manifest_data)
    payloads = {name: checked_bytes(out / name, prepared["files"][name])
                for name in (PAIR_PROMPTS, NEW_PROMPTS, EVAL_PROMPTS, HPS)}
    for name, sha in prepared["round1_sha256"].items():
        checked_bytes(pilot / name, sha)
    round1 = json.loads((pilot / "prompts/manifest.json").read_bytes())
    train = round1_train(pilot, round1)
    inventory = pilot_builder.jsonl(payloads[PAIR_PROMPTS])
    new_prompts = pilot_builder.jsonl(payloads[NEW_PROMPTS])
    pexels = pilot_builder.jsonl(payloads[HPS])
    base, prior_hps, _ = prior_pexels(pilot)
    prior = base + prior_hps
    for field, normalize in (("image_sha256", str), ("caption", pilot_builder.normalized)):
        if {normalize(row[field]) for row in pexels} & {normalize(row[field]) for row in prior}:
            raise ValueError(f"Fresh Pexels HPS overlaps round 1 on {field}")
    for row in pexels:
        if file_sha(Path(row["image"])) != row["image_sha256"]:
            raise ValueError(f"Frozen Pexels HPS image checksum mismatch: {row['image']}")

    teacher_selection = (pilot / "teacher_selection.json").read_bytes()
    teacher = json.loads(teacher_selection)["teacher"]
    if teacher not in TEACHERS:
        raise ValueError(f"Unknown round-1 teacher: {teacher}")
    pools, reports = {}, {}
    pools["round1"], reports["round1"] = candidate_pool(pilot / "teachers/full" / teacher, train,
                                                       round1["files"]["train.jsonl"], teacher)
    pools["reversal"], reports["reversal"] = candidate_pool(out / "teachers/reversals", new_prompts,
                                                           prepared["files"][NEW_PROMPTS], teacher)
    scorer_rules = [{key: value for key, value in report["scoring_provenance"].items()
                     if key not in ("prompt_sha256", "image_index_sha256")} for report in reports.values()]
    if scorer_rules[0] != scorer_rules[1]:
        raise ValueError("Round-1 and reversal scores used different evaluation protocols")
    for field in ("pipeline", "transformer"):
        if reports["round1"]["protocol"][field] != reports["reversal"]["protocol"][field]:
            raise ValueError(f"Round-1 and reversal candidates used a different teacher {field}")

    selections, coverage = select_pairs(inventory, pools)
    minima_met = all(coverage[cat]["both_accepted"] >= count for cat, count in MIN_VERIFIED.items())
    selection_data = {PAIR_SELECTIONS: encode_rows(selections)}
    coverage_report = publish(out, selection_data, PAIR_COVERAGE, {
        "phase": "assemble", "minimum_verified_pairs": MIN_VERIFIED, "minimums_met": minima_met,
        "teacher": teacher, "teacher_selection_sha256": pilot_builder.digest(teacher_selection),
        "candidate_pools": reports, "pair_coverage": coverage, "round1_gate": gate,
        "prepared_manifest_sha256": pilot_builder.digest(manifest_data),
        "verified_label_groups": {cat: len({pair["group_signature"] for pair in selections
                                            if pair["category"] == cat and pair["status"] in ("same_draw", "different_draw")})
                                  for cat in MIN_VERIFIED},
    })
    if not minima_met:
        verified = {cat: counts["both_accepted"] for cat, counts in coverage.items()}
        raise ValueError(f"Verified intervention pairs fell below minimums: {verified}; need {MIN_VERIFIED}. "
                         f"Coverage: {out / PAIR_COVERAGE}")

    for row in base[:TOTAL - SYNTHETIC]:
        if not Path(row["image"]).is_file():
            raise FileNotFoundError(f"Missing frozen round-1 Pexels image: {row['image']}")
    training, schedule = training_rows(base, selections)
    if {row["image_sha256"] for row in training} & {row["image_sha256"] for row in pexels}:
        raise ValueError("Fresh Pexels HPS and training share image content")
    return publish(out, {TRAIN: encode_rows(training)}, MIX, {
        **coverage_report, "schedule": schedule, "pair_coverage_sha256": file_sha(out / PAIR_COVERAGE),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True, help="Frozen round-1 output directory")
    parser.add_argument("--out", type=Path, required=True, help="Round-2 output directory")
    parser.add_argument("--phase", choices=("prepare", "assemble"), required=True)
    args = parser.parse_args()
    repo, pilot, out = args.repo_root.resolve(), args.pilot.resolve(), args.out.resolve()
    if out == repo or out.is_relative_to(pilot):
        parser.error("--out must be separate from the repository root and the round-1 output directory")
    try:
        if args.phase == "prepare":
            result = prepare(repo, pilot, out)
            print(json.dumps(result["counts"], sort_keys=True))
        else:
            result = assemble(pilot, out)
            print(json.dumps({"training_index": TRAIN, "coverage": PAIR_COVERAGE, "mix": MIX,
                              "rows": result["schedule"]["rows"]}, sort_keys=True))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
