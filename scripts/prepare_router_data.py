"""Freeze the router split from pinned T2I-CompBench files (CPU only).

With no --frozen, reproduce the 20261221 shuffle and repair it. An original
prompts.jsonl supplies those slots directly. The new sampling_table.json
replays both inventories and latency indices without any random draws.
"""

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data/benchmarks/T2I-CompBench"
ORIGINAL = ROOT / "data/router_20261221"
V1 = ROOT / "outputs/router_20261225/data"
V2 = V1.with_name("data_v2")
OUTPUT = V1.with_name("data_v3")
CATEGORIES = ("color", "shape", "texture", "spatial", "non_spatial", "complex", "numeracy", "3d_spatial")
COMMIT = "4aa404212eb5d06e5adbcd9cee696c750d0d25a5"
SOURCE_SHA256 = "47ea3b436cee0a9c77315b359121f83c528616dc807d9b9f4fe81687d33382a7"
OLD_SHA256 = "69da871d8d12d3fe73ceacb807b9f478fe25e1db00f2aca84c3a919b7bedfa36"
V1_SHA256 = "52b11759f2f62e439f210ed4eb84dadb8215063c507442bbc3235526e04a16c6"
V2_SHA256 = "c9d54a0c3acb32ad5abf06972c0624d593ace7704355a9307b3c23d0f3453513"
INVENTORY_SHA256 = "5865599fc2ce88d9456c5f38f35716c5df1192c09745b8d1f8209bd25f305732"
V1_TABLE_SHA256 = "66759da69bdf1b4a987dd36dd20d0a5ff1c5907686d93fbc957b46735e96ce31"
V2_TABLE_SHA256 = "6e719a3b7fd804c23e763480e910669a33d00e73eb109e2da4d47c4285b5baa3"
LATENCY_SHA256 = "b0c66d9e884b65334b4c40aaaba3cc27494233f951a8603e1d04a6d98c9ac2d2"
DATASET_SEED = 42
LATENCY_SEED = 20261225
LATENCY_PER_CATEGORY = 12
PILOT = 10
PER_CATEGORY = 70


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def read_sources(root):
    sources, fingerprints = {}, {}
    for side, size in (("train", 700), ("val", 300)):
        for category in CATEGORIES:
            name = f"examples/dataset/{category}_{side}.txt"
            data = (root / name).read_bytes()
            fingerprints[name] = sha256(data)
            lines = [line.strip() for line in data.decode().splitlines()]
            if len(lines) != size or not all(lines):
                raise ValueError(f"{name}: expected {size} nonempty official lines")
            for idx, prompt in enumerate(lines):
                pid = f"{category}-{side}-{idx:04d}"
                sources[pid] = dict(prompt_id=pid, category=category, prompt=prompt, official_idx=idx)
    digest = sha256(json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode())
    if digest != SOURCE_SHA256:
        raise ValueError(f"source SHA256 mismatch for {COMMIT}: {digest}")
    return sources, fingerprints


def near_groups(sources, *, version=3):
    """Union matching signatures across ALL source rows, including unsampled bridges."""
    parent = {pid: pid for pid in sources}

    def root(pid):
        while parent[pid] != pid:
            parent[pid] = parent[parent[pid]]
            pid = parent[pid]
        return pid

    def join(left, right):
        a, b = root(left), root(right)
        parent[max(a, b)] = min(a, b)

    signatures, sequences = {}, {}
    for pid, row in sources.items():
        words = tuple(w for w in normalize(row["prompt"]).split() if w not in ("a", "an", "the"))
        join(pid, signatures.setdefault(("bag", *sorted(words)), pid))
        if version >= 3 and row.get("category") == "complex" and 6 <= len(words) < 8:
            for i in range(len(words)):
                key = ("complex", i, *words[:i], *words[i + 1:])
                join(pid, signatures.setdefault(key, pid))
        # Keep counterfactual bindings and inverse descriptions on the same side.
        text = " ".join(words)
        for family, pattern in (
            ("horizontal", r"on (?:right|left) of"),
            ("vertical", r"on (?:top|bottom) of"),
            ("adjacent", r"near|next to|on side of"),
            ("depth", r"behind|in front of|hidden by"),
        ):
            match = re.fullmatch(rf"(.+) (?:{pattern}) (.+)", text)
            if match:
                join(pid, signatures.setdefault((family, *sorted(match.groups())), pid))
        sequences[words] = pid

    for words, pid in sequences.items():
        if len(words) < 6:
            continue
        for i in range(len(words)):
            shorter = words[:i] + words[i + 1:]
            if shorter in sequences:
                join(pid, sequences[shorter])
            if len(words) >= 8:
                join(pid, signatures.setdefault(("substitute", i, *shorter), pid))
    if version >= 2:
        # Extend v1 components without renaming the matching official val group.
        on = {}
        for words, pid in sorted(sequences.items(), key=lambda item: "-val-" not in item[1]):
            key = " ".join(words).replace(" on top of ", " on ")
            parent[root(pid)] = root(on.setdefault(key, pid))
    return {pid: sha256(root(pid).encode())[:20] for pid in sources}


def layout(category):
    # Alternate the odd dev/calib slot to keep the global 70/15/15 ratio.
    dev = 10 + CATEGORIES.index(category) % 2
    return ["train"] * 49 + ["dev"] * dev + ["calib"] * (21 - dev) + ["test"] * 300


def shuffled_pools():
    rng = random.Random(DATASET_SEED)
    pools = {}
    for category in CATEGORIES:
        pool = [f"{category}-train-{idx:04d}" for idx in range(700)]
        rng.shuffle(pool)
        pools[category] = pool
    return pools


def from_indices(sources, indices, groups=None):
    rows = []
    for category in CATEGORIES:
        if len(indices[category]) != PER_CATEGORY:
            raise ValueError(f"{category}: wrong sampling table length")
        for slot, split in enumerate(layout(category)):
            if split == "test":
                pid = f"{category}-val-{slot - PER_CATEGORY:04d}"
            else:
                pid = f"{category}-train-{indices[category][slot]:04d}"
            row = sources[pid]
            gid = groups[pid] if groups else sha256(normalize(row["prompt"]).encode())[:20]
            rows.append(dict(prompt_id=pid, category=category, prompt=row["prompt"], split=split,
                             official_idx=row["official_idx"], group_id=gid, pilot=slot < PILOT))
    return rows


def original_sample(sources):
    """Replay the original shuffle BEFORE filtering, retaining its unused tail."""
    pools = shuffled_pools()
    used = {normalize(r["prompt"]) for pid, r in sources.items() if "-val-" in pid}
    indices = {}
    for category, pool in pools.items():
        indices[category] = []
        for pid in pool:
            key = normalize(sources[pid]["prompt"])
            if key not in used:
                indices[category].append(sources[pid]["official_idx"])
                used.add(key)
            if len(indices[category]) == PER_CATEGORY:
                break
    return from_indices(sources, indices), pools


def conflicts(rows, groups):
    members = defaultdict(list)
    for row in rows:
        members[groups[row["prompt_id"]]].append(row)
    return {gid: {r["prompt_id"]: r["split"] for r in group}
            for gid, group in members.items() if len({r["split"] for r in group}) > 1}


def repair(rows, pools, sources, groups):
    """Preserve slots and pilot flags. Only replace IDs blocked by official val."""
    ids = [row["prompt_id"] for row in rows]
    sizes = Counter(groups[pid] for pid in ids)
    blocked = {groups[r["prompt_id"]] for r in rows if r["split"] == "test"}
    reserved = set(sizes)
    tails = {cat: iter(pool) for cat, pool in pools.items()}
    owners = {}
    for i, row in enumerate(rows):
        if row["split"] == "test":
            continue
        gid = groups[ids[i]]
        category = row["category"]
        if gid in blocked:
            replacement = next((p for p in tails[category] if groups[p] not in reserved), None)
            if replacement is None:
                raise ValueError(f"{category}: insufficient isolated candidates")
            reserved.add(groups[replacement])
            ids[i] = replacement
            continue
        owner = owners.setdefault(gid, row["split"])
        if owner != row["split"]:
            # Co-locate the group via a same-category non-pilot singleton swap.
            j = next(j for j in reversed(range(i))
                     if rows[j]["category"] == category and rows[j]["split"] == owner
                     and not rows[j]["pilot"] and sizes[groups[ids[j]]] == 1)
            ids[i], ids[j] = ids[j], ids[i]
    return [dict(row, **sources[pid], group_id=groups[pid]) for row, pid in zip(rows, ids)]


def latency_sample(rows, indices=None):
    if indices is None:
        rng = random.Random(LATENCY_SEED)
        indices = {c: sorted(rng.sample(range(300), LATENCY_PER_CATEGORY)) for c in CATEGORIES}
    selected = []
    for category in CATEGORIES:
        test = [r for r in rows if r["category"] == category and r["split"] == "test"]
        selected.extend(test[i] for i in indices[category])
    return selected


def audit_rows(rows, sources, groups, *, legacy=False):
    """Check actual source lines and order independently of the stored group labels."""
    if len(rows) != len(CATEGORIES) * (PER_CATEGORY + 300):
        raise ValueError("wrong inventory length")
    seen = set()
    position = 0
    for category in CATEGORIES:
        for slot, split in enumerate(layout(category)):
            row = rows[position]
            position += 1
            if not isinstance(row, dict) or row.get("category") != category or row.get("split") != split:
                raise ValueError(f"{category} slot {slot}: category or split mismatch")
            idx = row.get("official_idx")
            side = "val" if split == "test" else "train"
            if type(idx) is not int or (split == "test" and idx != slot - PER_CATEGORY):
                raise ValueError(f"{category} slot {slot}: official_idx or val order mismatch")
            pid = f"{category}-{side}-{idx:04d}"
            if pid in seen or pid not in sources or row.get("prompt_id") != pid:
                raise ValueError(f"{pid}: duplicate or invalid prompt_id / source index")
            seen.add(pid)
            if row.get("prompt") != sources[pid]["prompt"]:
                raise ValueError(f"{pid}: prompt differs from source line")
            if row.get("pilot") is not (slot < PILOT):
                raise ValueError(f"{pid}: invalid pilot flag")
            gid = sha256(normalize(row["prompt"]).encode())[:20] if legacy else groups[pid]
            if row.get("group_id") != gid:
                raise ValueError(f"{pid}: group_id mismatch")
    exact = {pid: normalize(sources[pid]["prompt"]) for pid in seen}
    if conflicts(rows, exact):
        raise ValueError("normalized text crosses splits")
    overlaps = conflicts(rows, groups)
    if overlaps and not legacy:
        raise ValueError(f"{len(overlaps)} near-duplicate groups cross splits")
    return overlaps


def publish(out, files, *, check=False):
    if any(out.resolve().is_relative_to(p.resolve()) for p in (ORIGINAL, V1, V2)):
        raise ValueError("refusing to write into a protected inventory")
    for name, data in files.items():
        path = out / name
        if check and not path.is_file():
            raise ValueError(f"missing file {path}")
        if path.is_symlink() or (path.exists() and path.read_bytes() != data):
            raise ValueError(f"refusing to overwrite {path}")
    if check:
        return
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = out / name
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(data)


def load_samples(sources, groups, frozen):
    """Repair V1 directly so a disallowed V2 replacement cannot shift later slots."""
    v1_groups = near_groups(sources, version=1)
    old = previous = rows = None
    if frozen is not None:
        data = frozen.read_bytes()
        digest = sha256(data)
        if frozen.suffix == ".json":
            table = json.loads(data)
            old = from_indices(sources, table["original"])
            slot = "repaired" if digest == V1_TABLE_SHA256 else "v1"
            previous = from_indices(sources, table[slot], v1_groups)
            if digest not in (V1_TABLE_SHA256, V2_TABLE_SHA256):
                rows = from_indices(sources, table["repaired"], groups)
                return old, previous, rows, latency_sample(rows, table["latency"])
        elif digest == OLD_SHA256:
            old = [json.loads(line) for line in data.splitlines()]
        elif digest == V1_SHA256:
            previous = [json.loads(line) for line in data.splitlines()]
        elif digest == INVENTORY_SHA256:
            rows = [json.loads(line) for line in data.splitlines()]
        elif digest != V2_SHA256:
            raise ValueError(f"{frozen}: unrecognized inventory SHA256")
    if old is None:
        old, pools = original_sample(sources)
    else:
        pools = shuffled_pools()
    if previous is None:
        previous = repair(old, pools, sources, v1_groups)
    if rows is None:
        rows = repair(previous, pools, sources, groups)
    return old, previous, rows, latency_sample(rows)


def isolation_report(sources, groups, old, previous, rows):
    old_conflicts = audit_rows(old, sources, groups, legacy=True)
    new_conflicts = audit_rows(rows, sources, groups)
    val = {pid for pid in sources if "-val-" in pid}
    train = [pid for pid in sources if pid not in val]
    val_text = {sources[pid]["prompt"] for pid in val}
    val_keys = {normalize(text) for text in val_text}
    val_groups = {groups[pid] for pid in val}
    new_ids = {r["prompt_id"] for r in rows}
    changed = [dict(old=a["prompt_id"], new=b["prompt_id"], split=a["split"], pilot=a["pilot"],
                    reason="swap" if a["prompt_id"] in new_ids else "val_overlap")
               for a, b in zip(old, rows) if a["prompt_id"] != b["prompt_id"]]
    return {
        "source_train_raw_overlap": [p for p in train if sources[p]["prompt"] in val_text],
        "source_train_normalized_overlap": [p for p in train if normalize(sources[p]["prompt"]) in val_keys],
        "source_train_excluded_including_near": sum(groups[p] in val_groups for p in train),
        "original_cross_split_groups": old_conflicts,
        "original_groups_touching_test": sum("test" in v.values() for v in old_conflicts.values()),
        "slot_changes": changed,
        "replacements": sum(item["reason"] == "val_overlap" for item in changed),
        "pilot_replacements": sum(item["pilot"] for item in changed),
        "official_indices_verified": len(rows),
        "official_val_order_verified": True,
        "normalized_cross_split_groups": 0,
        "near_cross_split_groups": new_conflicts,
        "v1_cross_split_groups": conflicts(previous, groups),
        "v1_changes": [{"line": i, "old": a["prompt_id"], "new": b["prompt_id"], "split": b["split"]}
                       for i, (a, b) in enumerate(zip(previous, rows), 1) if a["prompt_id"] != b["prompt_id"]],
        "v1_group_id_only": [b["prompt_id"] for a, b in zip(previous, rows)
                             if a["prompt_id"] == b["prompt_id"] and a["group_id"] != b["group_id"]],
    }


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode()


def prepare(benchmark=BENCHMARK, out=OUTPUT, frozen=None, *, check=False):
    sources, fingerprints = read_sources(benchmark)
    groups = near_groups(sources)
    old, previous, rows, latency = load_samples(sources, groups, frozen)
    audit = isolation_report(sources, groups, old, previous, rows)
    for name, sample, expected in (("original", old, OLD_SHA256), ("v1", previous, V1_SHA256),
                                   ("inventory", rows, INVENTORY_SHA256), ("latency", latency, LATENCY_SHA256)):
        if sha256(jsonl(sample)) != expected:
            raise ValueError(f"{name} SHA256 mismatch")
    table = {name: {cat: [r["official_idx"] for r in sample
                          if r["category"] == cat and (name == "latency" or r["split"] != "test")]
                    for cat in CATEGORIES}
             for name, sample in (("original", old), ("v1", previous), ("repaired", rows), ("latency", latency))}
    if frozen and frozen.suffix == ".json":
        data = frozen.read_bytes()
        if sha256(data) not in (V1_TABLE_SHA256, V2_TABLE_SHA256) and data != json_bytes(table):
            raise ValueError("sampling table differs from canonical indices")
    files = {"prompts.jsonl": jsonl(rows), "latency_prompts.jsonl": jsonl(latency),
             "sampling_table.json": json_bytes(table), "isolation_audit.json": json_bytes(audit)}
    manifest = {
        "benchmark_commit": COMMIT, "source_sha256": fingerprints, "source_map_sha256": SOURCE_SHA256,
        "original_inventory_sha256": OLD_SHA256, "v1_inventory_sha256": V1_SHA256,
        "version": 3, "inventory_sha256": INVENTORY_SHA256,
        "dataset_seed": DATASET_SEED, "generation_seeds": [701, 702, 703, 704],
        "categories": CATEGORIES, "per_category": PER_CATEGORY, "pilot_per_category": PILOT,
        "split_counts": Counter(r["split"] for r in rows),
        "test_excluded": audit["source_train_excluded_including_near"],
        "official_idx": "Zero-based line in category_train.txt or, for test, category_val.txt.",
        "group_rule": [
            "NFKC, casefold, punctuation/whitespace to spaces, remove a/an/the.",
            "Same token multiset, or unordered arguments for the same spatial family "
            "(horizontal, vertical, adjacent, depth).",
            "One token insertion/deletion with >=5 tokens remaining, or one substitution at length >=8.",
            "Transitive closure over all train and val lines. V1 IDs hash the smallest prompt_id "
            "in each component (SHA256, first 20 hex digits).",
            "V2 also equates 'on top of' and 'on', retaining the matching val group ID.",
            "V3 lowers the one-substitution minimum to 6 tokens for complex pairs only. "
            "Repair affected V1 slots in the original shuffle order.",
        ],
        "latency_seed": LATENCY_SEED, "latency_per_category": LATENCY_PER_CATEGORY,
        "latency_sha256": LATENCY_SHA256,
        "latency_rule": "Independent Python Random.sample per category in listed order, sorted by official_idx.",
        "sampling_table_sha256": sha256(files["sampling_table.json"]),
        "isolation_audit_sha256": sha256(files["isolation_audit.json"]),
    }
    files["split_manifest.json"] = json_bytes(manifest)
    publish(out, files, check=check)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, default=BENCHMARK)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--frozen", "--frozen-prompts", type=Path, help="prompts.jsonl or sampling_table.json")
    parser.add_argument("--check", action="store_true", help="compare every output byte without writing")
    args = parser.parse_args(argv)
    try:
        audit = prepare(args.benchmark_root, args.out, args.frozen, check=args.check)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{args.out}/prompts.jsonl SHA256 {INVENTORY_SHA256}")
    print(f"Cross-split groups {len(audit['original_cross_split_groups'])} -> 0, "
          f"replaced {audit['replacements']}, including {audit['pilot_replacements']} pilot prompts. "
          f"V1 changes: {audit['v1_changes']}")


if __name__ == "__main__":
    main()
