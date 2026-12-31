"""Blind, stratified repeatability check on 20 percent of the structure observations."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .stage7_images import ROOT, OUT, read, write
else:
    from stage7_images import ROOT, OUT, read, write

FOLDER = OUT.parent / "repeat"


def draw():
    rng = random.Random(2026122816)
    groups = defaultdict(list)
    for row in read(OUT / "manifest.jsonl"):
        groups[row["model"], row["category"], row["difficulty"]].append(row)
    assert len(groups) == 24 and all(len(g) == 40 for g in groups.values())
    selected = [row for group in sorted(groups) for row in rng.sample(groups[group], 8)]
    rng.shuffle(selected)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    mapping = {}
    for k in range(2):
        target = FOLDER / f"set{k}"
        target.mkdir(parents=True, exist_ok=True)
        focus = []
        for page in range(6):
            sheet = Image.new("RGB", (2080, 2176), "#f6f6f6")
            pen = ImageDraw.Draw(sheet)
            for i in range(16):
                j = page * 16 + i
                row = selected[k * 96 + j]
                code = f"rep{k}-{j:03d}"
                mapping[code] = row["image_sha256"]
                focus.append(f"{code}\t{row['focus']}")
                x, y = i % 4 * 520, i // 4 * 544
                image = ROOT / row["image_path"]
                assert hashlib.sha256(image.read_bytes()).hexdigest() == row["image_sha256"]
                with Image.open(image) as img:
                    sheet.paste(img, (x+4, y+28))
                pen.text((x+5, y+3), code, font=font, fill="#162237")
            sheet.save(target / f"{page:02d}.png", compress_level=2)
        write(target / "focus.tsv", "\n".join(focus)+"\n")
    write(FOLDER / "mapping.json", json.dumps(mapping, indent=2))


def summarize():
    mapping = json.loads((FOLDER / "mapping.json").read_text())
    primary = {r["image_sha256"]: r for r in read(OUT.parent / "ai_review/observations.jsonl")}
    ratings = {}
    for path in sorted(FOLDER.glob("set*/ratings.tsv")):
        for line in path.read_text().splitlines():
            code, val, reason = line.split("\t")
            assert code not in ratings and val in ["0", "1", "2", "3", "NA"] and reason.strip()
            ratings[code] = val
    assert set(ratings) == set(mapping)
    results = {}
    for cat in ("all", "people", "objects", "scenes"):
        pairs = [(primary[sha]["ai_severity"], ratings[code]) for code, sha in mapping.items()
                 if cat == "all" or primary[sha]["category"] == cat]
        judged = [(int(x) >= 2, int(y) >= 2) for x, y in pairs if "NA" not in (x, y)]
        n = len(judged)
        p = sum(x for x, y in judged) / n
        q = sum(y for x, y in judged) / n
        observed = sum(x == y for x, y in judged) / n
        chance = p*q + (1-p)*(1-q)
        results[cat] = dict(n=len(pairs), both_judged=n, exact_including_NA=sum(x == y for x, y in pairs)/len(pairs),
                            both_NA=pairs.count(("NA", "NA")), first=p, repeat=q, agreement=observed,
                            kappa=(observed-chance)/(1-chance) if chance < 1 else None)
    write(FOLDER / "summary.json", json.dumps(results, indent=2))
    print(results)


def change(left, right):
    if "NA" in (left, right):
        return "na"
    before, after = int(left) >= 2, int(right) >= 2
    if before == after:
        return "unchanged"
    return "repair" if before else "new_failure"


def compare_rounds(plan, root=OUT.parent):
    """Count image-level agreement and transitions for exactly the same pairs in two rounds."""
    if __package__:
        from . import stage7_bridge_stats as bridge
    else:
        import stage7_bridge_stats as bridge
    if plan == "mixed":
        seeds, arms = (681, 682), ("vel_mix", "new_mix")
        first = ["candidate_review", "review_complement"]
    elif plan == "attention":
        seeds, arms = (685, 686), ("v4_mix", "a4_mix")
        first = ["review_replication"]
    else:
        raise ValueError(plan)
    second = [f"review_{plan}_repeat"]
    names = {f"{arm}_s{s}_800" for s in seeds for arm in arms}

    def load(folders):
        reports = [root / name / "report" for name in folders]
        ratings, sources = bridge.paired._load(reports, names)
        digests = {}
        for report, source in zip(reports, sources, strict=True):
            for r in read(report / "observations.jsonl"):
                if r["model"] in source["selected"]:
                    digests[r["model"], r["prompt_id"], r["seed"]] = r["image_sha256"]
        return ratings, digests

    old, first_hashes = load(first)
    new, second_hashes = load(second)
    if first_hashes != second_hashes or old.keys() != new.keys() or first_hashes.keys() != old.keys():
        raise ValueError("repeated observations must cover identical images")
    counts = Counter((bridge._binary(old[k]), bridge._binary(new[k])) for k in old)
    result = {"all": bridge._agreement(counts)}
    for seed in seeds:
        a, b = [f"{arm}_s{seed}_800" for arm in arms]
        transitions = Counter()
        for pid in bridge.paired.PROMPTS:
            for gen in bridge.paired.GENERATION_SEEDS:
                before = change(old[a, pid, gen], old[b, pid, gen])
                after = change(new[a, pid, gen], new[b, pid, gen])
                transitions[f"{before}_to_{after}"] += 1
        result[str(seed)] = dict(sorted(transitions.items()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["draw", "summarize", "mixed", "attention"])
    parser.add_argument("--out", type=Path, help="new JSON file for mixed or attention")
    args = parser.parse_args()
    if args.mode in ("draw", "summarize"):
        if args.out is not None:
            parser.error("--out requires mixed or attention")
        (draw if args.mode == "draw" else summarize)()
    else:
        if args.out is None:
            parser.error("specify a new file with --out")
        report = compare_rounds(args.mode)
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
