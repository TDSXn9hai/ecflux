"""Separate exploratory AI inspection sheets. Never used as human ratings."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

from stage7_images import OUT, ROOT, read, write

STUDY = OUT.parent / "ai_review"


def build():
    records = read(OUT / "manifest.jsonl")
    assert len(records) == 960
    STUDY.mkdir(exist_ok=True)
    rng = random.Random(913205)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    keys = {}
    for category in ("people", "objects", "scenes"):
        pool = [row for row in records if row["category"] == category]
        assert len(pool) == 320
        rng.shuffle(pool)
        for k in range(2):
            name = f"{category}{k}"
            directory = STUDY / name
            directory.mkdir(exist_ok=True)
            focus = []
            for page in range(10):
                sheet = Image.new("RGB", (4 * 520, 4 * 544), "#f6f6f6")
                pen = ImageDraw.Draw(sheet)
                for tile in range(16):
                    idx = page * 16 + tile
                    row = pool[k * 160 + idx]
                    code = f"{name}-{idx:03}"
                    keys[code] = row
                    x, y = 520 * (tile % 4), 544 * (tile // 4)
                    image_path = ROOT / row["image_path"]
                    assert hashlib.sha256(image_path.read_bytes()).hexdigest() == row["image_sha256"]
                    with Image.open(image_path) as image:
                        sheet.paste(image, (x+4, y+28))
                    pen.text((x+5, y+3), code, font=font, fill="#162237")
                    focus.append(f"{code}\t{row['focus']}")
                sheet.save(directory / f"{page:02d}.png", compress_level=2)
            write(directory / "focus.tsv", "\n".join(focus) + "\n")
    write(STUDY / "key.json", json.dumps(keys, ensure_ascii=False, indent=2))


def summarize():
    import numpy as np
    keys = json.loads((STUDY / "key.json").read_text())
    ratings = {}
    for path in sorted(STUDY.glob("*/ratings.tsv")):
        for line in path.read_text().splitlines():
            if not line:
                continue
            code, val, reason = line.split("\t")
            assert code.startswith(path.parent.name + "-") and code in keys and code not in ratings, code
            assert val in ("0", "1", "2", "3", "NA") and reason.strip(), code
            ratings[code] = (val, reason)
    missing = keys.keys() - ratings.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} reviews, e.g. {sorted(missing)[:5]}")
    rows = [dict(keys[code], code=code, ai_severity=val, reason=reason, human=False)
            for code, (val, reason) in ratings.items()]
    write(STUDY / "observations.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    by_key = {(r["prompt_id"], r["seed"], r["model"]): r["ai_severity"] for r in rows}
    groups = {cat: sorted({r["prompt_id"] for r in rows if r["category"] == cat})
              for cat in ("people", "objects", "scenes")}
    rng = np.random.default_rng(83011)
    out = {}
    for category in [*groups, "overall"]:
        ids = groups[category] if category != "overall" else sum(groups.values(), [])
        indices = np.hstack([rng.integers(a, a+40, size=(10000, 40)) for a in range(0, len(ids), 40)])
        block = out[category] = {}
        for model in ("base", "pruned", "full", "cloud"):
            counts = Counter(by_key[i, s, model] for i in ids for s in (812, 813))
            n = sum(counts.values())
            severe = counts["2"] + counts["3"]
            block[model] = dict(counts=counts, n=n, severe=severe, judged=n-counts["NA"],
                                rate=severe/(n-counts["NA"]) if n > counts["NA"] else None,
                                lower=severe/n, upper=(severe+counts["NA"])/n)
        for a, b in (("base", "pruned"), ("base", "full"), ("pruned", "full"), ("full", "cloud")):
            pairs = np.zeros((len(ids), 3), dtype=int)
            for j, i in enumerate(ids):
                for s in (812, 813):
                    left, right = by_key[i, s, a], by_key[i, s, b]
                    if "NA" not in (left, right):
                        x, y = int(left) >= 2, int(right) >= 2
                        pairs[j] += [1, int(x and not y), int(y and not x)]
            n, fixed, added = map(int, pairs.sum(0))
            sample = pairs[indices].sum(1)
            sample = sample[sample[:, 0] > 0]
            interval = np.quantile((sample[:, 2]-sample[:, 1])/sample[:, 0], [.025, .975]).tolist() if n else None
            block[f"{a}_to_{b}"] = dict(n=n, fixed=fixed, added=added,
                                         delta=(added-fixed)/n if n else None, ci95=interval)
    write(STUDY / "summary.json", json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["build", "summary"])
    (build if p.parse_args().action == "build" else summarize)()
