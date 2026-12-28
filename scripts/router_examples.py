"""Render one preselected edge/cloud pair per category from a frozen router run."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

SEED = 701
SIDES = ("edge", "cloud")
NAMES = {"color": "Color", "shape": "Shape", "texture": "Texture", "spatial": "2D spatial",
         "non_spatial": "Non-spatial", "complex": "Complex", "numeracy": "Numeracy",
         "3d_spatial": "3D spatial"}
IDENTITY = ("prompt_id", "category", "prompt", "split")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def select(root, split):
    """Freeze membership in file order before opening any score or generation output."""
    data = root / "data_v3"
    manifest = json.loads((data / "split_manifest.json").read_bytes())
    inventory = (data / "prompts.jsonl").read_bytes()
    require(sha(inventory) == manifest["inventory_sha256"], "inventory SHA256 mismatch")
    rows = [json.loads(line) for line in inventory.splitlines()]
    if split == "development":
        pool = [r for r in rows if r["pilot"] is True]
        count, source_split = manifest["pilot_per_category"], "train"
    else:
        latency = (data / "latency_prompts.jsonl").read_bytes()
        require(sha(latency) == manifest["latency_sha256"], "latency SHA256 mismatch")
        pool = [json.loads(line) for line in latency.splitlines()]
        official = {r["prompt_id"]: r for r in rows if r["split"] == "test"}
        require(all(official.get(r["prompt_id"]) == r for r in pool), "latency sample differs from inventory")
        count, source_split = 12, "test"
    require(len({r["prompt_id"] for r in pool}) == len(pool), "duplicate selection ID")
    require(all(r["split"] == source_split for r in pool), "unexpected sample split")
    require({r["category"] for r in pool} == NAMES.keys(), "expected eight categories")
    selected = {}
    for category in NAMES:
        candidates = [r for r in pool if r["category"] == category]
        require(len(candidates) == count, f"{category}: expected {count} candidates")
        first = candidates[0]
        selected[first["prompt_id"]] = first
    return selected, manifest


def lookup(paths, selected, side=None):
    found = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                pid = row["prompt_id"]
                if pid not in selected or row["seed"] != SEED:
                    continue
                require(pid not in found and type(row["seed"]) is int, f"{path}: invalid or duplicate {pid}")
                require(all(row[k] == selected[pid][k] for k in IDENTITY), f"{path}: identity mismatch {pid}")
                if side:
                    require(row["model_id"] == side, f"{path}: incorrect model for {pid}")
                found[pid] = row
    require(found.keys() == selected.keys(), f"missing seed {SEED} records for {selected.keys() - found.keys()}")
    return found


def collect(root, split):
    selected, manifest = select(root, split)
    batch = root / split
    labels = json.loads((batch / "labels/manifest.json").read_bytes())
    require(labels["mode"] == "paired" and labels["prompts_sha256"] == manifest["inventory_sha256"]
            and SEED in labels["seeds"], "paired labels do not match the frozen run")
    requests = lookup([batch / "labels/requests.jsonl"], selected)
    table, images = {}, {}
    for pid, prompt in selected.items():
        require(requests[pid]["group_id"] == prompt["group_id"], f"{pid}: group mismatch")
        table[pid] = dict(prompt, seed=SEED, selection="first pilot" if split == "development" else "first latency",
                          inventory_sha256=manifest["inventory_sha256"])
    for side in SIDES:
        pairs = lookup(sorted((batch / "pairs" / side).glob("shard-*/index.jsonl")), selected, side)
        bench = lookup([batch / "bench" / side / cat / "per_image.jsonl" for cat in NAMES], selected, side)
        aux = lookup([batch / "aux" / side / "per_image.jsonl"], selected, side)
        for pid, record in pairs.items():
            where = f"{pid}/{side}"
            require(record["status"] == "ok" and record["model_fingerprint"] == labels["model_fingerprints"][side],
                    f"{where}: invalid generation or model")
            require(bench[pid]["metric"] == "t2icompbench", f"{where}: unexpected metric")
            path = Path(record["image_path"])
            blob = path.read_bytes()
            digest = sha(blob)
            require(all(r["image_sha256"] == digest for r in (record, bench[pid], aux[pid])),
                    f"{where}: image SHA256 mismatch")
            with Image.open(io.BytesIO(blob)) as image:
                require(image.format == "PNG" and image.size == (512, 512), f"{where}: invalid PNG")
                images[pid, side] = image.convert("RGB")
            row = table[pid]
            for name, scores in (("score", bench), ("hps", aux), ("clip", aux)):
                value = scores[pid][name]
                require(type(value) in (int, float) and math.isfinite(value)
                        and value == requests[pid][f"{name}_{side}"], f"{where}: invalid {name} score")
                metric = "t2i" if name == "score" else name
                row[f"{metric}_{side}"] = value
            row[f"image_{side}"] = str(path.relative_to(root))
            row[f"sha256_{side}"] = digest
    return list(table.values()), images


def wrap(text, font, width):
    lines = []
    for word in text.split():
        require(font.getlength(word) <= width, "prompt token too wide")
        if lines and font.getlength(lines[-1] + " " + word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def render(rows, images, split):
    ink, muted, rule = "#15232c", "#495d69", "#bfcdd1"
    margin, gutter, gap = 64, 72, 20
    panel = 2 * 512 + gap
    width = 2 * (margin + panel) + gutter
    title, heading, body, hint, tag, value = [
        ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
        for size, bold in ((56, True), (33, True), (29, False), (24, False), (23, True), (27, True))
    ]
    prompts = [wrap(row["prompt"], body, panel) for row in rows]
    bands = [max(len(lines) for lines in prompts[i:i + 2]) * 38 for i in range(0, len(rows), 2)]
    height = 182 + sum(708 + h for h in bands) + 85
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((margin, 38), "Edge and cloud generations", ink, title, anchor="lt")
    draw.text((width - margin, 58), f"{split.upper()}   /   SEED {SEED}", ink, heading, anchor="rt")
    source = "pilot" if split == "development" else "latency"
    draw.text((margin, 119), f"First {source} prompt per category in frozen order. Each score refers to the image above it.",
              muted, body, anchor="lt")
    y = 182
    for band, prompt_height in enumerate(bands):
        for col in range(2):
            i = 2 * band + col
            row = rows[i]
            x = margin + col * (panel + gutter)
            draw.line((x, y, x + panel, y), rule, 2)
            draw.text((x, y + 23), f"{i + 1:02d}   {NAMES[row['category']]}", ink, heading, anchor="lt")
            draw.text((x + panel, y + 27), row["prompt_id"], muted, hint, anchor="rt")
            for n, line in enumerate(prompts[i]):
                draw.text((x, y + 73 + n * 38), line, ink, body, anchor="lt")
            top = y + 87 + prompt_height
            for j, side in enumerate(SIDES):
                left = x + j * (512 + gap)
                sheet.paste(images[row["prompt_id"], side], (left, top))
                base = top + 512
                accent = ("#006b63", "#344f9e")[j]
                draw.rectangle((left, base, left + 511, base + 4), fill=accent)
                draw.text((left, base + 36), side.upper(), accent, tag, anchor="lt")
                for metric, right, places in (("t2i", 230, 4), ("hps", 377, 4), ("clip", 512, 2)):
                    draw.text((left + right, base + 16), metric.upper(), muted, hint, anchor="rt")
                    number = row[f"{metric}_{side}"]
                    draw.text((left + right, base + 49), f"{number:.{places}f}", ink, value, anchor="rt")
        y += 708 + prompt_height
    draw.line((margin, y, width - margin, y), rule, 2)
    draw.text((margin, y + 26), "T2I-CompBench     /     HPS v2.1     /     CLIP", ink, hint, anchor="lt")
    draw.text((width - margin, y + 26), "512 x 512 px   /   8 paired prompts", muted, hint, anchor="rt")
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="router run root")
    parser.add_argument("--split", required=True, choices=("development", "test"))
    args = parser.parse_args()
    root = args.out.resolve()
    dest = root / "examples"
    try:
        rows, images = collect(root, args.split)
        sheet = render(rows, images, args.split)
        require(not dest.is_symlink(), f"refusing symlink output {dest}")
        dest.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=dest) as temp:
            png = Path(temp) / f"{args.split}.png"
            csv_path = png.with_suffix(".csv")
            sheet.save(png, dpi=(300, 300))
            with csv_path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            for path in (csv_path, png):
                path.replace(dest / path.name)
                print(dest / path.name)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
