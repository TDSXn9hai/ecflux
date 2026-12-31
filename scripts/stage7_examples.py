"""Build the fixed Stage 7 comparison from four structure manifests on CPU."""

import csv
import hashlib
import json
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
STAGE = Path("outputs/stage7_20261228")
MODELS = (
    ("base", "Original 4B base"),
    ("full", "Historical full"),
    ("capp_mix_s683_2400", "P  ·  2.891B"),
    ("capp31_mix_s683_2400", "P31  ·  3.120B"),
)
# The last field is a short English rendering of the original focus for the figure.
ROWS = (
    ("people-001", 812, "standard", "Five spread fingers\nand thumb direction\non the right hand"),
    ("people-021", 813, "hard", "One loop per hand\nand how the laces\ncross at the knot"),
    ("objects-001", 812, "standard", "Low spout joint and\nboth ends of the\nrear handle"),
    ("objects-021", 813, "hard", "Middle gear meshing\non both sides and\nthree centered axles"),
    ("scenes-001", 812, "standard", "Continuous brick arch\nsupported by both\npiers"),
    ("scenes-021", 813, "hard", "Stairs turning back\nat the landing and a\ncontinuous handrail"),
)
CSV_FIELDS = ("prompt_id", "seed", "model", "focus", "image_sha256")
SIZE = 512
GAP = 12
MARGIN = 24
LEFT = 320
TOP = 160


def load_column(model):
    directory = STAGE / "structure" / model
    wanted = {(pid, seed): level for pid, seed, level, _ in ROWS}
    selected = {}
    with (ROOT / directory / "manifest.jsonl").open(encoding="utf-8") as manifest:
        for line in manifest:
            entry = json.loads(line)
            key = entry["prompt_id"], entry["seed"]
            if key not in wanted:
                continue
            pid, seed = key
            if key in selected:
                raise ValueError(f"{model}: duplicate {key}")
            if (
                entry["model"] != model
                or type(seed) is not int
                or entry["category"] != pid.split("-")[0]
                or entry["difficulty"] != wanted[key]
                or not entry["prompt"].strip()
                or not entry["focus"].strip()
                or entry["image_path"] != str(directory / f"{pid}_{seed}.png")
            ):
                raise ValueError(f"{model}: inconsistent manifest entry for {key}")
            selected[key] = entry
    missing = wanted.keys() - selected.keys()
    if missing:
        raise ValueError(f"{model}: missing {sorted(missing)}")
    return selected


def load_rows():
    columns = [load_column(model) for model, _ in MODELS]
    for pid, seed, _, _ in ROWS:
        row = [column[pid, seed] for column in columns]
        # Compare all shared fields, including any generation settings present.
        for entry in row[1:]:
            for field in (row[0].keys() | entry.keys()) - {"model", "image_path", "image_sha256"}:
                if field not in row[0] or field not in entry or entry[field] != row[0][field]:
                    raise ValueError(f"{entry['model']}: {field} mismatch for {pid}, seed {seed}")
        yield row


def paste_verified(canvas, entry, position):
    path = ROOT / entry["image_path"]
    if path.resolve() != path:
        raise ValueError(f"Unexpected image location: {path}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["image_sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or image.size != (SIZE, SIZE) or image.mode != "RGB":
            raise ValueError(f"Expected a {SIZE}x{SIZE} RGB PNG: {path}")
        canvas.paste(image, position)


def position(col, row):
    # Extra space separates the two reference columns from P/P31 and each category pair.
    return (LEFT + col * (SIZE + GAP) + col // 2 * GAP,
            TOP + row * (SIZE + GAP) + row // 2 * GAP)


def draw_labels(canvas):
    draw = ImageDraw.Draw(canvas)
    ink, slate, teal = "#152637", "#41546A", "#00685F"
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 36)
    heading = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    label = ImageFont.truetype("DejaVuSans-Bold.ttf", 32)
    body = ImageFont.truetype("DejaVuSans.ttf", 24)

    draw.text((MARGIN, 53), "6 fixed prompts", ink, font=label, anchor="lm")
    draw.text((MARGIN, 115), "512 × 512 px", slate, font=body, anchor="lm")
    for col, color, text in (
        (0, slate, "Two distinct references"),
        (2, teal, "Compressed models    ·    Training seed 683    ·    Step 2400"),
    ):
        x, _ = position(col, 0)
        width = 2 * SIZE + GAP
        draw.rectangle((x, MARGIN, x + width - 1, 81), fill=color)
        draw.text((x + width // 2, 52), text, "white", font=heading, anchor="mm")
    for col, (_, name) in enumerate(MODELS):
        x, _ = position(col, 0)
        draw.text((x + SIZE // 2, 118), name, ink, font=title, anchor="mm")
    for i, (pid, seed, level, focus) in enumerate(ROWS):
        _, y = position(0, i)
        draw.line((MARGIN, y, LEFT - MARGIN, y), fill="#B8C4CA", width=2)
        draw.text((MARGIN, y + 146), pid, ink, font=label, anchor="lm")
        draw.text((MARGIN, y + 195), f"{level.title()}  ·  Seed {seed}", slate, font=body, anchor="lm")
        draw.multiline_text((MARGIN, y + 257), focus, ink, font=body, spacing=10)


def build():
    x, y = position(len(MODELS) - 1, len(ROWS) - 1)
    canvas = Image.new("RGB", (x + SIZE + MARGIN, y + SIZE + MARGIN), "white")
    draw_labels(canvas)
    records = []
    for i, row in enumerate(load_rows()):
        for j, entry in enumerate(row):
            paste_verified(canvas, entry, position(j, i))
            records.append({key: entry[key] for key in CSV_FIELDS})
    return canvas, records


def main():
    canvas, records = build()
    figures = ROOT / STAGE / "figures"
    figures.mkdir(exist_ok=True)
    canvas.save(figures / "examples.png")
    with (figures / "examples.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
