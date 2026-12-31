import hashlib
import json
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts import stage7_examples as examples


MODELS = ("base", "full", "capp_mix_s683_2400", "capp31_mix_s683_2400")
SAMPLES = (
    ("people-001", 812, "standard"),
    ("people-021", 813, "hard"),
    ("objects-001", 812, "standard"),
    ("objects-021", 813, "hard"),
    ("scenes-001", 812, "standard"),
    ("scenes-021", 813, "hard"),
)


def png_bytes(color, size=(512, 512)):
    image = Image.new("RGB", size, color)
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((size[0] - 1, size[1] - 1), (0, 255, 0))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


class Stage7ExamplesTest(unittest.TestCase):
    def setUp(self):
        manifests = {}
        self.images = {}
        for col, model in enumerate(MODELS):
            folder = Path("outputs/stage7_20261228/structure") / model
            entries = []
            for i, (pid, seed, level) in enumerate(SAMPLES):
                path = str(folder / f"{pid}_{seed}.png")
                data = png_bytes((i * 40, col * 60, 128))
                self.images[path] = data
                entries.append({
                    "prompt_id": pid, "category": pid.split("-")[0], "difficulty": level,
                    "seed": seed, "model": model, "prompt": f"Prompt {pid}", "focus": f"观察 {pid}",
                    "image_path": path, "image_sha256": hashlib.sha256(data).hexdigest(),
                    "settings": {"steps": 20},
                })
            # An alternate generation of the same prompt must never be selected.
            entries.append(dict(entries[0], seed=813, image_path="unused.png"))
            manifests[examples.ROOT / folder / "manifest.jsonl"] = entries
        self.column = entries

        def open_input(path, mode="r", **kwargs):
            if mode == "rb":
                return BytesIO(self.images[str(path.relative_to(examples.ROOT))])
            return StringIO("\n".join(map(json.dumps, reversed(manifests[path]))))

        files = patch.object(Path, "open", open_input)
        files.start()
        self.addCleanup(files.stop)

    def test_fixed_order_csv_and_unmodified_pixels(self):
        canvas, records = examples.build()
        self.assertEqual(len(records), 24)
        for i, (pid, seed, _) in enumerate(SAMPLES):
            for j, model in enumerate(MODELS):
                path = f"outputs/stage7_20261228/structure/{model}/{pid}_{seed}.png"
                data = self.images[path]
                self.assertEqual(records[i * 4 + j], {
                    "prompt_id": pid, "seed": seed, "model": model, "focus": f"观察 {pid}",
                    "image_sha256": hashlib.sha256(data).hexdigest(),
                })
                x, y = examples.position(j, i)
                tile = canvas.crop((x, y, x + 512, y + 512))
                with Image.open(BytesIO(data)) as original:
                    self.assertEqual(tile.tobytes(), original.tobytes())

    def test_missing_or_duplicate_generation(self):
        entry = self.column.pop(0)
        with self.assertRaisesRegex(ValueError, "missing"):
            list(examples.load_rows())
        self.column.extend([entry, entry])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(examples.load_rows())

    def test_manifest_mismatch(self):
        for field, value in (
            ("category", "objects"), ("difficulty", "hard"), ("model", "base"),
            ("image_path", "other.png"), ("prompt", "Different prompt"),
            ("focus", "不同重点"), ("settings", {"steps": 30}),
        ):
            with self.subTest(field=field), patch.dict(self.column[0], {field: value}):
                with self.assertRaises(ValueError):
                    list(examples.load_rows())

    def test_bad_hash_and_wrong_size(self):
        entry = self.column[0]
        data = png_bytes("black", (511, 512))
        self.images[entry["image_path"]] = data
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            examples.build()
        entry["image_sha256"] = hashlib.sha256(data).hexdigest()
        with self.assertRaisesRegex(ValueError, "512x512"):
            examples.build()


if __name__ == "__main__":
    unittest.main()
