"""CPU-only tests for per-image HPSv2.1 and CLIP scoring."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ecflux.router.pairs import sha256_file  # noqa: E402
from scripts import score_router_aux as aux  # noqa: E402


class RouterAuxTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pairs = self.root / "pairs"
        self.out = self.root / "aux"
        self.output = self.out / "edge" / "per_image.jsonl"
        self.rows, self.indexes = [], []
        for i in range(3):
            index = self.pairs / "edge" / f"shard-{i}" / "index.jsonl"
            index.parent.mkdir(parents=True)
            image = index.parent / "image.png"
            Image.new("L", (2, 2), color=10 + i).save(image)
            row = dict(prompt_id="id", prompt="text", category="color", split="train", seed=701 + i,
                       model_id="edge", image_path=str(image) if i == 1 else image.name,
                       image_sha256=sha256_file(image))
            self.write(index, row)
            self.rows.append(row)
            self.indexes.append(index)
        self.scorers = {"clip": self.clip, "hps": lambda images, prompts: [x / 100 for x in self.clip(images, prompts)]}
        patcher = mock.patch.object(aux, "load_scorers", return_value=self.scorers)
        self.load = patcher.start()
        self.addCleanup(patcher.stop)

    def clip(self, images, prompts):
        self.assertEqual(prompts, ["text"] * len(images))
        self.assertTrue(all(image.mode == "RGB" for image in images))
        return [image.getpixel((0, 0))[0] for image in images]

    def write(self, path, row):
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def score(self):
        with contextlib.redirect_stdout(io.StringIO()):
            aux.main(["--pairs", str(self.pairs), "--model-id", "edge", "--device", "cpu",
                      "--batch-size", "2", "--out", str(self.out)])

    def test_cli_preserves_all_seeds_and_image_hashes_across_batches(self):
        self.score()
        self.load.assert_called_once_with("cpu", 2)
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows, [dict(row, clip=10 + i, hps=(10 + i) / 100) for i, row in enumerate(self.rows)])
        self.assertFalse((self.out / "cloud").exists())

    def test_corrupt_or_missing_image_preserves_previous_output(self):
        self.score()
        before = self.output.read_bytes()
        image = self.indexes[-1].parent / "image.png"
        Image.new("RGB", (1, 1)).save(image)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.score()
        image.unlink()
        with self.assertRaisesRegex(ValueError, "missing image"):
            self.score()
        self.assertEqual(self.output.read_bytes(), before)

    def test_invalid_and_duplicate_keys_rejected_before_loading_models(self):
        for changes, error in (({"seed": 701}, "duplicate pair key"), ({"seed": True}, "invalid pair key"),
                               ({"model_id": "cloud"}, "model_id mismatch"), ({"status": "failed"}, "status"),
                               ({"prompt": "other"}, "inconsistent prompt"), ({"image_sha256": ""}, "image_sha256")):
            with self.subTest(changes=changes):
                self.write(self.indexes[-1], dict(self.rows[-1], **changes))
                with self.assertRaisesRegex(ValueError, error):
                    self.score()
        with self.assertRaisesRegex(ValueError, "no indexed images"):
            aux.score(pairs=self.pairs, model_id="cloud", out=self.out, device="cpu")
        self.load.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_bad_scorer_output_is_not_published(self):
        for values, error in (([1], "expected 2 scores"), ([1, float("nan")], "finite numeric score"),
                              ([1, True], "finite numeric score")):
            with self.subTest(values=values):
                self.scorers["hps"] = mock.Mock(return_value=values)
                with self.assertRaisesRegex(ValueError, error):
                    self.score()
                self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
