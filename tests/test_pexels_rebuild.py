"""重建数据的选择/切分必须确定、隔离，并拒绝错误下载范围。"""

import importlib.util
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RebuildTests(unittest.TestCase):
    def module(self):
        path = ROOT / "scripts" / "rebuild_pexels.py"
        self.assertTrue(path.is_file(), "缺少可复现Pexels重建入口")
        spec = importlib.util.spec_from_file_location("rebuild_pexels", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def rows(self):
        return [{"shard": "s", "offset": i, "aesthetic": score,
                 "captions": [f"image {i}"], "image_sha256": f"hash-{i}",
                 "pixel_sha256": f"pixel-{i}", "image_name": str(i)}
                for i, score in enumerate([5.0, 6.0, 6.0, 4.0])]

    def test_top_selection_stable_with_ties(self):
        module = self.module()
        selected, _ = module.select_rows(list(reversed(self.rows())), 2)
        self.assertEqual([row["offset"] for row in selected], [1, 2])

    def test_excludes_heldout_and_duplicates(self):
        module = self.module()
        rows = self.rows()
        rows.append(dict(rows[1], offset=9, aesthetic=7))
        selected, stats = module.select_rows(rows, 2, excluded_hashes={"pixel-2"})
        self.assertEqual([row["offset"] for row in selected], [0, 9])
        self.assertGreaterEqual(stats["duplicates"], 1)
        self.assertGreaterEqual(stats["heldout"], 1)

    def test_not_enough_valid_candidates_rejected(self):
        module = self.module()
        with self.assertRaises(ValueError):
            module.select_rows(self.rows(), 5)

    def test_split_disjoint_and_seeded(self):
        module = self.module()
        train, calibration = module.split_rows(self.rows(), calibration_size=1, seed=42)
        self.assertEqual(len(train), 3)
        self.assertEqual(len(calibration), 1)
        self.assertFalse({row["offset"] for row in train} & {row["offset"] for row in calibration})
        self.assertEqual(module.split_rows(self.rows(), 1, 42), (train, calibration))

    def test_wrong_content_range_rejected(self):
        module = self.module()
        module.validate_content_range("bytes 10-19/100", 10, 19, 100)
        with self.assertRaises(ValueError):
            module.validate_content_range("bytes 0-9/100", 10, 19, 100)

    def test_invalid_old_offset_length_rejected_without_reading_huge_payload(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shard"
            path.write_bytes(struct.pack("<Q", 1 << 50) + b"\0" * 4)
            with self.assertRaises(ValueError):
                module.read_payload(path, 0)

    def test_build_directory_requires_owner_and_rejects_symlink(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "dataset.building"
            path.mkdir()
            with self.assertRaises(FileExistsError):
                module.owned_build_directory(path, {"revision": "test"})
            path.rmdir()
            module.owned_build_directory(path, {"revision": "test"})
            module.owned_build_directory(path, {"revision": "test"})
            (path / "images").symlink_to(root)
            with self.assertRaises(ValueError):
                module.owned_build_directory(path, {"revision": "test"})

    def test_shared_raw_lock_prevents_other_status_instance(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory) / "raw"
            raw.mkdir()
            with module.resource_locks([raw]):
                with self.assertRaises(BlockingIOError):
                    with module.resource_locks([raw]):
                        pass

    def test_existing_output_rejects_changed_calibration_and_selection(self):
        module = self.module()
        args = SimpleNamespace(revision="r", seed=42, num=150000, calibration_size=1000)
        metadata = {"revision": "r", "seed": 42, "num": 150000, "calibration": 1000,
                    "training": 149000, "scorer": {"model": "h"}, "selection_sha256": "selected"}
        module.validate_existing_metadata(metadata, args, {"model": "h"}, "selected")
        with self.assertRaises(ValueError):
            module.validate_existing_metadata(metadata, args, {"model": "h"}, "new-heldout-selection")
        args.calibration_size = 2000
        with self.assertRaises(ValueError):
            module.validate_existing_metadata(metadata, args, {"model": "h"}, "selected")


if __name__ == "__main__":
    unittest.main()
