import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import stage7_disk as disk


class DiskTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "train/n4_mix_s683_2400"
        for kind in ["resume", "step_2000", "final"]:
            folder = self.dest / kind
            folder.mkdir(parents=True)
            for key in disk.SHARED:
                (folder / key).write_bytes(key.encode())
        self.marker = self.dest / "complete.json"
        self.marker.write_text(json.dumps(dict(sha256="abc", last_step="step=2399 loss_vel=0.1")))

    def test_same_contents_only(self):
        source = self.dest / "step_2000/model.safetensors"
        target = self.dest / "resume/model.safetensors"
        state = self.dest / "resume/state.pt"
        state.write_bytes(b"test")
        projectors = self.dest / "resume/projectors.pt"
        projectors.write_bytes(b"x" * projectors.stat().st_size)
        disk.deduplicate(self.dest)
        self.assertFalse(source.samefile(target))
        disk.deduplicate(self.dest, True)
        self.assertTrue(source.samefile(target))
        self.assertFalse(target.samefile(self.dest / "final/model.safetensors"))
        self.assertFalse(projectors.samefile(self.dest / "step_2000/projectors.pt"))
        self.assertEqual(state.read_bytes(), b"test")
        self.assertEqual(disk.deduplicate(self.dest, True), 0)

    def test_unfinished_ignored(self):
        self.marker.unlink()
        self.assertEqual(disk.deduplicate(self.dest, True), 0)

    def test_symlink(self):
        file = self.dest / "resume/projectors.pt"
        file.unlink()
        file.symlink_to(self.dest / "final/projectors.pt")
        with self.assertRaises(ValueError):
            disk.deduplicate(self.dest, True)

    def test_concurrent(self):
        with patch.object(disk.shutil, "disk_usage") as usage:
            usage.return_value.free = (disk.MIN_FREE_GIB + 66) * disk.GIB
            with disk.reserve(self.root, "first", 2400):
                with self.assertRaises(RuntimeError), disk.reserve(self.root, "second", 800):
                    self.fail("concurrent jobs exceeded the budget")
            with disk.reserve(self.root, "second", 800):
                self.assertEqual(disk.held_by_others(self.root / "disk"), 27)
            self.assertEqual(disk.held_by_others(self.root / "disk"), 0)

    def test_floor(self):
        self.assertGreaterEqual(disk.MIN_FREE_GIB, 350)
        with patch.object(disk.shutil, "disk_usage") as usage:
            usage.return_value.free = (350 + 39) * disk.GIB
            with self.assertRaises(RuntimeError), disk.reserve(self.root, "trial", 2400):
                self.fail("insufficient space")

    def test_active_writes(self):
        with patch.object(disk.shutil, "disk_usage") as usage:
            usage.return_value.free = disk.STOP_WRITE_GIB * disk.GIB
            disk.check_write(self.root)
            usage.return_value.free -= 1
            with self.assertRaises(RuntimeError):
                disk.check_write(self.root)
