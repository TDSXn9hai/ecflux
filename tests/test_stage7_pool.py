from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage7_pool as pool


class PoolTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)
        for mock in (patch.object(pool, "OUT", self.out), patch.object(pool, "STOP", float("inf")),
                     patch.object(pool.shutil, "disk_usage", return_value=type("Disk", (), {"free": 400 * 2**30}))):
            mock.start()
            self.addCleanup(mock.stop)

    def test_worker_lock(self):
        with pool.claim(self.out, "a") as a, pool.claim(self.out, "a") as b, pool.claim(self.out, "c") as c:
            self.assertEqual((a, b, c), (True, False, True))
        with pool.claim(self.out, "a") as d:
            self.assertTrue(d)

    def test_wait_for_receipt_and_no_repeats(self):
        planned = ["images:trial", "hps:cloud"]
        with patch.object(pool, "dispatch") as dispatch, redirect_stdout(io.StringIO()):
            pool.worker(1, planned)
            receipt = self.out / "train/trial/complete.json"
            receipt.parent.mkdir(parents=True)
            receipt.touch()
            pool.worker(2, planned)
            pool.worker(3, planned)
            self.assertEqual(dispatch.call_args_list, [call("hps:cloud"), call("images:trial")])

    def test_retry_by_next_worker(self):
        with patch.object(pool, "dispatch", side_effect=[ValueError("failed"), None, None]) as dispatch, \
                redirect_stdout(io.StringIO()):
            planned = ["hps:base", "hps:full"]
            with self.assertRaises(RuntimeError):
                pool.worker(1, planned)
            self.assertTrue((self.out / "pool/hps_base.failed1.json").is_file())
            pool.worker(2, planned)
            self.assertTrue((self.out / "pool/hps_base.done.json").is_file())
            self.assertEqual(dispatch.call_args_list, [call("hps:base"), call("hps:full"), call("hps:base")])

    def test_plan(self):
        plan = list(pool.jobs())
        self.assertEqual(len(plan), len(set(plan)))
        with patch.object(pool, "execute") as execute, patch.object(pool, "run") as run:
            for job in plan:
                pool.dispatch(job)
            self.assertEqual(execute.call_count, 26)
            self.assertEqual(run.call_count, 16)
            execute.assert_any_call("hps_full", [pool.PY, "-u", "scripts/stage7_hps.py", "run", "full"])

    def test_final_plan(self):
        plan = list(pool.final_jobs())
        self.assertEqual(len(plan), len(set(plan)))
        self.assertFalse(set(plan) & set(pool.jobs()))
        self.assertEqual(22, sum(job.startswith("subset:") for job in plan))
        self.assertEqual(plan[:2], ["images:v4_mix_s682_800", "images:n4_mix_s682_800"])
        for job in plan:
            self.assertTrue(pool.fits(job, 3600))
            self.assertFalse(pool.fits(job, 239))

    def test_short_time_only_uses_small_jobs(self):
        with patch.object(pool, "dispatch") as dispatch, patch.object(pool, "STOP", 300), \
             patch.object(pool.time, "time", return_value=1), redirect_stdout(io.StringIO()):
            pool.worker(1, ["subset:base", "images:base", "t9:base", "t4:base"], final=True)
            dispatch.assert_called_once_with("t4:base")
            self.assertTrue((self.out / "final_pool/t4_base.done.json").is_file())

    def test_remaining_alignment_jobs(self):
        plan = list(pool.other_teacher_jobs())
        self.assertEqual(len(set(plan)), 18)
        self.assertTrue(all(job.startswith("t9:") for job in plan))
        self.assertFalse(set(plan) & (set(pool.final_jobs()) | set(pool.jobs())))

    def test_subset_needs_receipt(self):
        with patch.object(pool, "execute"):
            with self.assertRaisesRegex(RuntimeError, "incomplete"):
                pool.dispatch("subset:trial")
            receipt = self.out / "hpsv2_subset/trial/complete.json"
            receipt.parent.mkdir(parents=True)
            receipt.touch()
            pool.dispatch("subset:trial")
