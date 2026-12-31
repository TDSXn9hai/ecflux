import datetime as dt
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage7_guard as guard


class GuardTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.logs = self.out / "logs"
        self.logs.mkdir()
        self.csv = self.out / "gpu.csv"
        self.csv.write_text("beijing,mean_util,gpu0_util,gpu0_used_MiB,gpu0_run_MiB,"
                            "gpu7_util,gpu7_used_MiB,gpu7_run_MiB\r\n")
        self.start = guard.beijing("2026-12-29T20:30:00")

    def at(self, seconds):
        return self.start + dt.timedelta(seconds=seconds)

    def add(self, seconds, mean=90, run=0, other=900):
        with self.csv.open("a") as stream:
            stream.write(f"{self.at(seconds).isoformat()},{mean},100,40000,{run},80,20000,{other}\r\n")

    def check(self, seconds, gpus=(0, 7)):
        samples = guard.recent_samples(self.csv, gpus)
        return guard.check_samples(samples, self.at(seconds))

    def test_strict_duration_and_selected_project_memory(self):
        for seconds in range(0, 241, 10):
            self.add(seconds)
        self.assertEqual(self.check(240)[1], [])
        self.assertEqual(self.check(260)[1], [])  # same sample read again
        self.add(250)
        info, alarms = self.check(251)
        self.assertEqual(info["idle_seconds"], {0: 250})
        self.assertEqual(len(alarms), 1)
        self.assertIn("GPU 0", alarms[0])
        self.assertEqual(self.check(251, (7,))[1], [])
        self.add(260, run=1)
        self.assertEqual(self.check(260)[1], [])

    def test_low_mean_must_be_continuous_and_below_80(self):
        for seconds in range(0, 251, 10):
            self.add(seconds, 79.9, run=800)
        info, alarms = self.check(250)
        self.assertEqual(info["low_seconds"], 250)
        self.assertIn("mean_util", alarms[0])
        self.add(260, 80, run=800)
        self.add(270, 45, run=800)
        self.assertEqual(self.check(270)[1], [])
        self.assertEqual(self.check(270)[0]["low_seconds"], 0)

    def test_missing_interval_partial_line_and_stale_feed(self):
        for seconds in range(0, 201, 10):
            self.add(seconds, 50)
        self.add(260, 50)
        with self.csv.open("a") as stream:
            stream.write("2026-12-29T20:34:30+08:00,100,")
        info, alarms = self.check(270)
        self.assertEqual(alarms, [])
        self.assertEqual(info["idle_seconds"], {0: 0})
        self.assertIn("sample age", self.check(321)[1][0])

    def test_bad_row_breaks_continuity(self):
        for seconds in range(0, 251, 10):
            self.add(seconds, 60, run="invalid" if seconds == 130 else 0)
        info, alarms = self.check(250)
        self.assertEqual(alarms, [])
        self.assertEqual(info["low_seconds"], 110)
        self.assertEqual(info["idle_seconds"], {0: 110})

    def test_long_file_and_missing_device(self):
        for seconds in range(0, 12001, 10):
            self.add(seconds, run=5)
        self.assertGreater(self.csv.stat().st_size, 65536)
        self.assertEqual(self.check(12000)[0]["run_MiB"], {0: 5, 7: 900})
        self.assertTrue(self.check(12000, (1,))[1])

    def test_new_errors_only_including_split_message_and_rotation(self):
        path = self.logs / "followup0.log"
        path.write_text("RuntimeError: old failure\n")
        before = guard.snapshot(self.out)
        with path.open("a") as stream:
            stream.write("Loading weights: 100%\nTraceback (most")
        after = guard.snapshot(self.out)
        self.assertEqual(guard.new_failures(before, after), [])
        with path.open("a") as stream:
            stream.write(" recent call last):\n")
        current = guard.snapshot(self.out)
        self.assertIn("followup0.log", guard.new_failures(after, current)[0])
        self.assertEqual(guard.new_failures(current, current), [])
        path.rename(self.logs / "followup0.old")
        path.write_text("RuntimeError: job failed with 1\n")
        self.assertTrue(guard.new_failures(current, guard.snapshot(self.out)))

    def test_pool_receipts_and_new_queue_log(self):
        pool = self.out / "pool"
        pool.mkdir()
        (pool / "old.failed3.json").write_text("{}")
        before = guard.snapshot(self.out)
        (pool / "new.failed7.json").write_text("{}")
        (self.logs / "tests10.log").write_text("Traceback (most recent call last):\n")
        (self.logs / "pool7.log").write_text("torch.OutOfMemoryError: CUDA out of memory\n")
        alarms = guard.new_failures(before, guard.snapshot(self.out))
        self.assertEqual(len(alarms), 2)
        self.assertIn("resource overload", " ".join(alarms))
        self.assertIn("new.failed7.json", " ".join(alarms))

    def test_phases_and_card_mapping(self):
        examples = [
            ("images_A", "Loading weights: 100%", "initialization"),
            ("hps_base", "", "weight verification"),
            ("align_t4_run", "", "weight verification"),
            ("run", "step=799\ndone -> train/run/final", "weight verification"),
            ("run", "step=220 loss_vel=0.05", "training"),
            ("holdout_A", "A generated 44 prompts", "generation/evaluation"),
            ("holdout_A", "A generated 164 prompts\nLoading weights: 100%", "scoring"),
            ("geneval_A", "Function 'load_models' executed in 8.6s", "scoring"),
            ("structure_A", "Loading weights: 100%", "scoring"),
        ]
        for name, text, expected in examples:
            with self.subTest(name=name, text=text):
                self.assertEqual(guard.phase(name, text), expected)
        (self.logs / "hps_base.log").write_text('{"argv": ["stage7_hps.py"], "gpu": "7"}\n')
        logs = guard.snapshot(self.out)
        now = dt.datetime.now(guard.TZ)
        self.assertEqual(guard.task_hints(logs, [0, 7], now), {7: "hps_base (weight verification)"})
        self.assertEqual(guard.new_failures({}, logs), [])

    def test_beijing_deadline_and_no_writes(self):
        until = guard.beijing("2026-12-29T12:35:00+00:00")
        self.assertEqual(until, self.at(300))
        self.add(298, 100, 8)
        before = self.csv.stat().st_mtime_ns
        with (patch.object(guard.dt, "datetime", wraps=dt.datetime) as clock,
              patch.object(guard.time, "sleep") as sleep,
              patch.object(guard.shutil, "disk_usage") as disk):
            clock.now.side_effect = [self.at(298)] * 3 + [until]
            disk.return_value.free = guard.MIN_FREE_GIB * 2**30
            result = guard.monitor(self.out, [0], until)
        sleep.assert_called_once_with(2)
        self.assertEqual(result["alarms"], [])
        self.assertEqual(result["samples"], 1)
        self.assertEqual(result["mean"], 100)
        self.assertEqual(self.csv.stat().st_mtime_ns, before)
        self.assertEqual(set(self.out.rglob("*")), {self.csv, self.logs})

    def test_short_idle_verification_is_context_not_overload(self):
        self.start = dt.datetime.now(guard.TZ)
        self.add(0, run=0)
        (self.logs / "hps_base.log").write_text('{"gpu": "0", "argv": ["stage7_hps.py"]}\n')
        with (patch.object(guard.dt, "datetime", wraps=dt.datetime) as clock,
              patch.object(guard.shutil, "disk_usage") as disk):
            clock.now.return_value = self.start
            disk.return_value.free = (guard.MIN_FREE_GIB + 1) * 2**30
            result = guard.monitor(self.out, [0, 7], self.start)
        self.assertEqual(result["alarms"], [])
        self.assertIn("GPU 0 hps_base (weight verification)", result["dip_context"])

    def test_disk_or_new_failure_stops_before_deadline(self):
        self.add(0, run=500)
        with (patch.object(guard.dt, "datetime", wraps=dt.datetime) as clock,
              patch.object(guard.time, "sleep") as sleep,
              patch.object(guard.shutil, "disk_usage") as disk):
            clock.now.return_value = self.start
            disk.return_value.free = (guard.MIN_FREE_GIB - 1) * 2**30
            result = guard.monitor(self.out, [0], self.at(300))
            self.assertIn("disk", result["alarms"][0])
            sleep.assert_not_called()
            disk.return_value.free = (guard.MIN_FREE_GIB + 1) * 2**30
            sleep.side_effect = lambda _: (self.logs / "extra1.log").write_text("RuntimeError: failed with 1")
            result = guard.monitor(self.out, [0], self.at(300))
            sleep.assert_called_once()
            self.assertIn("extra1.log", result["alarms"][0])


if __name__ == "__main__":
    unittest.main()
