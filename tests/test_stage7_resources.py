import csv
import datetime as dt
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import stage7_resources as resources


START = dt.datetime.fromisoformat("2026-12-28T23:59:55.250000+08:00")
HEADER = ["beijing", "mean_util"] + [f"gpu{i}_{k}" for i in range(8) for k in ("util", "used_MiB", "run_MiB")]


def sample(seconds, active=(), util=(100,) * 8):
    stamp = START + dt.timedelta(seconds=seconds)
    row = [stamp.isoformat(), sum(util) / 8]
    for i, value in enumerate(util):
        row.extend([value, 100, 10 if i in active else 0])
    return row


class ResourcesTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "report"
        self.csv = self.root / "gpu.csv"
        self.log = self.root / "disk/saved.jsonl"
        self.log.parent.mkdir()
        self.write_gpu(sample(0))
        self.group = dict(time="2026-12-28T16:00:00+00:00", run="a_s681_800", snapshot="step_400",
                          bytes={"model.safetensors": 2**30, "projectors.pt": 2**28, "prune_spec.json": 0})
        self.write_log(self.group, dict(self.group, run="b_s681_800", bytes={"model.safetensors": 2**29}))

    def write_gpu(self, *rows, header=HEADER):
        with self.csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    def write_log(self, *groups):
        self.log.write_text("".join(json.dumps(group) + "\n" for group in groups), encoding="utf-8")

    def run_cli(self, out):
        with patch("sys.stdout", io.StringIO()):
            resources.main(["--root", str(self.root), "--out", str(out)])

    def assert_rejected(self, out, message):
        with patch("sys.stderr", io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
            self.run_cli(out)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(message, stderr.getvalue())

    def test_sample_weighting_per_card_and_hardlinks(self):
        first = sample(0, (0, 7), (80, 40) + (100,) * 6)
        first[0] = START.astimezone(dt.timezone.utc).isoformat()
        first[4] = 103  # Process memory can exceed the earlier device reading in the real CSV.
        self.write_gpu(first, sample(9.5, (0, 1), (0, 80) + (40,) * 6), sample(32.25))
        report = resources.build_report(self.root)
        gpu, disk = report["gpu"], report["hardlinks"]
        self.assertEqual(gpu["start_beijing"], START.isoformat())
        self.assertEqual(gpu["end_beijing"], "2026-12-29T00:00:27.500000+08:00")
        self.assertEqual((gpu["samples"], gpu["min_gap_seconds"], gpu["max_gap_seconds"]), (3, 9.5, 22.75))
        self.assertAlmostEqual(gpu["mean_util_pct"], (90 + 40 + 100) / 3)
        self.assertAlmostEqual(gpu["zero_filled_mean_util_pct"], (80 + 100 + 80) / 24)
        self.assertEqual(gpu["run_above_used_card_samples"], 1)
        cards = gpu["per_gpu"]
        self.assertEqual([c["run_positive_samples"] for c in cards], [2, 1, 0, 0, 0, 0, 0, 1])
        self.assertEqual(cards[0]["run_positive_fraction"], 2 / 3)
        self.assertEqual(cards[0]["zero_filled_mean_util_pct"], 80 / 3)
        self.assertEqual(cards[2]["zero_filled_mean_util_pct"], 0)
        self.assertEqual(cards[7]["mean_util_pct"], 80)
        self.assertEqual((disk["groups"], disk["saved_bytes"], disk["saved_GiB"]), (2, 7 * 2**28, 1.75))
        text = resources.markdown(report)
        for label in ("北京时间", "占卡进程", "非等间隔", "独占计算时间", "66.67%", "10.83%", "1.75 GiB",
                      "1 个卡次", "无法确定磁盘剩余空间的最低值"):
            self.assertIn(label, text)

    def test_longest_span_uses_elapsed_time_and_stops_at_gaps_or_activity(self):
        # Three zero samples cover less time than the two on the other side of the gap.
        self.write_gpu(sample(0), sample(10), sample(21), sample(501), sample(536),
                       sample(537, (7,), (0,) * 8), sample(550), sample(561))
        gpu = resources.build_report(self.root)["gpu"]
        self.assertEqual((gpu["max_gap_seconds"], gpu["gap_limit_seconds"], gpu["gaps_over_limit"]), (480, 35, 1))
        self.assertEqual(gpu["longest_all_zero"], dict(start_beijing=sample(501)[0], end_beijing=sample(536)[0],
                                                       samples=2, minutes=35 / 60))
        text = resources.markdown(resources.build_report(self.root))
        self.assertIn("北京时间 2026-12-29 00:08:16 至 2026-12-29 00:08:51", text)
        self.assertIn("0.58 分钟", text)

    def test_trailing_span_and_singletons(self):
        self.write_gpu(sample(0), sample(35.000001), sample(47.25))
        gpu = resources.build_report(self.root)["gpu"]
        span = gpu["longest_all_zero"]
        self.assertEqual(gpu["gaps_over_limit"], 1)
        self.assertEqual((span["start_beijing"], span["end_beijing"]), (sample(35.000001)[0], sample(47.25)[0]))
        self.assertAlmostEqual(span["minutes"], 12.249999 / 60)
        self.write_gpu(sample(0))
        report = resources.build_report(self.root)
        self.assertIsNone(report["gpu"]["max_gap_seconds"])
        self.assertEqual(report["gpu"]["longest_all_zero"]["minutes"], 0)
        self.assertIn("0.00 分钟", resources.markdown(report))
        self.write_gpu(sample(0, (0,)), sample(10, (7,)))
        report = resources.build_report(self.root)
        self.assertIsNone(report["gpu"]["longest_all_zero"])
        self.assertIn("未观察到", resources.markdown(report))

    def test_invalid_gpu_rows(self):
        for index, value in ((0, "bad"), (0, "2026-12-28T23:59:56"), (0, sample(0)[0]), (0, sample(-1)[0]),
                             (1, "nan"), (1, "inf"), (1, 99), (2, 101), (2, -1), (3, -1), (4, -1), (25, "")):
            with self.subTest(index=index, value=value):
                bad = sample(10)
                bad[index] = value
                self.write_gpu(sample(0), bad)
                with self.assertRaisesRegex(ValueError, "gpu.csv:3"):
                    resources.build_report(self.root)
        for rows in ([], [sample(0)[:-1]], [sample(0) + [0]], [[]]):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "gpu.csv"):
                self.write_gpu(*rows)
                resources.build_report(self.root)
        self.write_gpu(sample(0), header=HEADER[:-1] + [HEADER[-2]])
        self.assert_rejected(self.out, "gpu.csv")
        self.assertFalse(self.out.exists())

    def test_invalid_hardlink_records(self):
        for sizes in ({}, [], {"": 10}, {"file": 0}, {"a": 10, "b": -1}, {"file": True},
                      {"file": 1.25}, {"file": "1024"}):
            with self.subTest(sizes=sizes), self.assertRaisesRegex(ValueError, "saved.jsonl:1"):
                self.write_log(dict(self.group, bytes=sizes))
                resources.build_report(self.root)
        for records in ((), (None,), ({},), (dict(self.group, run=" "),), (dict(self.group, snapshot=None),),
                        (dict(self.group, time="bad"),), (self.group, self.group)):
            with self.subTest(records=records), self.assertRaisesRegex(ValueError, "saved.jsonl"):
                self.write_log(*records)
                resources.build_report(self.root)
        duplicate = json.dumps(self.group).replace('"bytes": {', '"bytes": {"model.safetensors": 1, ')
        self.log.write_text(duplicate, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "重复字段"):
            resources.build_report(self.root)
        self.log.write_text('{"run":', encoding="utf-8")
        self.out.mkdir()
        self.assert_rejected(self.out, "saved.jsonl:1")
        self.assertEqual(list(self.out.iterdir()), [])

    def test_cli_is_reproducible_and_exclusive(self):
        original = {p: p.read_bytes() for p in (self.csv, self.log)}
        self.out.mkdir()
        self.run_cli(self.out)
        files = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.assertEqual(set(files), {"resources.json", "resources.md"})
        report = json.loads(files["resources.json"])
        self.assertEqual(files["resources.md"].decode(), resources.markdown(report))
        for path, key in ((self.csv, "gpu"), (self.log, "hardlinks")):
            self.assertEqual(path.read_bytes(), original[path])
            self.assertEqual(report[key]["sha256"], hashlib.sha256(original[path]).hexdigest())
        self.assert_rejected(self.out, "空的输出目录")
        other = self.root / "new/out"
        self.run_cli(other)
        for folder in (self.out, other):
            self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, files)

    def test_refuse_nonempty_directory_file_and_symlink(self):
        self.out.mkdir()
        marker = self.out / ".keep"
        marker.write_bytes(b"unchanged")
        self.assert_rejected(self.out, "空的输出目录")
        self.assert_rejected(marker, "空的输出目录")
        self.assertEqual(list(self.out.iterdir()), [marker])
        self.assertEqual(marker.read_bytes(), b"unchanged")
        empty = self.root / "empty"
        empty.mkdir()
        link = self.root / "link"
        link.symlink_to(empty, target_is_directory=True)
        self.assert_rejected(link, "空的输出目录")
        self.assertEqual(list(empty.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
