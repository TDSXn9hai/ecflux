"""CPU-only checks for post-hoc, within-teacher alignment statistics."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_cross_teacher as cross  # noqa: E402


GROUPS = (
    (800, (681, 682), ("a4_mix-v4_mix", "n4_mix-v4_mix", "new-vel", "new_mix-vel_mix", "n4-v4")),
    (800, (685, 686), ("a4_mix-v4_mix", "n4_mix-v4_mix")),
    (2400, (683, 684), ("n4_mix-v4_mix", "rn4_mix-rv4_mix", "capp31_mix-capp_mix")),
)


class CrossTeacherTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "report"
        self.holdout = self.root / "holdout.jsonl"
        self.args = ["--root", str(self.root), "--holdout", str(self.holdout), "--out", str(self.out)]
        size = patch.object(cross, "N", 3)
        size.start()
        self.addCleanup(size.stop)
        self.images = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(3)]
        self.holdout.write_text("".join(json.dumps(dict(image_sha256=x)) + "\n" for x in self.images))
        self.digest = hashlib.sha256(self.holdout.read_bytes()).hexdigest()

    def write_run(self, teacher, arm, seed, /, steps=800, **changes):
        name = f"{arm}_s{seed}_{steps}"
        path = self.root / "alignment" / f"t{teacher}" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        candidate = arm in {"a4_mix", "n4_mix", "rn4_mix", "capp31_mix", "new", "new_mix", "n4"}
        rows = []
        for i, image in enumerate(self.images):
            for j, t in enumerate((0.2, 0.5, 0.8)):
                # Opposite image effects at the two seeds cancel only when bound within each image.
                effect = (i if seed % 2 else 4 - i) + j
                base = (10 if teacher == 4 else 28) + 2 * i
                value = base + (-effect if teacher == 4 else effect) if candidate else base
                row = dict(model=name, model_sha256=f"sha-{name}", teacher=teacher,
                           teacher_sha256=f"teacher-{teacher}", teacher_hidden={"student": f"layer-{teacher}"},
                           batch=4, query_stride=2, device="cpu", dtype="bf16", source_sha256=self.digest,
                           cache_manifest_sha256="manifest", cache_sha256=f"cache-{i}", image_sha256=image,
                           n=3, sample_index=i, prompt_id=f"holdout-{i:03}", t=t, noise_seed=740000 + i,
                           vel_mse=value, hid_layers={"h": 2 * value}, hid_sum=2 * value,
                           attn_layers={"a": 3 * value}, attn_sum=3 * value, rf_mse=i + 1 if candidate else 0)
                row.update(changes)
                rows.append(json.dumps(row) + "\n")
        path.write_text("".join(rows))
        return path

    def cli_error(self, *args):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            cross.main(list(args))
        self.assertEqual(error.exception.code, 2)
        return stderr.getvalue()

    def test_full_plan_and_within_teacher_paired_intervals(self):
        expected = set()
        for teacher in (4, 9):
            for steps, seeds, pairs in GROUPS:
                for pair in pairs:
                    expected.add((teacher, steps, seeds, pair))
                for arm in {arm for pair in pairs for arm in pair.split("-")}:
                    for seed in seeds:
                        self.write_run(teacher, arm, seed, steps)
        with redirect_stdout(io.StringIO()):
            cross.main(self.args)
        report = json.loads((self.out / "cross_teacher.json").read_text())
        text = (self.out / "cross_teacher.md").read_text()
        self.assertTrue(report["complete"])
        self.assertEqual(report["missing"], [])
        self.assertEqual((report["draws"], report["bootstrap_seed"], report["t"]), (10000, 73211, [0.2, 0.5, 0.8]))
        rows = report["comparisons"]
        self.assertEqual(len(rows), 20)
        self.assertEqual({(r["teacher"], r["steps"], tuple(r["seeds"]), r["pair"]) for r in rows}, expected)
        self.assertEqual(sum(r["role"] == "主比较" for r in rows), 14)
        for row in rows:
            low = row["teacher"] == 4
            ref, sign = (12, -1) if low else (30, 1)
            results = row["results"]
            self.assertEqual(list(results), ["vel_mse", "hid_sum", "attn_sum", "rf_mse"])
            for k, key in enumerate(("vel_mse", "hid_sum", "attn_sum"), 1):
                metric = results[key]
                d = sign * k
                self.assertEqual(metric["reference"], ref * k)
                self.assertEqual(metric["candidate"], ref * k + 3 * d)
                self.assertEqual(metric["delta"], 3 * d)
                self.assertEqual(metric["ci95"], [3 * d, 3 * d])
                self.assertEqual(metric["relative_pct"], -25 if low else 10)
                self.assertEqual(metric["by_seed"], [2 * d, 4 * d])
                self.assertEqual(metric["by_time"], [2 * d, 3 * d, 4 * d])
            self.assertEqual(results["rf_mse"]["delta"], 2)
            self.assertEqual(results["rf_mse"]["ci95"], [1, 3])
            self.assertIsNone(results["rf_mse"]["relative_pct"])
        for term in ("事后统计", "同一教师内", "4B 评估教师", "9B 评估教师", "t = 0.2、0.5、0.8",
                     "95% CI", "未定义", "-25%", "+10%"):
            self.assertIn(term, text)
        self.assertNotIn("开发预览", text)

    def test_missing_strict_preview_and_no_overwrite(self):
        for teacher in (4, 9):
            for arm in ("a4_mix", "v4_mix"):
                for seed in (681, 682):
                    self.write_run(teacher, arm, seed)
        missing = self.root / "alignment/t9/v4_mix_s682_800.jsonl"
        missing.rename(missing.with_suffix(".partial"))
        self.assertIn(str(missing.relative_to(self.root)), self.cli_error(*self.args))
        self.assertFalse(self.out.exists())
        args = [*self.args, "--allow-partial"]
        with redirect_stdout(io.StringIO()):
            cross.main(args)
        files = {p.name: p.read_bytes() for p in self.out.iterdir()}
        self.assertEqual(set(files), {"cross_teacher.md", "cross_teacher.json"})
        report = json.loads(files["cross_teacher.json"])
        self.assertFalse(report["complete"])
        self.assertEqual(report["missing"].count(str(missing.relative_to(self.root))), 1)
        done = [r for r in report["comparisons"] if r["results"] is not None]
        self.assertEqual([(r["teacher"], r["pair"]) for r in done], [(4, "a4_mix-v4_mix")])
        for row in report["comparisons"]:
            self.assertEqual(bool(row["missing"]), row["results"] is None)
        self.assertIn("开发预览 · 已完成 1/20", files["cross_teacher.md"].decode())
        self.assertIn("已存在", self.cli_error(*args))
        self.assertEqual(files, {p.name: p.read_bytes() for p in self.out.iterdir()})
        empty = self.root / "empty"
        empty.mkdir()
        self.assertIn("已存在", self.cli_error(*args, "--out", str(empty)))
        self.assertFalse(list(empty.iterdir()))

    def test_corrupt_files_never_treated_as_missing(self):
        for change in (dict(noise_seed=0), dict(hid_sum=999), dict(vel_mse=float("nan")),
                       dict(source_sha256="wrong"), dict(teacher=9)):
            with self.subTest(change=change):
                path = self.write_run(4, "a4_mix", 681, **change)
                with self.assertRaisesRegex(ValueError, path.name):
                    cross.build_report(self.root, self.holdout, allow_partial=True)
        path.write_text("")
        self.assertIn("incomplete", self.cli_error(*self.args, "--allow-partial"))
        self.assertFalse(self.out.exists())

    def test_teacher_metadata_must_match_within_teacher(self):
        self.write_run(4, "a4_mix", 681)
        for key, value in (("teacher_sha256", "other"), ("teacher_hidden", {"student": "other"}), ("batch", 1)):
            with self.subTest(key=key):
                self.write_run(4, "v4_mix", 681, **{key: value})
                with self.assertRaisesRegex(ValueError, f"changed {key}"):
                    cross.build_report(self.root, self.holdout, allow_partial=True)

    def test_reject_changed_student_or_inputs_across_teachers(self):
        self.write_run(4, "a4_mix", 681)
        for change, reason in ((dict(model_sha256="different"), "model_sha256"),
                               (dict(cache_manifest_sha256="different"), "缓存"),
                               (dict(cache_sha256="different"), "缓存")):
            with self.subTest(change=change):
                self.write_run(9, "a4_mix", 681, **change)
                with self.assertRaisesRegex(ValueError, reason):
                    cross.build_report(self.root, self.holdout, allow_partial=True)

    def test_paths_are_local_only(self):
        for arg, value in (("--root", "s3://bucket/dir"), ("--holdout", "https://example.org/holdout"),
                           ("--out", "//server/share")):
            with self.subTest(arg=arg):
                self.assertIn("仅接受本地路径", self.cli_error(*self.args, arg, value, "--allow-partial"))
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
