"""仅用临时目录中的模拟候选报告验证三状态配对诊断。"""

from contextlib import redirect_stderr, redirect_stdout
import io
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tests"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from scripts import stage7_paired_structure as paired, stage7_visibility as visibility  # noqa: E402
from test_stage7_paired_structure import ARMS, CAPACITY, CONTRAST, fixture, write_export  # noqa: E402


class VisibilityTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "report"

    def test_all_cells_seed_weights_and_reference_intervals(self):
        cases = [(0, 1), (1, 2), (1, "NA"), (3, 0), (2, 3),
                 (2, "NA"), ("NA", 1), ("NA", 3), ("NA", "NA"), (3, 1)]

        def grade(arm, seed, cat, i):
            return (cases[i % 10] if seed == 683 else (0, 3))[ARMS.index(arm)]

        fixture(self.source, grade)
        settings = dict(arms=ARMS, draws=512, bootstrap_seed=87)
        report = visibility.build_report(self.source, **settings)
        reference = paired.build_report([self.source], **settings)
        self.assertEqual(report["sources"], reference["sources"])
        people = report["people"]
        source, target = people["arms"].values()
        self.assertEqual(source["n"], 160)
        self.assertEqual(source["counts"], {"0/1": 104, "2/3": 32, "NA": 24})
        self.assertEqual(target["rates"], {"0/1": .2, "2/3": .65, "NA": .15})
        pair = people["contrasts"][CONTRAST]
        self.assertEqual(pair["by_seed"]["683"]["transitions"], [[8, 8, 8], [16, 8, 8], [8, 8, 8]])
        mean = pair["mean"]
        self.assertEqual(mean["transitions"], [[8, 88, 8], [16, 8, 8], [8, 8, 8]])
        self.assertEqual(mean["delta"], {"0/1": -.45, "2/3": .45, "NA": 0})
        self.assertEqual(mean["severe_components"], {"joint": .45, "involving_na": 0})
        common = mean["common"]
        self.assertEqual((common["paired_n"], common["coverage"]), (120, .75))
        self.assertEqual(common["failure_rate_delta"], .4)  # (-8/40 + 80/80) / 2

        # 每种提示词含两张图，第二个训练种子每次重抽恒有 80 对 0/1→2/3。
        kinds = np.random.default_rng(87).integers(0, 40, (512, 40)) % 5
        changes = np.array([[-1, 1, 0], [0, -1, 1], [0, -1, 1], [1, 1, -2], [1, -1, 0]])
        samples = (changes[kinds].sum(axis=1) + [-80, 80, 0]) / 160
        for i, state in enumerate(("0/1", "2/3", "NA")):
            np.testing.assert_allclose(mean["ci95"][state], np.quantile(samples[:, i], [.025, .975]))
        for scope in paired.LABELS:
            old = reference[scope]["contrasts"][CONTRAST]
            new = report[scope]["contrasts"][CONTRAST]
            for k in ("mean", "683", "684"):
                a = old[k] if k == "mean" else old["by_seed"][k]
                b = (new[k] if k == "mean" else new["by_seed"][k])["common"]
                for field in ("failure_rate_delta", "ci95", "valid_draws"):
                    self.assertEqual(a[field], b[field])

    def test_strata_and_paired_training_and_generation_seeds(self):
        def grade(arm, seed, cat, i):
            if arm == ARMS[0]:
                return 0
            if cat == "people":
                return 2 if (i // 2) % 2 == seed - 683 else "NA"
            if cat == "objects":
                return 1 if i % 2 else "NA"
            return 3 if i % 2 else 1

        fixture(self.source, grade)
        report = visibility.build_report(self.source, arms=ARMS)
        p = report["protocol"]
        self.assertEqual((p["draws"], p["bootstrap_seed"], p["generation_seeds"]), (10000, 83011, [812, 813]))
        expected = dict(people=(-1, .5, .5), objects=(-.5, 0, .5), scenes=(-.5, .5, 0),
                        overall=(-2 / 3, 1 / 3, 1 / 3))
        for scope, deltas in expected.items():
            pair = report[scope]["contrasts"][CONTRAST]
            for state, expected_delta in zip(("0/1", "2/3", "NA"), deltas):
                self.assertEqual(pair["mean"]["delta"][state], expected_delta)
                self.assertEqual(pair["mean"]["ci95"][state], [expected_delta, expected_delta])
        for row in report["people"]["contrasts"][CONTRAST]["by_seed"].values():
            low, high = row["ci95"]["NA"]
            self.assertLess(low, .5)
            self.assertGreater(high, .5)

    def test_all_na_and_zero_or_sparse_joint_denominators(self):
        def grade(arm, seed, cat, i):
            if cat == "people" and i // 2 == seed - 683:
                return (0, 2)[ARMS.index(arm)] if seed == 683 else (2, 1)[ARMS.index(arm)]
            if cat == "objects":
                return (2, 0 if seed == 683 else "NA")[ARMS.index(arm)]
            return "NA"

        fixture(self.source, grade)
        report = visibility.build_report(self.source, arms=ARMS, draws=500, bootstrap_seed=7)
        ids = np.random.default_rng(7).integers(0, 40, (500, 40))
        valid = ((ids == 0).any(axis=1) & (ids == 1).any(axis=1)).sum()
        people = report["people"]["contrasts"][CONTRAST]["mean"]["common"]
        self.assertEqual((people["valid_draws"], people["ci95"]), (valid, [0, 0]))
        objects = report["objects"]["contrasts"][CONTRAST]["mean"]
        self.assertEqual(objects["common"]["coverage"], .5)
        self.assertEqual(objects["delta"], {"0/1": .5, "2/3": -1, "NA": .5})
        self.assertEqual(objects["ci95"]["NA"], [.5, .5])
        scenes = report["scenes"]
        self.assertEqual(scenes["arms"][ARMS[0]]["rates"], {"0/1": 0, "2/3": 0, "NA": 1})
        row = scenes["contrasts"][CONTRAST]["mean"]
        self.assertEqual(row["transitions"], [[0, 0, 0], [0, 0, 0], [0, 0, 160]])
        self.assertEqual(row["common"]["coverage"], 0)
        self.assertTrue(all(ci == [0, 0] for ci in row["ci95"].values()))
        for common in (objects["common"], row["common"]):
            self.assertEqual((common["failure_rate_delta"], common["ci95"], common["valid_draws"]), (None, None, 0))
        self.assertIn("0 / 160（0.00%） | 无", visibility.markdown(report))
        json.dumps(report, allow_nan=False)

    def test_balanced_na_can_reverse_direction_and_single_seed_subset(self):
        cases = [(2, 0), (0, "NA"), (1, "NA"), ("NA", 2), ("NA", 3)]
        fixture(self.source, lambda arm, seed, cat, i: cases[i % 5][ARMS.index(arm)])
        report = visibility.build_report(self.source, arms=ARMS, seeds=(684,), draws=128)
        pair = report["overall"]["contrasts"][CONTRAST]
        self.assertIsNone(pair["mean"])
        row = pair["by_seed"]["684"]
        self.assertEqual(row["n"], 240)
        self.assertEqual(row["delta"], {"0/1": -.2, "2/3": .2, "NA": 0})
        self.assertEqual(row["common"]["failure_rate_delta"], -1)
        self.assertEqual(row["severe_components"], {"joint": -.2, "involving_na": .4})
        self.assertIn("两项反向，涉及 NA 项较大", row["diagnostic"])
        self.assertIn("单训练种子演示", visibility.markdown(report))

    def test_cli_all_contrasts_and_output_guards(self):
        fixture(self.source, lambda arm, *_: (1, 2, "NA", 3)[CAPACITY.index(arm)],
                arms=CAPACITY, seeds=(681, 682), steps=800)
        out = self.root / "visibility"
        args = ["--report", str(self.source), "--arms", *CAPACITY, "--seeds", "681", "682",
                "--steps", "800", "--draws", "64", "--out"]
        with redirect_stdout(io.StringIO()):
            visibility.main([*args, str(out)])
        files = {p.name: p.read_bytes() for p in out.iterdir()}
        self.assertEqual(set(files), {"visibility.md", "visibility.json"})
        report = json.loads(files["visibility.json"])
        self.assertEqual(report["protocol"]["states"], ["0/1", "2/3", "NA"])
        self.assertIs(report["protocol"]["human"], False)
        self.assertIs(report["protocol"]["exploratory"], True)
        for scope in paired.LABELS:
            block = report[scope]
            self.assertEqual(list(block["contrasts"]), [f"{b}-{a}" for a, b in combinations(CAPACITY, 2)])
            for contrast in block["contrasts"].values():
                src, dst = (block["arms"][contrast[k]] for k in ("source", "target"))
                row = contrast["mean"]
                matrix = np.array(row["transitions"])
                self.assertEqual(matrix.sum(1).tolist(), list(src["counts"].values()))
                self.assertEqual(matrix.sum(0).tolist(), list(dst["counts"].values()))
                self.assertEqual(sum(row["delta"].values()), 0)
        text = files["visibility.md"].decode()
        self.assertEqual(text, visibility.markdown(report))
        for phrase in ("探索性", "全部原图", "不赋值", "等权", "不能推断训练方差", "剪枝恢复", "3×3", "覆盖率",
                       "总体", "人物", "物品", "景物与建筑"):
            self.assertIn(phrase, text)
        link = self.root / "alias"
        link.symlink_to(self.source, target_is_directory=True)
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "absent")
        for forbidden in (out, self.source, self.source / "new", link / "new", dangling):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                visibility.main([*args, str(forbidden)])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            visibility.main([*args, str(self.root / "other"), "--report", str(self.source)])
        self.assertFalse((self.root / "other").exists())
        self.assertFalse((self.source / "new").exists())
        self.assertEqual(files, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_reject_invalid_settings_missing_runs_and_damaged_exports(self):
        for settings in (dict(arms=["one"]), dict(arms=["a", "a"]), dict(arms=["a", "b-c"]), dict(steps=0),
                         dict(seeds=[-1]), dict(seeds=[1, 1]), dict(seeds=[1, 2, 3]), dict(draws=0),
                         dict(bootstrap_seed=-1)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                visibility.build_report(self.source, **settings)
        rows, summary = fixture(self.source, lambda *args: 1, seeds=(683,))
        with self.assertRaisesRegex(ValueError, "缺少指定模型"):
            visibility.build_report(self.source, arms=ARMS)
        path = self.source / "observations.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        out = self.root / "bad"
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
            visibility.main(["--report", str(self.source), "--arms", *ARMS, "--seeds", "683", "--out", str(out)])
        self.assertIn("SHA-256", stderr.getvalue())
        self.assertFalse(out.exists())
        for change, message in ((dict(study_id="b" * 64), "轮次"), (dict(ai_severity="NA"), "复算")):
            write_export(self.source, [rows[0] | change, *rows[1:]], summary)
            with self.assertRaisesRegex(ValueError, message):
                visibility.build_report(self.source, arms=ARMS, seeds=(683,))


if __name__ == "__main__":
    unittest.main()
