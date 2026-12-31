"""CPU-only paired structure tests using synthetic candidate-review exports."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stage7_candidate_review as review, stage7_paired_structure as paired  # noqa: E402


ARMS = ("v4_mix", "n4_mix")
MIX = (*ARMS, "rf_mix")
CAPACITY = ("capp_mix", "capf_mix", "capd_mix", "capp31_mix")
CONTRAST = "n4_mix-v4_mix"


def jsonl(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()


def write_export(folder, rows, summary):
    data = jsonl(rows)
    (folder / "observations.jsonl").write_bytes(data)
    summary["protocol"]["observations_sha256"] = hashlib.sha256(data).hexdigest()
    review.blind._write_json(folder / "summary.json", summary)


def fixture(folder, grade, *, arms=ARMS, seeds=(683, 684), steps=2400):
    folder.mkdir()
    prompts = [dict(prompt_id=f"{cat}-{i:03}", category=cat, difficulty="standard" if i <= 20 else "hard",
                    prompt=f"{cat} example {i}", focus=f"观察局部 {i}")
               for cat in review.CATEGORIES for i in range(1, 41)]
    study = hashlib.sha256(folder.name.encode()).hexdigest()
    models, manifest, rows = [], [], []
    for arm in arms:
        for seed in seeds:
            model = f"{arm}_s{seed}_{steps}"
            models.append(model)
            for i, (path, row) in enumerate(review.images.jobs(prompts, model)):
                row["image_sha256"] = hashlib.sha256(str(path).encode()).hexdigest()
                manifest.append(row)
                level = grade(arm, seed, row["category"], i % 80)
                rows.append(dict(row, ai_severity=str(level), human=False, study_id=study,
                                 code=f"abc-{len(rows):03}", batch="B001", reason="局部观察"))
    rows.reverse()
    summary = review.summarize(rows, models, draws=32, seed=21)
    summary["protocol"] = dict(schema=review.SCHEMA, study_id=study, human=False, ratings={"B001": {}},
                               draws=32, seed=21, manifest_sha256=hashlib.sha256(jsonl(manifest)).hexdigest())
    write_export(folder, rows, summary)
    return rows, summary


class PairedTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "report"

    def test_long_shared_prompts_fixed_generations_and_strata(self):
        def grade(arm, seed, cat, i):
            if arm != "n4_mix":
                return 0
            if cat == "people":
                return 3 if (i // 2) % 2 == seed - 683 else 0
            return 2 if cat == "objects" and i % 2 == 0 else 1

        other = self.root / "other"
        fixture(self.source, grade, arms=MIX, seeds=(683,))
        fixture(other, grade, arms=MIX, seeds=(684,))
        report = paired.build_report([other, self.source])
        p = report["protocol"]
        self.assertEqual((p["steps"], p["arms"], p["seeds"]), (2400, list(MIX), [683, 684]))
        self.assertEqual((p["generation_seeds"], p["draws"]), ([812, 813], 10000))
        for scope, expected in (("people", .5), ("objects", .5), ("scenes", 0), ("overall", 1 / 3)):
            contrast = report[scope]["contrasts"][CONTRAST]
            mean = contrast["mean"]
            self.assertAlmostEqual(mean["failure_rate_delta"], expected)
            np.testing.assert_allclose(mean["ci95"], [expected, expected])
            self.assertEqual(mean["valid_draws"], 10000)
            for row in contrast["by_seed"].values():
                self.assertEqual(row["paired_n"], 240 if scope == "overall" else 80)
                if scope == "people":
                    self.assertLess(row["ci95"][0], .5)
                    self.assertGreater(row["ci95"][1], .5)
                if scope == "objects":
                    self.assertEqual(row["ci95"], [.5, .5])
        text = paired.markdown(report)
        self.assertIn("不能推断训练方差", text)
        self.assertIn("等权 | +33.33", text)
        self.assertIn("不同轮次", text)

    def test_equal_weight_with_unequal_denominators_and_one_sided_na(self):
        # Each block has two repairs, one new failure, one shared pass and one shared failure.
        cases = [(3, 1), (2, 0), (0, 3), (3, 3), ("NA", 2), (3, "NA"), ("NA", "NA"), (1, 1)]

        def grade(arm, seed, cat, i):
            return (cases[i % 8] if seed == 683 else (0, 2))[ARMS.index(arm)]

        fixture(self.source, grade)
        report = paired.build_report([self.source], arms=ARMS, draws=512, bootstrap_seed=87)
        contrast = report["people"]["contrasts"][CONTRAST]
        a, b = contrast["by_seed"].values()
        self.assertEqual((a["paired_n"], a["repairs"], a["new_failures"]), (50, 20, 10))
        self.assertEqual((a["source_na"], a["target_na"], a["both_na"], a["excluded"]), (20, 20, 10, 30))
        self.assertEqual((a["source_failure_rate"], a["target_failure_rate"], a["failure_rate_delta"]), (.6, .4, -.2))
        self.assertEqual((a["lower"], a["upper"]), (-3 / 8, 1 / 8))
        self.assertEqual((b["paired_n"], b["failure_rate_delta"]), (80, 1))
        mean = contrast["mean"]
        self.assertEqual((mean["failure_rate_delta"], mean["lower"], mean["upper"]), (.4, 5 / 16, 9 / 16))
        # Direct calculation from each of the four prompt types, keeping both generations together.
        kinds = np.random.default_rng(87).integers(0, 40, size=(512, 40)) % 4
        numerator = np.array([-2, 1, 0, 0])[kinds].sum(axis=1)
        denominator = np.array([2, 2, 0, 1])[kinds].sum(axis=1)
        expected = np.quantile((numerator / denominator + 1) / 2, [.025, .975])
        np.testing.assert_allclose(mean["ci95"], expected)
        self.assertEqual(report["overall"]["contrasts"][CONTRAST]["mean"]["failure_rate_delta"], .4)

    def test_jointly_valid_draws_and_zero_denominators(self):
        def grade(arm, seed, cat, i):
            if cat == "people" and i // 2 == seed - 683:
                return (0, 2)[ARMS.index(arm)] if seed == 683 else (2, 1)[ARMS.index(arm)]
            if cat == "objects" and seed == 683:
                return 0
            return "NA"

        fixture(self.source, grade)
        report = paired.build_report([self.source], arms=ARMS, draws=800, bootstrap_seed=7)
        contrast = report["people"]["contrasts"][CONTRAST]
        ids = np.random.default_rng(7).integers(0, 40, (800, 40))
        joint = ((ids == 0).any(axis=1) & (ids == 1).any(axis=1)).sum()
        self.assertEqual(contrast["mean"]["valid_draws"], joint)
        self.assertEqual(contrast["mean"]["ci95"], [0, 0])
        for row in contrast["by_seed"].values():
            self.assertGreater(row["valid_draws"], joint)
        for cat in ("objects", "scenes"):
            data = report[cat]["contrasts"][CONTRAST]
            for row in (data["mean"], data["by_seed"]["684"]):
                self.assertEqual((row["failure_rate_delta"], row["ci95"], row["valid_draws"]), (None, None, 0))
        mean = report["scenes"]["contrasts"][CONTRAST]["mean"]
        self.assertEqual((mean["lower"], mean["upper"]), (-1, 1))
        self.assertIn("无 | 无", paired.markdown(report))
        json.dumps(report, allow_nan=False)

    def test_verify_digest_manifest_and_source_statistics(self):
        rows, summary = fixture(self.source, lambda *args: 0)
        path = self.source / "observations.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            paired.build_report([self.source], arms=ARMS)
        for changes, error in [
            (dict(image_sha256="f" * 64), "manifest_sha256"),
            (dict(ai_severity="2"), "复算"),
            (dict(human=True), "AI 观察"),
            (dict(ai_severity=2), "AI 观察"),
            (dict(study_id="b" * 64), "AI 观察"),
            (dict(seed=814), "生成种子"),
            (dict(category="people"), "提示词"),
            (dict(focus="变更"), "观察重点"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                write_export(self.source, [rows[0] | changes, *rows[1:]], summary)
                paired.build_report([self.source], arms=ARMS)
        for bad, error in ((rows[1:], "缺少"), (rows + [rows[0]], "重复")):
            write_export(self.source, bad, summary)
            with self.assertRaisesRegex(ValueError, error):
                paired.build_report([self.source], arms=ARMS)
        summary["objects"]["comparisons"][0]["ci95"] = [-1, 1]
        write_export(self.source, rows, summary)
        with self.assertRaisesRegex(ValueError, "复算"):
            paired.build_report([self.source], arms=ARMS)

    def test_missing_duplicate_or_unpaired_runs(self):
        fixture(self.source, lambda *args: 1, seeds=(683,))
        with self.assertRaisesRegex(ValueError, "n4_mix_s684_2400"):
            paired.build_report([self.source], arms=ARMS)
        with self.assertRaisesRegex(ValueError, "重复"):
            paired.build_report([self.source, self.source], arms=ARMS)
        with self.assertRaisesRegex(ValueError, "步数"):
            paired.build_report([self.source], arms=ARMS, steps=800)
        other = self.root / "other"
        rows, summary = fixture(other, lambda *args: 0, seeds=(684,))
        for row in rows:
            row["prompt"] += " different"
        write_export(other, rows, summary)
        with self.assertRaisesRegex(ValueError, "提示词、类别"):
            paired.build_report([self.source, other], arms=ARMS)
        for kwargs in (dict(seeds=[681, 681]), dict(seeds=[-1]), dict(seeds=[681, 682, 683]),
                       dict(arms=["a", "a"]), dict(arms=["one"]), dict(steps=0),
                       dict(draws=0), dict(bootstrap_seed=-2)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                paired.build_report([], **kwargs)

    def test_capacity_cli_and_output_protection(self):
        fixture(self.source, lambda arm, *_: CAPACITY.index(arm), arms=CAPACITY, seeds=(681, 682), steps=800)
        out = self.root / "capacity"
        args = ["--reports", str(self.source), "--plan", "capacity", "--draws", "64", "--out"]
        with redirect_stdout(io.StringIO()):
            paired.main([*args, str(out)])
        original = {p.name: p.read_bytes() for p in out.iterdir()}
        self.assertEqual(set(original), {"paired_structure.md", "paired_structure.json"})
        report = json.loads(original["paired_structure.json"])
        self.assertEqual(original["paired_structure.md"].decode(), paired.markdown(report))
        p = report["protocol"]
        self.assertEqual((p["arms"], p["seeds"], p["steps"]), (list(CAPACITY), [681, 682], 800))
        self.assertEqual(len(report["overall"]["models"]), 8)
        pairs = report["overall"]["contrasts"]
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs["capp31_mix-capp_mix"]["mean"]["ci95"], [1, 1])
        self.assertEqual(pairs["capd_mix-capf_mix"]["by_seed"]["682"]["new_failures"], 240)
        self.assertIn("剪枝恢复", paired.markdown(report))
        link = self.root / "link"
        link.symlink_to(self.root / "not-created")
        for forbidden in (out, link, self.source, self.source / "nested"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                paired.main([*args, str(forbidden)])
        self.assertFalse((self.source / "nested").exists())
        self.assertEqual(original, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_single_seed_cli_matches_review_and_never_substitutes_a_seed(self):
        rows, summary = fixture(self.source, lambda arm, seed, cat, i: review.GRADES[(i + MIX.index(arm)) % 5],
                                arms=MIX, seeds=(681,), steps=800)
        out = self.root / "demo"
        args = ["--report", str(self.source), "--arms", *ARMS, "--steps", "800",
                "--draws", "32", "--bootstrap-seed", "21", "--out", str(out)]
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            paired.main([*args, "--seeds", "681", "682"])
        self.assertFalse(out.exists())
        with redirect_stdout(io.StringIO()):
            paired.main([*args, "--seeds", "681"])
        report = json.loads((out / "paired_structure.json").read_text(encoding="utf-8"))
        self.assertIn("单训练种子演示", paired.markdown(report))
        self.assertEqual(report["sources"][0]["summary_sha256"], review.images.digest(self.source / "summary.json"))
        for cat in (*review.CATEGORIES, "overall"):
            contrast = report[cat]["contrasts"][CONTRAST]
            self.assertIsNone(contrast["mean"])
            row = contrast["by_seed"]["681"]
            ref = summary[cat]["comparisons"][0]
            for key in ("paired_n", "failure_rate_delta", "ci95", "lower", "upper", "repairs", "new_failures"):
                self.assertEqual(row[key], ref[key])
        write_export(self.source, rows[::-1], summary)
        reversed_rows = paired.build_report([self.source], arms=ARMS, steps=800, seeds=(681,),
                                            draws=32, bootstrap_seed=21)
        self.assertEqual(reversed_rows["overall"], report["overall"])


if __name__ == "__main__":
    unittest.main()
