"""仅用临时目录中的模拟 AI 观察验证同轮复评和跨轮诊断。"""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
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

from scripts import stage7_bridge_stats as bridge, stage7_candidate_review as review  # noqa: E402


ARMS = ("v4_mix", "n4_mix", "rf_mix")
MODELS = ("base", "full", *(f"{arm}_s{s}_2400" for arm in ARMS for s in (683, 684)))
PRIMARY = "n4_mix-full"


def jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def fixture(root, grades=lambda model, cat, i: ("0", "0"), models=MODELS):
    """grades 返回旧轮、复评等级。两轮使用不同盲码和行顺序，不生成或读取图片。"""
    prompts = [dict(prompt_id=f"{cat}-{i:03}", category=cat, difficulty="standard" if i <= 20 else "hard",
                    prompt=f"{cat} example {i}", focus=f"观察局部 {i}")
               for cat in review.CATEGORIES for i in range(1, 41)]
    manifest, rows, original, long = [], [], [], []
    for model in (*models, "pruned", "cloud"):
        for i, (path, entry) in enumerate(review.images.jobs(prompts, model)):
            entry["image_sha256"] = sha256(str(path).encode()).hexdigest()
            old, new = grades(model, entry["category"], i % 80)
            previous = dict(entry, human=False, ai_severity=old, reason="旧轮观察", code=f"{model}-{i}")
            if model in ("base", "full", "pruned", "cloud"):
                original.append(previous)
            else:
                long.append(dict(previous, study_id="b" * 64))
            if model in models:
                manifest.append(entry)
                rows.append(dict(entry, human=False, ai_severity=new, reason="复评观察", study_id="a" * 64,
                                 code=f"new-{len(rows)}", batch=f"B{len(rows) % 16 + 1:03}"))
    folder = root / "review_bridge/report"
    folder.mkdir(parents=True)
    data = jsonl(reversed(rows))
    summary = review.summarize(rows, models, draws=8, seed=9)
    summary["protocol"] = dict(schema=review.SCHEMA, human=False, study_id="a" * 64, draws=8, seed=9,
                               ratings={f"B{i:03}": {} for i in range(1, 17)},
                               observations_sha256=sha256(data).hexdigest(),
                               manifest_sha256=sha256(jsonl(manifest)).hexdigest())
    (folder / "observations.jsonl").write_bytes(data)
    review.blind._write_json(folder / "summary.json", summary)
    for subdir, history in (("ai_review", original), ("review_long/report", long)):
        path = root / subdir / "observations.jsonl"
        path.parent.mkdir(parents=True)
        path.write_bytes(jsonl(history))
    return original, long


class BridgeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_deployment_reuses_references_and_filters_other_long_runs(self):
        models = ("base", "full", *bridge.CAP_MODELS.values())
        _, long = fixture(self.root, models=models)
        (self.root / "review_bridge").rename(self.root / "review_deployment")
        (self.root / "review_long").rename(self.root / "review_extension")
        extra = dict(long[0], model="rv4_mix_s683_2400", image_sha256="c" * 64)
        (self.root / "review_extension/report/observations.jsonl").write_bytes(jsonl([extra, *long]))
        report = bridge.build_report(self.root, deployment=True, draws=10)
        self.assertEqual(report["protocol"]["primary"], "capp31_mix-full")
        self.assertEqual(report["overall"]["n"], 1440)
        self.assertEqual(report["reliability"]["overall"]["n"], 1440)
        self.assertIn("主比较 `capp31_mix` − `full`", bridge.markdown(report))
        self.assertEqual(len(report["overall"]["contrasts"]), 4)

    def test_shared_references_stratified_draws_and_unequal_denominators(self):
        def grades(model, cat, i):
            grade = "0"
            if cat == "people":
                if model == "full":
                    grade = ("3", "2", "0", "3", "NA", "3", "NA", "1")[i % 8]
                if model == "n4_mix_s683_2400":
                    grade = ("1", "0", "3", "3", "2", "NA", "NA", "1")[i % 8]
            elif model.startswith("n4_mix"):
                # 物品在两次生成之间互补，景物在训练种子之间互补。
                parity = i % 2 if cat == "objects" else (i // 2) % 2
                if parity == int("684" in model):
                    grade = "2"
            return "3", grade

        fixture(self.root, grades)
        report = bridge.build_report(self.root, draws=512, bootstrap_seed=87)
        p = report["protocol"]
        self.assertIs(p["human"], False)
        self.assertEqual((p["primary"], p["seeds"], p["generation_seeds"]), (PRIMARY, [683, 684], [812, 813]))
        for scope in ("people", "objects", "scenes", "overall"):
            block = report[scope]
            self.assertEqual(set(block["models"]), set(MODELS))
            n = 240 if scope == "overall" else 80
            self.assertEqual(block["n"], 8 * n)
            self.assertEqual(block["models"]["full"]["n"], n)
            self.assertEqual(set(block["contrasts"]), {f"{a}-{r}" for a in ARMS for r in ("full", "base")})
            for pair in block["contrasts"].values():
                for seed, r in pair["by_seed"].items():
                    self.assertEqual((r["source"], r["target"], r["total"]),
                                     (pair["source"], f"{pair['target']}_s{seed}_2400", n))

        people = report["people"]["contrasts"]
        first, second = people[PRIMARY]["by_seed"].values()
        self.assertEqual((first["paired_n"], first["repairs"], first["new_failures"]), (50, 20, 10))
        self.assertEqual((first["source_na"], first["target_na"], first["both_na"], first["excluded"]),
                         (20, 20, 10, 30))
        self.assertEqual((first["lower"], first["upper"], first["failure_rate_delta"]), (-3 / 8, 1 / 8, -.2))
        self.assertEqual((second["paired_n"], second["repairs"], second["source_na"]), (60, 40, 20))
        mean = people[PRIMARY]["mean"]
        self.assertAlmostEqual(mean["failure_rate_delta"], -13 / 30)
        self.assertEqual((mean["lower"], mean["upper"]), (-9 / 16, -3 / 16))
        self.assertEqual(people["n4_mix-base"]["mean"]["failure_rate_delta"], .25)
        # 按四种提示词直接计算两个比值，参照和目标在每次重抽中的下标相同。
        kinds = np.random.default_rng(87).integers(0, 40, size=(512, 40)) % 4
        x = np.array([-2, 1, 0, 0])[kinds].sum(1) / np.array([2, 2, 0, 1])[kinds].sum(1)
        y = np.array([-2, -1, -1, 0])[kinds].sum(1) / np.array([2, 2, 1, 1])[kinds].sum(1)
        np.testing.assert_allclose(mean["ci95"], np.quantile((x + y) / 2, [.025, .975]))
        for scope in ("objects", "scenes"):
            pair = report[scope]["contrasts"][PRIMARY]
            self.assertEqual(pair["mean"]["ci95"], [.5, .5])
            lo, hi = pair["by_seed"]["683"]["ci95"]
            if scope == "objects":
                self.assertEqual(lo, hi)
            else:
                self.assertLess(lo, hi)
        overall = report["overall"]["contrasts"][PRIMARY]["mean"]
        self.assertAlmostEqual(overall["failure_rate_delta"], (70 / 210 + 40 / 220) / 2)

    def test_diagnostics_use_distinct_images_and_pooled_marginals_only(self):
        def grades(model, cat, i):
            if model in ("base", "full"):
                return [("0", "1"), ("1", "0"), ("0", "3"), ("2", "1"),
                        ("3", "2"), ("NA", "0"), ("1", "NA"), ("NA", "NA")][i % 8]
            return [("3", "0"), ("NA", "1"), ("NA", "2"), ("NA", "NA")][i % 4]

        _, long = fixture(self.root, grades)
        report = bridge.build_report(self.root, draws=16)
        diag = report["reliability"]
        original, recent = diag["by_source"]["ai_review"], diag["by_source"]["review_long"]
        self.assertEqual((original["n"], original["both_judged"], original["both_na"]), (480, 300, 60))
        self.assertEqual((original["judged_to_na"], original["na_to_judged"]), (60, 60))
        self.assertEqual((original["binary_agreement"], original["chance_agreement"]), (.6, .52))
        self.assertAlmostEqual(original["kappa"], 1 / 6)
        self.assertEqual((recent["n"], recent["both_judged"], recent["judged_rate_delta"]), (1440, 360, .5))
        self.assertEqual((recent["binary_agreement"], recent["kappa"]), (0, 0))
        all_images = diag["overall"]
        self.assertEqual((all_images["n"], all_images["old_judged"], all_images["new_judged"]), (1920, 720, 1440))
        self.assertEqual((all_images["judged_to_na"], all_images["na_to_judged"], all_images["both_na"]),
                         (60, 780, 420))
        self.assertEqual([all_images[k] for k in ("both_pass", "pass_to_fail", "fail_to_pass", "both_fail")],
                         [120, 60, 420, 60])
        self.assertAlmostEqual(all_images["binary_agreement"], 3 / 11)
        self.assertAlmostEqual(all_images["kappa"], -5 / 39)
        path = self.root / "review_long/report/observations.jsonl"
        path.write_bytes(jsonl(dict(row, ai_severity="NA") for row in reversed(long)))
        changed = bridge.build_report(self.root, draws=16)
        self.assertNotEqual(changed["reliability"]["overall"], all_images)
        for scope in ("people", "objects", "scenes", "overall"):
            self.assertEqual(changed[scope], report[scope])

    def test_jointly_valid_draws_zero_denominators_and_constant_grades(self):
        def grades(model, cat, i):
            if model in ("base", "full"):
                return "1", "NA" if cat == "scenes" else "0"
            if model == "n4_mix_s683_2400" and (cat == "objects" or (cat == "people" and i // 2 == 0)):
                return "NA", "2"
            if model == "n4_mix_s684_2400" and cat == "people" and i // 2 == 1:
                return "NA", "0"
            return "NA", "NA"

        fixture(self.root, grades)
        report = bridge.build_report(self.root, draws=500, bootstrap_seed=7)
        indices = np.random.default_rng(7).integers(0, 40, size=(500, 40))
        valid = ((indices == 0).any(axis=1) & (indices == 1).any(axis=1)).sum()
        people = report["people"]["contrasts"][PRIMARY]["mean"]
        self.assertEqual((people["valid_draws"], people["ci95"]), (valid, [.5, .5]))
        for cat in ("objects", "scenes"):
            pair = report[cat]["contrasts"][PRIMARY]
            for r in (pair["by_seed"]["684"], pair["mean"]):
                self.assertEqual((r["failure_rate_delta"], r["ci95"], r["valid_draws"]), (None, None, 0))
        scenes = report["scenes"]["contrasts"][PRIMARY]["mean"]
        self.assertEqual((scenes["lower"], scenes["upper"]), (-1, 1))
        diag = report["reliability"]["by_source"]
        self.assertEqual(diag["ai_review"]["binary_agreement"], 1)
        self.assertIsNone(diag["ai_review"]["kappa"])
        self.assertEqual(diag["review_long"]["both_judged"], 0)
        self.assertIsNone(diag["review_long"]["binary_agreement"])
        self.assertIsNone(diag["review_long"]["kappa"])
        self.assertIn("无 | 无", bridge.markdown(report))
        json.dumps(report, allow_nan=False)

    def test_all_na_reports_undefined_primary_without_imputing_grades(self):
        fixture(self.root, lambda *args: ("NA", "NA"))
        report = bridge.build_report(self.root, draws=8)
        mean = report["overall"]["contrasts"][PRIMARY]["mean"]
        self.assertEqual((mean["failure_rate_delta"], mean["ci95"], mean["valid_draws"]), (None, None, 0))
        self.assertEqual((mean["lower"], mean["upper"]), (-1, 1))
        diag = report["reliability"]["overall"]
        self.assertEqual((diag["both_na"], diag["both_judged"], diag["kappa"]), (1920, 0, None))
        text = bridge.markdown(report)
        self.assertIn("683、684 没有共同可判图", text)
        self.assertNotIn("无 个百分点", text)
        json.dumps(report, allow_nan=False)

    def test_reject_missing_duplicate_misaligned_or_invalid_history(self):
        original, long = fixture(self.root)
        path = self.root / "ai_review/observations.jsonl"
        for changes, error in [
            ({"image_sha256": "f" * 64}, "摘要"), ({"model": "full"}, "元数据"),
            ({"seed": 812.0}, "元数据"), ({"prompt_id": "people-002"}, "元数据"),
            ({"focus": "变更"}, "元数据"), ({"image_path": "other.png"}, "元数据"),
            ({"human": True}, "AI 观察"), ({"ai_severity": 2}, "等级"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                path.write_bytes(jsonl([original[0] | changes, *original[1:]]))
                bridge.build_report(self.root, draws=4)
        path.write_bytes(jsonl([*original, dict(original[0], model="pruned")]))
        with self.assertRaisesRegex(ValueError, "重复"):
            bridge.build_report(self.root, draws=4)
        path.write_bytes(jsonl(original))
        path = self.root / "review_long/report/observations.jsonl"
        for rows, error in [(long[1:], "缺少"), (long + [long[0]], "重复"),
                            ([dict(long[0], study_id="a" * 64), *long[1:]], "轮次"),
                            ([original[0], *long[1:]], "摘要")]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                path.write_bytes(jsonl(rows))
                bridge.build_report(self.root, draws=4)

    def test_verify_bridge_before_output(self):
        fixture(self.root)
        path = self.root / "review_bridge/report/observations.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            bridge.build_report(self.root, draws=8)
        out = self.root / "bad"
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bridge.main(["--root", str(self.root), "--out", str(out)])
        self.assertFalse(out.exists())
        for models, error in [(MODELS[:-1], "rf_mix_s684_2400"), ((*MODELS, "other"), "恰好")]:
            root = self.root / str(len(models))
            fixture(root, models=models)
            with self.assertRaisesRegex(ValueError, error):
                bridge.build_report(root, draws=8)
        for settings in (dict(draws=0), dict(bootstrap_seed=-1)):
            with self.assertRaisesRegex(ValueError, "重抽"):
                bridge.build_report(self.root, **settings)

    def test_cli_chinese_report_and_independent_output(self):
        fixture(self.root)
        out = self.root / "stats"
        args = ["--root", str(self.root), "--draws", "16", "--bootstrap-seed", "23", "--out"]
        with redirect_stdout(io.StringIO()):
            bridge.main([*args, str(out)])
        files = {p.name: p.read_bytes() for p in out.iterdir()}
        self.assertEqual(set(files), {"bridge_stats.md", "bridge_stats.json"})
        report = json.loads(files["bridge_stats.json"])
        self.assertEqual((report["protocol"]["draws"], report["protocol"]["bootstrap_seed"]), (16, 23))
        text = files["bridge_stats.md"].decode()
        self.assertEqual(text, bridge.markdown(report))
        for phrase in ("主比较 `n4_mix` − `full`", "1,920 张", "等权", "极端缺失", "人物", "物品",
                       "景物与建筑", "Cohen κ", "不合并打分", "不能替代人工评审"):
            self.assertIn(phrase, text)
        link = self.root / "alias"
        link.symlink_to(self.root / "ai_review", target_is_directory=True)
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "absent")
        for forbidden in (out, dangling, link / "nested", self.root / "review_bridge/report/new",
                          self.root / "ai_review/new", self.root / "review_long/report/new"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bridge.main([*args, str(forbidden)])
            if forbidden != out:
                self.assertFalse(forbidden.exists())
        self.assertEqual(files, {p.name: p.read_bytes() for p in out.iterdir()})


if __name__ == "__main__":
    unittest.main()
