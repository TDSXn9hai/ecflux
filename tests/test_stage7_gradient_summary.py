"""Exercise the summary against in-memory Stage 7 receipts and raw JSONL."""

import csv
import io
import json
from pathlib import Path
import stat
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stage7_gradient_summary as summary  # noqa: E402


def fixture(arm, seed, steps):
    mix = arm.endswith("_mix")
    legacy = arm == "legacy"
    hid, attn = arm != "a4_mix", arm != "h4_mix"
    h, a = (.5, .1) if legacy else (.1, .12)
    probes = [0, 150, 300, 500, 650, 799] if steps == 800 else [0, 450, 900, 1500, 1950, 2399]
    cfg = dict(
        seed=seed, student="outputs/stage5_apra/main/pruned", timesteps={"mode": "uniform", "shift": 1},
        paths=dict(teacher_pipeline="weights/FLUX.2-klein-base-" + ("4B" if mix else "9B")),
        teacher=dict(mode="online", embeds_key="prompt_embeds" if mix else "teacher_prompt_embeds"),
        data=dict(mode="cache", cache_dirs=["data/cache/stage7_A"] + (["data/cache/stage7_B"] if mix else []),
                  resolution=512, max_sequence_length=512, max_samples=None, mix_ratios=None),
        train=dict(max_steps=steps, paired_order=True, micro_batch_size=4, global_batch_size=64),
        distill=dict(robust=False, use_vel=True, use_hid=hid, use_attn=attn, lambda_gt=0, lambda_vel=1,
                     lambda_hid=h, lambda_attn=a, hidden_kind="cos" if legacy else "relations",
                     attn_kind="fro" if legacy else "spatial", progressive=True, ramp_start=steps // 8,
                     ramp_end=probes[3], grad_diagnostics={"steps": probes}, attn_k=2,
                     student_hidden_layers=["double:3", "double:4", "single:11"], teacher_hidden_layers="auto",
                     attn_head_mode="mean", attn_reduction="mean", attn_query_stride=2),
    )
    if mix:
        cfg["data"]["fixed_mix_seed"] = 20261228
    last = f"step={steps-1} loss_vel=0.2 w_vel=1 w_hid={h if hid else 0} w_attn={a if attn else 0}"
    last += (" loss_hid=0.01" if hid else "") + (" loss_attn=0.05" if attn else "")
    lines = []
    for i, (step, scale) in enumerate(zip(probes, [0, .125, .5, 1, 1, 1])):
        wh, wa = (h * scale if hid else 0), (a * scale if attn else 0)
        row = dict(step=step, rank=0, microbatch=0, params=["x_embedder.weight"],
                   weights=dict(vel=1, hid=wh, attn=wa),
                   norm=dict(vel=8 if legacy else 4, hid=i if wh else None, attn=.5 if wa else None),
                   status=dict(vel="ok", hid="ok" if wh else "inactive", attn="ok" if wa else "inactive"),
                   cos=dict(vel_hid=-.25 if wh else None, vel_attn=0 if wa else None,
                            hid_attn=.125 if wh and wa else None))
        lines.append(json.dumps(row))
    return {"complete.json": json.dumps({"sha256": "b" * 64, "last_step": last}),
            "run_config.json": json.dumps({"config": cfg}), "grad_diagnostics.jsonl": "\n".join(lines),
            "final/model.safetensors": 5_782_715_512, "final/prune_spec.json": 300}


class GradientSummaryTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("mock-stage7")
        self.files, self.reads = {}, []
        for steps, seeds, arms in [(800, (681, 682), ("legacy", "new", "n4_mix", "h4_mix", "a4_mix")),
                                   (2400, (683, 684), ("n4_mix",))]:
            for seed in seeds:
                for arm in arms:
                    folder = self.root / "train" / f"{arm}_s{seed}_{steps}"
                    for name, content in fixture(arm, seed, steps).items():
                        self.files[folder / name] = content
        self.new = self.root / "train/new_s681_800"
        self.diag = self.new / "grad_diagnostics.jsonl"

        def get(path):
            if path not in self.files:
                raise FileNotFoundError(str(path))
            return self.files[path]

        def read(path, **kwargs):
            self.reads.append(path)
            content = get(path)
            self.assertIsInstance(content, str, "model contents must never be read")
            return content

        def file_stat(path, **kwargs):
            return SimpleNamespace(st_mode=stat.S_IFREG, st_size=get(path))

        for method, func in [("read_text", read), ("read_bytes", lambda p: read(p).encode()), ("stat", file_stat)]:
            mocked = patch.object(Path, method, func)
            mocked.start()
            self.addCleanup(mocked.stop)

    def report(self):
        return summary.build_report(self.root)

    @staticmethod
    def find_stats(report, arm, term, steps=800):
        return next(r for r in report["stats"] if (r["arm"], r["term"], r["steps"]) == (arm, term, steps))

    def test_weighted_gradients_same_record_and_active_only(self):
        report = self.report()
        self.assertEqual(report["status"], "complete", report["issues"])
        self.assertEqual(len(report["runs"]), 12)
        self.assertTrue(all(r["inactive"] == [0] for r in report["runs"]))
        rows = report["rows"]
        self.assertEqual(len(rows), 100)
        self.assertTrue(all(p["included"] and p["w_term"] > 0 and p["step"] != 0 for p in rows))
        old, new, _, attn = rows[:4]
        self.assertEqual([p["ratio_to_vel"] for p in (old, new, attn)], [.125, .25, .125])
        self.assertEqual(new["w_term"], .0125)
        self.assertEqual(new["projection_to_vel"], -.0625)
        self.assertEqual(new["cos_hid_attn"], .125)
        self.assertEqual(attn["cos_vel"], 0)
        self.assertEqual(self.find_stats(report, "new", "hid")["active"]["median_ratio_to_vel"], .75)
        self.assertEqual(self.find_stats(report, "new", "hid")["full"]["median_ratio_to_vel"], 1)
        self.assertEqual(self.find_stats(report, "new", "attn")["active"]["negative_cos"], 0)
        self.assertEqual(self.find_stats(report, "new", "hid")["active"]["negative_cos"], 10)
        for arm, term in [("h4_mix", "hid"), ("a4_mix", "attn")]:
            points = [p for p in rows if p["arm"] == arm]
            self.assertEqual(len(points), 10)
            self.assertTrue(all(p["term"] == term and p["cos_hid_attn"] is None for p in points))
        long = self.find_stats(report, "n4_mix", "hid", 2400)
        self.assertEqual(list(long["by_seed"]), ["683", "684"])
        self.assertEqual(long["full"]["n"], 6)
        self.assertEqual({p["step"] for p in rows if p["steps"] == 2400 and p["phase"] == "full"},
                         {1500, 1950, 2399})

    def test_paired_differences_use_matching_keys_before_medians(self):
        def point(seed, step, ratio):
            return dict(seed=seed, step=step, param="x_embedder.weight", ratio_to_vel=ratio, cos_vel=-ratio)

        arms = {"left": [point(681, 150, .1), point(681, 300, .2), point(682, 150, .9)],
                "right": [point(682, 150, .1), point(681, 150, .8), point(681, 300, .4)]}
        paired = summary.compare(arms, "left", "right", 3)
        self.assertAlmostEqual(paired["ratio_to_vel"]["median_abs_delta"], .7)
        self.assertEqual(paired["ratio_to_vel"]["lower"], 2)
        self.assertEqual(paired["cos_vel"]["higher"], 2)
        arms["left"][0]["param"] = "other"
        mismatch = summary.compare(arms, "left", "right", 3)
        self.assertEqual(mismatch["n"], 2)
        self.assertNotIn("ratio_to_vel", mismatch)

    def test_completion_gate_precedes_diagnostics(self):
        mark = self.new / "complete.json"
        receipt = self.files[mark]
        for path, replacement in [(mark, None), (mark, "{"), (mark, receipt.replace("799", "798")),
                                  (mark, receipt.replace("0.2", "nan")), (mark, receipt.replace("b" * 64, "x")),
                                  (self.new / "final/model.safetensors", 5),
                                  (self.new / "final/prune_spec.json", None)]:
            with self.subTest(path=path, replacement=replacement):
                original = self.files.pop(path)
                if replacement is not None:
                    self.files[path] = replacement
                report = self.report()
                self.assertEqual(report["status"], "incomplete")
                self.assertNotIn(self.diag, self.reads)
                self.assertFalse(any(p["run"] == self.new.name for p in report["rows"]))
                stats = self.find_stats(report, "legacy", "hid")
                self.assertEqual(stats["active"], {"n": 5, "expected": 10})
                self.assertEqual(stats["by_seed"]["682"]["n"], 5)
                self.files[path] = original

    def test_config_mismatches_never_pair(self):
        path = self.new / "run_config.json"
        original = self.files[path]
        for section, key, value in [
                ("train", "paired_order", False), ("train", "micro_batch_size", 2), ("train", "max_steps", 2400),
                ("data", "cache_dirs", ["B"]), ("paths", "teacher_pipeline", "4B"), ("distill", "use_hid", False),
                ("distill", "hidden_kind", "cos"), ("distill", "ramp_end", 499), ("distill", "lambda_hid", 0),
                ("distill", "grad_diagnostics", {"steps": [0, 500]}), (None, "seed", 682)]:
            with self.subTest(key=key):
                obj = json.loads(original)
                cfg = obj["config"]
                (cfg[section] if section else cfg)[key] = value
                self.files[path] = json.dumps(obj)
                report = self.report()
                self.assertIn("run_config.json", report["issues"][0])
                self.assertNotIn(self.diag, self.reads)

    def test_missing_single_arm_only_affects_matching_term_seed_and_step(self):
        h4 = self.root / "train/h4_mix_s682_800/grad_diagnostics.jsonl"
        lines = self.files[h4].splitlines()
        self.files[h4] = "\n".join(lines[:1] + lines[2:])
        report = self.report()
        excluded = [p for p in report["rows"] if not p["included"]]
        self.assertEqual([(p["run"], p["step"], p["term"]) for p in excluded], [("n4_mix_s682_800", 150, "hid")])
        short = self.find_stats(report, "n4_mix", "hid")
        self.assertEqual(short["active"], {"n": 9, "expected": 10})
        self.assertEqual(short["by_seed"]["682"], {"n": 4, "expected": 5})
        self.assertEqual(short["full"]["n"], 6)
        self.assertEqual(self.find_stats(report, "n4_mix", "attn")["active"]["n"], 10)
        self.assertEqual(self.find_stats(report, "n4_mix", "hid", 2400)["active"]["n"], 10)
        self.assertNotIn("ratio_to_vel", report["comparisons"]["4B_mix_800_hid"])
        self.assertEqual(report["comparisons"]["4B_mix_800_attn"]["n"], 10)
        self.assertIn("缺（9/10）", summary.markdown(report))
        self.assertNotIn("所有启用它们的采样点", summary.markdown(report))

    def test_reject_duplicate_unscheduled_and_truncated_diagnostics(self):
        lines = self.files[self.diag].splitlines()
        self.files[self.diag] += "\n" + lines[-1] + "\n" + lines[-1].replace("799", "800") + '\n{"step":'
        report = self.report()
        self.assertEqual(report["status"], "incomplete")
        self.assertIn("duplicate step 799", str(report["issues"]))
        self.assertIn("unscheduled step 800", str(report["issues"]))
        self.assertIn("line 9", str(report["issues"]))
        self.assertEqual(self.find_stats(report, "new", "hid")["full"], {"n": 5, "expected": 6})
        self.assertFalse(any(p["run"] == self.new.name and p["step"] == 799 for p in report["rows"]))
        self.files.pop(self.diag)
        self.assertEqual(self.find_stats(self.report(), "legacy", "attn")["active"]["n"], 5)

    def test_invalid_gradients_are_reported_and_never_imputed(self):
        lines = self.files[self.diag].splitlines()
        for section, key, value in [
                (None, "rank", 1), (None, "microbatch", 1), (None, "params", ["other"]),
                ("weights", "hid", 0), ("weights", "attn", .12), ("weights", "vel", 0),
                ("norm", "vel", 0), ("norm", "attn", None), ("norm", "hid", float("nan")),
                ("status", "hid", "zero"), ("status", "attn", "unused"), ("cos", "hid_attn", 1.01),
                ("cos", "vel_hid", float("inf")), ("cos", "vel_attn", None)]:
            with self.subTest(section=section, key=key, value=value):
                row = json.loads(lines[1])
                (row[section] if section else row)[key] = value
                self.files[self.diag] = "\n".join([lines[0], json.dumps(row), *lines[2:]])
                report = self.report()
                self.assertEqual(report["status"], "incomplete")
                self.assertEqual(self.find_stats(report, "new", "attn")["active"]["n"], 9)
                json.dumps(report, allow_nan=False)

    def test_deterministic_exports_and_empty_input(self):
        report = self.report()
        files = summary.render(report)
        self.assertEqual(set(files), {"summary.csv", "summary.md", "summary.json"})
        self.assertEqual(files, summary.render(self.report()))
        self.assertEqual(json.loads(files["summary.json"]), report)
        csv_rows = list(csv.DictReader(io.StringIO(files["summary.csv"])))
        self.assertEqual(len(csv_rows), len(report["rows"]))
        self.assertEqual(float(csv_rows[1]["ratio_to_vel"]), .25)
        self.assertIn("不能代表训练全程均值", files["summary.md"])
        self.assertIn("x_embedder.weight", files["summary.md"])
        self.files.clear()
        empty = self.report()
        self.assertEqual(empty["rows"], [])
        self.assertEqual(len(empty["issues"]), 12)
        self.assertIn("数据不完整", summary.render(empty)["summary.md"])


if __name__ == "__main__":
    unittest.main()
