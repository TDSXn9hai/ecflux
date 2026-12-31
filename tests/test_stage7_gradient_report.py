"""CPU-only fixtures for the stage 7 local-gradient and paired loss report."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stage7_gradient_report as gr  # noqa: E402


class GradientReportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "logs").mkdir()
        self.options = dict(seed=777, data="mix", steps=8)
        self.logs, self.diags, self.configs = {}, {}, {}
        for arm, losses in [("new", [2, 1, .75, .5]), ("legacy", [2, 3, 2, 1]), ("vel", [2, 2, 1, .5])]:
            name = arm + "_mix_s777_8"
            folder = self.root / "train" / name
            folder.mkdir(parents=True)
            self.logs[arm] = self.root / "logs" / f"{name}.log"
            self.diags[arm] = folder / "grad_diagnostics.jsonl"
            self.configs[arm] = folder / "run_config.json"
            aux = arm != "vel"
            cfg = dict(seed=777, data={"cache_dirs": ["A", "B"]},
                       train=dict(max_steps=8, paired_order=True, global_batch_size=8, micro_batch_size=2,
                                  log_every=2),
                       distill=dict(use_vel=True, use_hid=aux, use_attn=aux, lambda_vel=2, lambda_hid=1,
                                    lambda_attn=.5, ramp_start=0, ramp_end=4, progressive=True,
                                    grad_diagnostics={"steps": [0, 2, 5, 7]}))
            self.configs[arm].write_text(json.dumps({"config": cfg}))
            lines = ["start", 'INFO ecflux: grad_diagnostics {"step": 0}']
            for step, loss in zip((0, 2, 4, 6), losses):
                ramp = min(step / 4, 1) if aux else 0
                extra = "loss_hid=0.05 loss_attn=0.1" if ramp else ""
                lines.append(f"INFO ecflux: step={step} {extra} w_vel=2 w_hid={ramp} w_attn={ramp/2} "
                             f"loss_vel={loss:.5e} lr=1e-5")
            self.logs[arm].write_text("\n".join(reversed(lines) if arm == "vel" else lines) + "\n")
            rows = []
            for step in (0, 2, 5, 7):
                ramp = min(step / 4, 1) if aux else 0
                status = "ok" if ramp else "inactive"
                rows.append(dict(step=step, rank=0, microbatch=0, params=["x_embedder.weight"],
                                 weights=dict(vel=2, hid=ramp, attn=ramp/2),
                                 status=dict(vel="ok", hid=status, attn=status),
                                 norm=dict(vel=4, hid=2 if ramp else None, attn=1 if ramp else None),
                                 cos=dict(vel_hid=-.4 if ramp else None, vel_attn=0 if ramp else None,
                                          hid_attn=.25 if ramp else None)))
            self.diags[arm].write_text("".join(json.dumps(r) + "\n" for r in rows))

    def report(self, **kwargs):
        return gr.build_report(self.root, **self.options, **kwargs)

    def test_coverage_ratios_cosines_and_pairing(self):
        report = self.report()
        self.assertEqual(report["status"], "complete", report["issues"])
        self.assertTrue(report["step0_equal"])
        self.assertEqual(report["through"], 5)
        self.assertEqual([p["step"] for p in report["paired_curve"]], [0, 2, 4])
        self.assertEqual([p["new-vel"] for p in report["paired_curve"]], [0, -1, -.25])
        period = report["paired_stats"]["step > 0"]
        self.assertEqual(period["n"], 2)
        self.assertEqual(period["differences"]["new-vel"]["mean"], -.625)
        self.assertEqual(period["differences"]["legacy-vel"]["lower"], 0)
        zero, ramp, full = report["runs"]["new"]["gradients"]
        self.assertIsNone(zero["ratio_to_vel"]["hid"])
        self.assertEqual(ramp["cos"]["vel_hid"], -.4)
        self.assertEqual(ramp["ratio_to_vel"], {"hid": .5, "attn": .25})
        self.assertEqual(ramp["unweighted_ratio_to_vel"], {"hid": 2, "attn": 2})
        self.assertEqual(full["unweighted_ratio_to_vel"], {"hid": 1, "attn": 1})
        self.assertIsNone(report["runs"]["vel"]["gradients"][-1]["ratio_to_vel"]["attn"])
        self.assertEqual(report["runs"]["new"]["gradient_summary"]["hid"],
                         {"active_ok": 2, "median_ratio_to_vel": .5, "median_cos_vel": -.4})
        self.assertEqual(report["runs"]["vel"]["gradient_summary"]["hid"], {"active_ok": 0})

    def test_wrong_auxiliary_switch_or_missing_ramp_end_probe(self):
        path = self.configs["new"]
        original = json.loads(path.read_text())
        for key, value in [("use_hid", False), ("lambda_attn", 0), ("grad_diagnostics", {"steps": [0, 2, 7]})]:
            cfg = json.loads(json.dumps(original))
            cfg["config"]["distill"][key] = value
            path.write_text(json.dumps(cfg))
            report = self.report()
            self.assertEqual(report["status"], "incomplete")
            self.assertIn("run_config.json", report["runs"]["new"]["issues"][0])

    def test_missing_or_duplicate_step_drops_only_that_pair(self):
        path = self.logs["legacy"]
        lines = path.read_text().splitlines(keepends=True)
        for change in ([], [lines[3]] * 2):
            path.write_text("".join(lines[:3] + change + lines[4:]))
            report = self.report()
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["runs"]["legacy"]["missing_log"], [2])
            self.assertEqual([p["step"] for p in report["paired_curve"]], [0, 4])

    def test_missing_zero_or_mismatched_loss(self):
        path = self.logs["vel"]
        text = path.read_text()
        path.write_text(text.replace("step=0", "step=6"))
        self.assertIsNone(self.report()["step0_equal"])
        path.write_text(text.replace("2.00000e+00", "2.00001e+00"))
        report = self.report()
        self.assertFalse(report["step0_equal"])
        self.assertEqual(report["status"], "incomplete")

    def test_nonfinite_log_and_wrong_weight(self):
        path = self.logs["new"]
        text = path.read_text()
        for src, dst in (("loss_vel=1.00000e+00", "loss_vel=NaN"), ("loss_hid=0.05", "loss_hid=+inf"),
                         ("w_hid=0.5", "w_hid=0"), ("loss_attn=0.1", "")):
            with self.subTest(dst=dst):
                path.write_text(text.replace(src, dst))
                report = self.report()
                self.assertIn(2, report["runs"]["new"]["missing_log"])
                self.assertEqual(report["status"], "incomplete")
                json.dumps(report, allow_nan=False)

    def test_bad_gradients_never_contribute_ratios(self):
        path = self.diags["new"]
        lines = path.read_text().splitlines(keepends=True)
        for section, field, value in [
            ("norm", "vel", 0), ("norm", "attn", float("nan")), ("norm", "hid", None),
            ("weights", "attn", 0), ("status", "hid", "unused"), ("status", "attn", "nonfinite"),
            ("cos", "hid_attn", 1.01), ("cos", "vel_attn", None), ("cos", "vel_hid", float("-inf"))
        ]:
            with self.subTest(section=section, field=field, value=value):
                row = json.loads(lines[1])
                row[section][field] = value
                path.write_text(lines[0] + json.dumps(row) + "\n" + "".join(lines[2:]))
                report = self.report()
                self.assertEqual(report["status"], "incomplete")
                self.assertEqual(report["runs"]["new"]["missing_gradients"], [2])
                json.dumps(report, allow_nan=False)

    def test_inactive_term_and_wrong_probe(self):
        path = self.diags["vel"]
        text = path.read_text()
        for src, dst in [('"hid": null', '"hid": 0'), ('"vel_hid": null', '"vel_hid": 0'),
                         ('"microbatch": 0', '"microbatch": 1'), ("x_embedder", "other")]:
            path.write_text(text.replace(src, dst))
            self.assertEqual(self.report()["runs"]["vel"]["gradients"], [])

    def test_duplicate_missing_or_partial_diagnostics(self):
        path = self.diags["legacy"]
        lines = path.read_text().splitlines(keepends=True)
        for tail in ("", '{"step":', lines[2] * 2):
            path.write_text("".join(lines[:2]) + tail)
            report = self.report()
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["runs"]["legacy"]["missing_gradients"], [5])
            self.assertEqual(len(report["paired_curve"]), 3)

    def test_diagnostic_does_not_replace_pending_log_or_last_step(self):
        report = self.report(through=7)
        self.assertEqual(report["status"], "incomplete")
        for arm, path in self.logs.items():
            self.assertEqual(report["runs"][arm]["missing_log"], [7])
            last = next(line for line in path.read_text().splitlines() if "step=6 " in line)
            with path.open("a") as stream:
                stream.write(last.replace("step=6 ", "step=7 ") + "\n")
        self.assertEqual(self.report(through=7)["status"], "complete")

    def test_mismatched_data_no_pairing_and_missing_files(self):
        path = self.configs["new"]
        path.write_text(path.read_text().replace('"A"', '"C"'))
        self.assertEqual(self.report()["paired_curve"], [])
        path.unlink()
        self.logs["legacy"].unlink()
        self.diags["vel"].unlink()
        report = self.report()
        self.assertEqual(report["status"], "incomplete")
        self.assertIn("未完成", gr.markdown(report, False))
        self.assertTrue(all(r["issues"] for r in report["runs"].values()))

    def test_write_under_gradients_only(self):
        inputs = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        report = self.report(arms=("new", "vel"))
        path = gr.write_report(report, self.root)
        self.assertEqual(path.parent, self.root / "gradients")
        self.assertTrue(path.is_file())
        self.assertEqual(json.loads(path.with_suffix(".json").read_text())["status"], "complete")
        with next(path.parent.glob("*_velocity.csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([float(r["new-vel"]) for r in rows], [0, -1, -.25])
        self.assertEqual(inputs, {p: p.read_bytes() for p in inputs})


if __name__ == "__main__":
    unittest.main()
