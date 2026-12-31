"""Synthetic CPU tests for the undistilled Stage 7 pruning report."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_prune_stats as report  # noqa: E402


def geneval(model):
    return [dict(filename=f"geneval_4/{model}/{i:05}/samples/{j:04}.png", prompt=f"text {i}",
                 tag="small" if i < 2 else f"t{i % 5}", correct=False, seed=42 + j, batch_index=i % 4)
            for i in range(553) for j in range(4)]


def holdout(model, offset=0):
    return [dict(prompt_id=f"holdout-{i:03}", prompt=f"text {i}", seed=42, batch_index=i % 4,
                 image_path=f"holdout/{model}/{i:05}/samples/0000.png",
                 hps=0.25 + (i % 4 - offset) / 512, clip=20 + i % 4 + offset) for i in range(200)]


def drift_hps(k):
    return 0.25 - k / 1024


def recovery(arm, rejected=(), error=0):
    target = 1200 if arm == "P31" else 1000
    blocks = [6, 10] if arm == "P31" else [6, 8, 10, 13]
    receipt = dict(arm=arm, seed=681, smoke=False, attempted_steps=12000, trained_steps=12000 - 2000 * len(rejected),
                   rejected_rounds=len(rejected), retained_full_budget=not rejected, params_final=target + error,
                   target_params=target, tolerance=0.005, target_met=abs(error) <= 0.005 * target)

    def aux(i, chunk):
        gap = (i + 1) / 1024
        absolute = drift_hps(chunk) - gap
        values = dict(hps_abs=absolute, hps=0.3 - absolute, traj_velocity_mse=10 + i)
        if arm == "D":
            values.update(ref_ckpt=chunk, hps_ref=gap, traj_ref=4 + i + (20 if i in rejected else 0))
        return values

    initial = kept = aux(0, 1)
    rounds, chunk = [], 1
    for i in range(1, 6):
        point = aux(i, chunk + 1)
        row = dict(round=i, trained_steps=2000 * (chunk + 1), aux=point, score=10 + i,
                   delta=10 + i - kept["traj_velocity_mse"], rates={"G1": 0.05 * i},
                   status="high" if i in rejected or (i == 1 and arm == "P") else "low",
                   rejected=i in rejected, params=target + error - (10 if i in rejected else 0))
        if arm == "D":
            row["gate_deltas"] = {k: point[k] - kept[k] for k in ("traj_ref", "hps_ref")}
            row["gate_cumulative"] = {k: point[k] - initial[k] for k in ("traj_ref", "hps_ref")}
        rounds.append(row)
        if i not in rejected:
            kept, chunk = point, chunk + 1
    history = dict(params_orig=1500, params_final=target + error, trained_steps=2000 * chunk, rounds=rounds,
                   removed_single_blocks=blocks, score_0=10, aux_0=initial,
                   final_score=kept["traj_velocity_mse"], aux_final=kept)
    return receipt, history


class PruneStatsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pruning = self.root / "pruning/full/s681_m4"

    def write_json(self, path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding="utf-8")

    def write_run(self, model, rows, folder="holdout"):
        path = self.root / folder / model / ("aux.jsonl" if folder == "holdout" else "results.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def publish(self, arm, **options):
        receipt, history = recovery(arm, **options)
        self.write_json(self.pruning / arm / "complete.json", receipt)
        self.write_json(self.pruning / arm / "history.json", history)
        return receipt, history

    def drift(self):
        self.write_json(self.pruning / "drift/complete.json",
                        dict(arm="drift", seed=681, smoke=False, trained_steps=12000, params_final=1500))
        for k in range(1, 7):
            self.write_json(self.pruning / f"drift/ckpt_{k}/metrics.json",
                            dict(chunk=k, steps=2000 * k, hps_abs=drift_hps(k), traj_vs_orig=k))

    def test_missing_and_unpublished_inputs(self):
        self.write_json(self.pruning / "D/history.json", {})
        self.write_json(self.pruning / "P/complete.json", recovery("P")[0])
        self.write_run("prune_P", [], "geneval_2")
        self.write_run("capp_mix_s681_800", [])
        data = report.build_report(self.root)
        self.assertEqual((data["draws"], data["bootstrap_seed"]), (10000, 7241))
        self.assertIn("pruning/full/s681_m4/D/complete.json", data["missing"])
        self.assertIn("pruning/full/s681_m4/P/history.json", data["missing"])
        self.assertIsNone(data["pruning"]["D"])
        self.assertIsNone(data["pruning"]["P"]["removed_single_blocks"])
        self.assertEqual(data["pruning"]["P"]["trained_steps"], 12000)
        self.assertIsNone(data["comparisons"]["prune_D-prune_P"])
        for metric, table in data["metrics"].items():
            self.assertEqual(data["coverage"][metric]["available"], 0)
            self.assertEqual(list(table["arms"]), ["prune_P", "prune_D", "prune_F", "prune_P31"])
            self.assertTrue(all(x is None for x in [*table["arms"].values(), *table["contrasts"].values()]))
        self.assertIn("| `prune_P` | 缺 | 缺 | 缺 |", report.markdown(data))

    def test_rollback_pairs_drift_by_steps_and_keeps_final_state(self):
        self.drift()
        self.publish("P")
        self.publish("D", rejected=(1, 5), error=10)
        self.publish("F", error=-5)
        self.publish("P31")
        data = report.build_report(self.root)
        runs = data["pruning"]
        self.assertFalse(runs["P"]["rounds"][0]["rejected"])
        self.assertEqual(runs["P31"]["removed_single_blocks"], [6, 10])
        self.assertTrue(data["comparisons"]["prune_F-prune_P"]["same_target_met"])
        self.assertFalse(data["comparisons"]["prune_P31-prune_P"]["same_target_met"])
        self.assertEqual(data["comparisons"]["prune_D-prune_P"],
                         dict(params_delta=10, retained_steps_delta=-4000, same_target_met=False))
        d = runs["D"]
        self.assertFalse(d["target_met"])
        self.assertAlmostEqual(d["retained_fraction"], 2 / 3)
        self.assertEqual([r["ref_ckpt"] for r in d["rounds"]], [2, 2, 3, 4, 5])
        self.assertEqual([r["retained_steps"] for r in d["rounds"]], [2000, 4000, 6000, 8000, 8000])
        self.assertEqual(d["rounds"][1]["gate_deltas"]["traj_ref"], 2)
        self.assertEqual(d["rounds"][4]["gate_cumulative"]["traj_ref"], 25)
        self.assertEqual(d["rounds"][4]["retained_gate_cumulative"]["traj_ref"], 4)
        self.assertEqual(d["final"]["ref_ckpt"], 4)
        self.assertEqual(d["final"]["gate_cumulative"], dict(traj_ref=4, hps_ref=4 / 1024))
        self.assertEqual(d["final"]["cumulative"], dict(traj_velocity_mse=4, hps=7 / 1024))
        self.assertEqual(d["final"]["drift_delta"], dict(hps_drop=5 / 1024, traj_vs_orig=10))
        self.assertEqual(runs["P"]["final"]["drift_chunk"], 6)
        self.assertNotIn("traj_ref", runs["P"]["final"])
        text = report.markdown(data)
        for label in ("8000 / 12000", "10000 → 8000", "high | 回滚", "门控累计", "不能视为等参数", "整体策略"):
            self.assertIn(label, text)

    def test_all_attempts_rejected_and_partial_drift(self):
        self.publish("D", rejected=(1, 2, 3, 4, 5))
        self.drift()
        (self.pruning / "drift/ckpt_2/metrics.json").unlink()
        data = report.build_report(self.root)
        d = data["pruning"]["D"]
        self.assertEqual(d["trained_steps"], 2000)
        self.assertEqual(d["final"]["gate_cumulative"]["traj_ref"], 0)
        self.assertIsNone(d["rounds"][0]["drift_delta"])
        self.assertEqual(d["rounds"][0]["ref_ckpt"], 2)
        self.assertIn("pruning/full/s681_m4/drift/ckpt_2/metrics.json", data["missing"])

    def test_cumulative_only_rollback_and_equal_limit(self):
        self.publish("D", rejected=(5,))
        # Round five increases traj_ref by 21, reaching a cumulative increase of 25.
        policy = dict(gates=dict(traj_ref=dict(low=3.45, high=21), hps_ref=dict(low=0.004, high=0.0173)),
                      gate_cumulative=dict(traj_ref=4, hps_ref=0.0173))
        self.write_json(self.pruning / "D/protocol.json", dict(config=dict(apra=policy)))
        data = report.build_report(self.root)
        rounds = data["pruning"]["D"]["rounds"]
        self.assertEqual(rounds[3]["exceeded"], [])
        self.assertEqual(rounds[4]["exceeded"], ["gate_cumulative.traj_ref"])
        self.assertIn("gate_cumulative.traj_ref", report.markdown(data))
        policy["gate_cumulative"]["traj_ref"] = 25
        self.write_json(self.pruning / "D/protocol.json", dict(config=dict(apra=policy)))
        with self.assertRaisesRegex(ValueError, "gate limits"):
            report.build_report(self.root)

    def test_actual_removals_and_receipt_consistency(self):
        receipt, history = self.publish("P")
        history["removed_single_blocks"] = [1, 4]
        self.write_json(self.pruning / "P/history.json", history)
        self.assertEqual(report.build_report(self.root)["pruning"]["P"]["removed_single_blocks"], [1, 4])
        self.write_json(self.pruning / "P/final/prune_spec.json", dict(single=[dict(orig=1)]))
        with self.assertRaisesRegex(ValueError, "prune_spec"):
            report.build_report(self.root)
        (self.pruning / "P/history.json").unlink()
        spec = dict(single=[dict(orig=i) for i in range(20) if i not in (2, 9)])
        self.write_json(self.pruning / "P/final/prune_spec.json", spec)
        run = report.build_report(self.root)["pruning"]["P"]
        self.assertEqual(run["removed_single_blocks"], [2, 9])
        self.assertIsNone(run["rounds"])
        for bad in (dict(seed=682), dict(smoke=True), dict(arm="D"), dict(tolerance=0.01),
                    dict(target_met=False), dict(trained_steps=10000), dict(retained_full_budget=False)):
            self.write_json(self.pruning / "P/complete.json", receipt | bad)
            with self.assertRaisesRegex(ValueError, "P/complete.json"):
                report.build_report(self.root)

    def test_invalid_decision_drift_or_history_fails_loudly(self):
        for change in (dict(trained_steps=6000), dict(rejected=False), dict(delta=0), dict(status="mid"),
                       dict(gate_cumulative={"traj_ref": 0, "hps_ref": 0})):
            _, history = self.publish("D", rejected=(1,))
            history["rounds"][0].update(change)
            self.write_json(self.pruning / "D/history.json", history)
            with self.assertRaisesRegex(ValueError, "D/history.json"):
                report.build_report(self.root)
        self.publish("D")
        self.drift()
        self.write_json(self.pruning / "drift/ckpt_2/metrics.json",
                        dict(chunk=2, steps=4000, hps_abs=0, traj_vs_orig=0))
        with self.assertRaisesRegex(ValueError, "hps_ref"):
            report.build_report(self.root)
        self.write_json(self.pruning / "drift/ckpt_2/metrics.json", dict(chunk=3, steps=6000))
        with self.assertRaisesRegex(ValueError, "ckpt_2/metrics.json"):
            report.build_report(self.root)

    def test_geneval_stratified_prompt_ci_binds_all_four_generations(self):
        self.write_run("prune_P", geneval("prune_P"), "geneval_4")
        rows = geneval("prune_D")
        # Two prompts in 'small' score 1 and 0. Everyone in t0 gets only generation 45 right.
        for row in rows:
            row["correct"] = row["prompt"] == "text 0" or (row["tag"] == "t0" and row["seed"] == 45)
        self.write_run("prune_D", reversed(rows), "geneval_4")
        self.write_run("prune_F", holdout("prune_F"))
        data = report.build_report(self.root, draws=512)
        coverage = data["coverage"]["geneval"]
        self.assertEqual(coverage["generation_seeds"], [42, 43, 44, 45])
        self.assertEqual(coverage["categories"]["small"], 2)
        self.assertEqual(coverage["available"], 2)
        paired = data["metrics"]["geneval"]["contrasts"]
        diff = paired["prune_D-prune_P"]
        self.assertAlmostEqual(diff["macro"], 0.75 / 6)
        np.testing.assert_allclose(diff["ci95"], [0.25 / 6, 1.25 / 6])
        self.assertIsNone(paired["prune_F-prune_P"])
        self.assertIsNone(data["metrics"]["hps"]["contrasts"]["prune_D-prune_P"])
        self.assertIn("geneval_4/prune_F/results.jsonl", data["missing"])
        self.assertIn("+0.12500 [0.04167, 0.20833]", report.markdown(data))

    def test_holdout_all_four_models_paired_before_resampling(self):
        for model, level in {"prune_P": 2, "prune_D": 3, "prune_F": 1, "prune_P31": 6}.items():
            self.write_run(model, reversed(holdout(model, level)))
        data = report.build_report(self.root, draws=128, bootstrap_seed=17)
        self.assertEqual(data["coverage"]["hps"]["available"], 4)
        self.assertEqual(data["coverage"]["clip"]["categories"], {"holdout": 200})
        clip = data["metrics"]["clip"]
        self.assertNotEqual(*clip["arms"]["prune_P"]["ci95"])
        expected = {"prune_D-prune_P": 1, "prune_F-prune_P": -1, "prune_D-prune_F": 2, "prune_P31-prune_P": 4}
        self.assertEqual(set(clip["contrasts"]), set(expected))
        for pair, delta in expected.items():
            self.assertEqual(clip["contrasts"][pair]["macro"], delta)
            self.assertEqual(clip["contrasts"][pair]["ci95"], [delta, delta])
            self.assertEqual(data["metrics"]["hps"]["contrasts"][pair]["ci95"], [-delta / 512] * 2)

    def test_invalid_published_evaluations_are_not_missing(self):
        self.write_run("prune_P", holdout("prune_P"))
        rows = holdout("prune_D")
        for bad in (rows[:-1], rows[1:] + [rows[1]], holdout("prune_F"), [dict(rows[0], seed=43), *rows[1:]],
                    [dict(rows[0], batch_index=1), *rows[1:]], [dict(rows[0], prompt="other"), *rows[1:]],
                    [dict(rows[0], clip=float("nan")), *rows[1:]], [dict(rows[0], hps=None), *rows[1:]]):
            self.write_run("prune_D", bad)
            with self.assertRaisesRegex(ValueError, "holdout/prune_D/aux.jsonl"):
                report.build_report(self.root, draws=8)
        self.write_run("prune_D", rows)
        rows = geneval("prune_P")
        for bad in (rows[:-1], [dict(r, tag="single") for r in rows], [dict(rows[0], seed=43), *rows[1:]]):
            self.write_run("prune_P", bad, "geneval_4")
            with self.assertRaisesRegex(ValueError, "geneval_4/prune_P/results.jsonl"):
                report.build_report(self.root, draws=8)

    def test_cli_round_trip_and_protection_of_inputs_and_reports(self):
        self.publish("P")
        self.write_run("prune_P", holdout("prune_P"))
        args = ["--root", str(self.root), "--draws", "32", "--bootstrap-seed", "9"]
        out = self.root / "prune_stats"
        with redirect_stdout(io.StringIO()):
            report.main(args)
        payload = (out / "prune_stats.json").read_text(encoding="utf-8")
        data = json.loads(payload)
        self.assertEqual(data, report.build_report(self.root, draws=32, bootstrap_seed=9))
        self.assertEqual((out / "prune_stats.md").read_text(encoding="utf-8"), report.markdown(data))
        self.assertIn("不反映训练方差", report.markdown(data))
        for directory in (self.root, self.pruning / "P", self.root / "holdout", out):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                report.main([*args, "--out", str(directory)])
        self.assertEqual((out / "prune_stats.json").read_text(encoding="utf-8"), payload)
        for invalid in (dict(draws=0), dict(bootstrap_seed=-1)):
            with self.assertRaises(ValueError):
                report.build_report(self.root, **invalid)


if __name__ == "__main__":
    unittest.main()
