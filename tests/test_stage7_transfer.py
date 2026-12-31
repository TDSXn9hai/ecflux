"""Offline tests on a small, unbalanced six-run grid. No on-disk fixtures."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_transfer as transfer  # noqa: E402

hps = transfer.hps


def fixture():
    # Within anime the first two texts coincide. Another copy is in paintings.
    texts = (("Straße  SKY", " strasse\tsky ", "tree"), ("rock",),
             ("STRASSE sky", "cloud"), ("rain", "snow"))
    rows = []
    for category, prompts in zip(hps.CATEGORIES, texts, strict=True):
        for i, text in enumerate(prompts):
            rows.append(dict(category=category, prompt_id=f"{category}-{i}", prompt=text))
    inputs = {}
    for (arm, seed), name in transfer.RUNS.items():
        # The baseline and seed-dependent fluctuations must cancel in paired draws.
        score = np.arange(len(rows), dtype=float) * 12 + seed
        if arm == "n4_mix":
            score += [1, 5, 12, 3, -4, -4, -9, -9]
            score[:3] += np.array([4, 0, -4]) * (1 if seed == 683 else -1)
        if arm == "v4_mix":
            score += 2
        inputs[name] = np.column_stack((score, 20 - 2 * score))
    return rows, inputs


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.inputs = fixture()

    def test_unbalanced_categories_shared_draws_and_contrast_direction(self):
        report = transfer.summarize(self.rows, self.inputs, draws=601)
        self.assertEqual(set(report), {"hps", "clip"})
        for m, scale in [("hps", 1), ("clip", -2)]:
            data = report[m]["contrasts"]
            self.assertEqual(set(data), {"n4_mix-rf_mix", "v4_mix-rf_mix", "n4_mix-v4_mix"})
            self.assertEqual(data[hps.PRIMARY]["role"], "primary")
            self.assertEqual(data["n4_mix-rf_mix"]["role"], "exploratory")
            for pair, means in [("n4_mix-rf_mix", [6, 3, -4, -9]),
                                ("v4_mix-rf_mix", [2] * 4), (hps.PRIMARY, [4, 1, -6, -11])]:
                row = data[pair]["mean"]
                np.testing.assert_allclose(list(row["categories"].values()), np.array(means) * scale)
                self.assertEqual(row["macro"], sum(means) * scale / 4)
                for i, c in enumerate(hps.CATEGORIES):
                    dropped = row["leave_one_out"][c]
                    self.assertAlmostEqual(dropped["macro"], (sum(means) - means[i]) * scale / 3)
                    if i == 0 or pair == "v4_mix-rf_mix":
                        np.testing.assert_allclose(dropped["ci95"], [dropped["macro"]] * 2)
                    if i != 0 or pair == "v4_mix-rf_mix":
                        np.testing.assert_allclose(row["category_ci95"][c], [means[i] * scale] * 2)
        h = report["hps"]["contrasts"]["n4_mix-rf_mix"]["mean"]
        c = report["clip"]["contrasts"]["n4_mix-rf_mix"]["mean"]
        for a, b in [(h["ci95"], c["ci95"]), (h["category_ci95"]["anime"], c["category_ci95"]["anime"]),
                     (h["leave_one_out"]["photo"]["ci95"], c["leave_one_out"]["photo"]["ci95"])]:
            np.testing.assert_allclose(b, -2 * np.array(a[::-1]))

    def test_average_fixed_seeds_before_percentiles(self):
        for (arm, seed), name in transfer.RUNS.items():
            if arm == "n4_mix":
                self.inputs[name][:, 0] = self.inputs[transfer.RUNS["rf_mix", seed]][:, 0]
                self.inputs[name][:3, 0] += [0, 3, 6] if seed == 683 else [12, 9, 6]
        stats = transfer.summarize(self.rows, self.inputs, draws=501)["hps"]["contrasts"]["n4_mix-rf_mix"]
        self.assertEqual(stats["by_seed"]["683"]["categories"]["anime"], 3)
        self.assertEqual(stats["by_seed"]["684"]["categories"]["anime"], 9)
        for row in stats["by_seed"].values():
            self.assertLess(*row["ci95"])
        self.assertEqual(stats["mean"]["category_ci95"]["anime"], [6, 6])
        self.assertEqual(stats["mean"]["ci95"], [1.5, 1.5])
        self.assertEqual(stats["mean"]["leave_one_out"]["photo"]["ci95"], [2, 2])

    def test_bootstrap_intervals_use_draws_only_and_same_retained_columns(self):
        values = np.array([[99, 98, 97, 96], [0, 2, 4, 6], [4, 2, 0, -2]], dtype=float)
        stats = transfer.estimate(values)
        np.testing.assert_allclose(stats["ci95"], [1.05, 2.95])
        np.testing.assert_allclose(stats["category_ci95"]["anime"], [.1, 3.9])
        self.assertEqual(stats["leave_one_out"]["photo"], {"macro": 98, "ci95": [2, 2]})
        np.testing.assert_allclose(stats["leave_one_out"]["anime"]["ci95"], [.1, 3.9])

    def test_normalize_within_class_before_global_averaging(self):
        within, pooled = transfer.collapse(self.rows, self.inputs, within_category=True)
        unique, merged = transfer.collapse(within, pooled, within_category=False)
        self.assertEqual(len(within), 7)
        self.assertEqual(len(unique), 6)
        expected = ["anime"] * 2 + ["concept-art", "paintings"] + ["photo"] * 2
        self.assertEqual([r["category"] for r in unique], expected)
        for name, score in self.inputs.items():
            first = (score[0] + score[1]) / 2
            np.testing.assert_array_equal(pooled[name][0], first)
            np.testing.assert_array_equal(pooled[name][3], score[4])
            np.testing.assert_array_equal(merged[name][0], (first + score[4]) / 2)
        ref = transfer.summarize(within, pooled, draws=200)["hps"]["contrasts"]["n4_mix-rf_mix"]["mean"]
        self.assertEqual(ref["categories"]["anime"], 7.5)
        self.assertEqual(ref["category_ci95"]["anime"], [3, 12])
        self.assertEqual(len(self.rows), 8)

    def test_incomplete_nonfinite_and_unexpected_data_never_pooled(self):
        bad = deepcopy(self.inputs)
        del bad["rf_mix_s684_2400"]
        with self.assertRaisesRegex(ValueError, "six"):
            transfer.summarize(self.rows, bad, draws=5)
        bad["base"] = self.inputs["rf_mix_s684_2400"]
        with self.assertRaisesRegex(ValueError, "six"):
            transfer.summarize(self.rows, bad, draws=5)
        with self.assertRaisesRegex(ValueError, "categories"):
            transfer.summarize(self.rows[:-2], self.inputs, draws=5)
        self.inputs["v4_mix_s683_2400"][0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "score grid"):
            transfer.summarize(self.rows, self.inputs, draws=5)


class TruncationTests(unittest.TestCase):
    def test_original_rows_strict_threshold_and_separate_domains(self):
        texts = ["A", "B", "B", "a", "A"]
        rows = [dict(prompt_id=str(i), prompt=t, category=hps.CATEGORIES[i % 4]) for i, t in enumerate(texts)]
        encode = Mock(side_effect=lambda s: range({"A": 75, "B": 76, "a": 5, "hold": 100}[s]))
        module = SimpleNamespace(_tokenizer=SimpleNamespace(encode=encode), default_bpe=lambda: "vocab.gz")
        with (patch.object(transfer.util, "find_spec", return_value=SimpleNamespace(origin="/pkg/__init__.py")),
              patch.object(transfer.util, "spec_from_file_location") as spec,
              patch.object(transfer.util, "module_from_spec", return_value=module),
              patch.object(transfer.metadata, "version", return_value="local"),
              patch.object(hps, "load", return_value={"text_cfg": {"context_length": 77}}),
              patch.object(hps, "digest", return_value="hash")):
            spec.return_value.name = "hpsv2.src.open_clip.tokenizer"
            stats = transfer.truncation(rows, ["hold", "A"])
        self.assertEqual(encode.call_args_list, [call(x) for x in texts + ["hold", "A"]])
        self.assertEqual(stats["filtered_over_limit"], {"1": 76, "2": 76})
        self.assertEqual(stats["filtered"]["fraction"], 2 / 5)
        self.assertEqual(stats["filtered"]["median"], 75)
        self.assertEqual(stats["holdout"]["truncated"], 1)
        self.assertEqual(stats["holdout"]["median"], 87.5)
        self.assertEqual(stats["categories"]["anime"]["truncated"], 0)
        self.assertEqual(stats["categories"]["concept-art"]["truncated"], 1)
        text = "\n".join(transfer.truncation_table(stats))
        for item in ("2 / 5", "40.000%", "严格超过 75", "打分器", "不能据此推断生成器"):
            self.assertIn(item, text)

    def test_unknown_hps_context_does_not_silently_reuse_threshold(self):
        with (patch.object(transfer.util, "find_spec", return_value=SimpleNamespace(origin="/pkg/__init__.py")),
              patch.object(hps, "load", return_value={"text_cfg": {"context_length": 128}}),
              self.assertRaisesRegex(ValueError, "text configuration")):
            transfer.truncation([], [])


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.inputs = fixture()
        stats = hps.text_stats(self.rows)
        self.audit = dict(original=stats, filtered=stats)
        samples = hps.bootstrap(self.rows, self.inputs)
        metrics = {key: hps.summarize({k: a[:, :, j] for k, a in samples.items()})
                   for j, key in enumerate(hps.METRICS)}
        self.ref = dict(**transfer.DESIGN, dataset=self.audit, generation_seed=42, batch=4, metrics=metrics,
                        runs={name: dict(complete=True) for name in self.inputs})

    def test_matches_stage7_hps_and_rejects_stale_protocol_or_numbers(self):
        metrics = transfer.summarize(self.rows, self.inputs)
        transfer.check_reference(metrics, self.ref, "summary.json")
        for field in ("macro", "ci95", "categories"):
            changed = deepcopy(self.ref)
            changed["metrics"]["clip"]["contrasts"][hps.PRIMARY]["by_seed"]["684"][field] = None
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "disagreement"):
                transfer.check_reference(metrics, changed, "summary.json")
        with self.assertRaisesRegex(ValueError, "protocol"):
            transfer.check_reference(metrics, dict(self.ref, seeds=[681, 682]), "summary.json")

    def test_only_six_validated_runs_and_read_only_preview(self):
        holdout = dict(count=200, normalized_overlap=0, median_words=10, metrics=self.ref["metrics"])
        output = io.StringIO()
        with (patch.object(hps, "prompts", return_value=(self.rows, self.audit)),
              patch.object(hps, "load", return_value=self.ref),
              patch.object(hps, "evaluation", side_effect=lambda name, *a, **kw: self.inputs[name]) as verify,
              patch.object(transfer, "holdout", return_value=(holdout, [])),
              patch.object(transfer, "truncation", return_value={}),
              patch.object(transfer, "truncation_table", return_value=[]),
              patch.object(Path, "open", side_effect=AssertionError("unexpected file access")),
              redirect_stdout(output)):
            transfer.main(["--check"])
        self.assertEqual(verify.call_args_list, [call(name, self.rows, self.audit, run=False)
                                                for name in self.inputs])
        text = output.getvalue()
        for item in ("去类只作诊断", "两个固定训练种子", "不推断训练方差", "多重比较", "不外推",
                     "类内去重", "全局去重", "N4−RF", "V4−RF", "N4−V4", "HPSv2.1", "CLIP"):
            self.assertIn(item, text)
        for category in hps.CATEGORIES:
            self.assertEqual(text.count(f"| {category} |"), 5)

    def test_bad_holdout_caption_fails_original_pairing(self):
        receipt = {"splits": {"hps_holdout": dict(count=200, sha256="ok")}}
        one = dict(prompt_id="holdout-000", prompt="changed", hps=0, clip=0)
        with (patch.object(hps, "load", return_value=receipt), patch.object(hps, "digest", return_value="ok"),
              patch.object(hps, "read", return_value=[dict(caption="source")] * 200),
              patch.object(Path, "read_text", return_value=json.dumps(one)),
              self.assertRaisesRegex(ValueError, "unpaired")):
            transfer.holdout(self.rows)

    def test_existing_second_output_blocks_both_before_computation(self):
        with (patch.object(Path, "exists", side_effect=[False, True]),
              patch.object(Path, "is_symlink", return_value=False),
              patch.object(transfer, "build_report") as build,
              patch.object(Path, "open") as opened, redirect_stderr(io.StringIO()),
              self.assertRaises(SystemExit)):
            transfer.main([])
        build.assert_not_called()
        opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
