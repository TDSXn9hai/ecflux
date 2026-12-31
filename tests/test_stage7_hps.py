"""Offline CPU tests. No model loading, inference or image encoding."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import stage7_hps as hps  # noqa: E402
import stage7_eval  # noqa: E402


def put(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "outputs/stage7_20261228"
        self.folder = self.out / "hpsv2_filtered"
        paths = patch.multiple(hps, ROOT=self.root, OUT=self.out, FOLDER=self.folder)
        paths.start()
        self.addCleanup(paths.stop)


class PromptTests(Workspace):
    def setUp(self):
        super().setUp()
        self.source = self.root / "data/benchmarks/hpsv2"
        self.receipt = self.source / "receipt.json"
        benchmark = {}
        for cat in hps.CATEGORIES:
            texts = [f"{cat} sample {i}" for i in range(800)]
            if cat == "anime":
                texts[:6] = ["BIKINI", "PinUp", "Pin-Up", "a PIN\n UP!", "MiniSkirt", "a CURVY Anime Girl."]
                texts[6:9] = ["a\n cloudy sky", "A Cloudy sky", "a cloudy sky"]
            raw = self.source / "benchmark" / f"{cat}.json"
            put(raw, json.dumps(texts))
            put(self.source / f"{cat}.txt", "".join(" ".join(s.split()) + "\n" for s in texts))
            benchmark[cat] = dict(count=800, sha256=hps.digest(raw))
        put(self.receipt, json.dumps(dict(repo="zhwang/HPDv2", revision=hps.REVISION, benchmark=benchmark)))
        self.train("A", "training data")
        self.train("B", "synthetic data")

    def train(self, key, text):
        path, n = ((self.root / "data/composition_followup/train_A.jsonl", 51200) if key == "A"
                   else (self.out / "synthetic/train.jsonl", 1024))
        put(path, (json.dumps(dict(caption=text)) + "\n") * n)
        put(self.root / f"data/cache/stage7_{key}/source.sha256", hps.digest(path))

    def test_full_audit_before_filter_keeps_line_ids_and_duplicates(self):
        rows, audit = hps.prompts()
        self.assertEqual(audit["original"]["count"], 3200)
        self.assertEqual(audit["excluded_lines"]["anime"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(audit["filtered"]["count"], 3194)
        self.assertEqual(audit["filtered"]["exact_distinct"], 3193)
        self.assertEqual(audit["filtered"]["duplicate_groups"], [["anime-007", "anime-008", "anime-009"]])
        self.assertEqual(rows[0]["line"], 7)
        self.assertEqual(rows[0]["prompt"], "a cloudy sky")
        self.assertEqual(rows[794]["prompt_id"], "concept-art-001")
        self.assertEqual([(r["seed"], r["batch_index"]) for r in rows], [(42, i % 4) for i in range(3194)])
        self.assertEqual(list(audit["filtered"]["categories"]), list(hps.CATEGORIES))
        output = io.StringIO()
        with redirect_stdout(output):
            hps.main(["check"])
        self.assertEqual(json.loads(output.getvalue()), audit)
        self.assertFalse(self.folder.exists())
        self.assertEqual(len((self.source / "anime.txt").read_text().splitlines()), 800)

    def test_receipt_revision_counts_hash_and_text_order(self):
        original = hps.load(self.receipt)
        for key, value in [("count", 799), ("sha256", "0" * 64)]:
            changed = json.loads(json.dumps(original))
            changed["benchmark"]["photo"][key] = value
            put(self.receipt, json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "receipt"):
                hps.prompts()
        put(self.receipt, json.dumps(dict(original, revision="unknown")))
        with self.assertRaisesRegex(ValueError, "receipt"):
            hps.prompts()
        put(self.receipt, json.dumps(original))
        path = self.source / "anime.txt"
        lines = path.read_text().splitlines()
        for bad in (lines[1:], [lines[1], lines[0], *lines[2:]], ["other", *lines[1:]]):
            put(path, "\n".join(bad))
            with self.assertRaisesRegex(ValueError, "anime.txt"):
                hps.prompts()

    def test_overlap_is_checked_even_on_excluded_rows(self):
        self.train("B", "  A Pin   up!  ")
        with self.assertRaisesRegex(ValueError, "anime-004"):
            hps.prompts()
        self.train("B", "synthetic")
        self.train("A", "a CLOUDY  sky")
        with self.assertRaisesRegex(ValueError, "anime-007"):
            hps.prompts()
        put(self.root / "data/cache/stage7_A/source.sha256", "changed")
        with self.assertRaisesRegex(ValueError, "source receipt"):
            hps.prompts()


class WeightTests(Workspace):
    def setUp(self):
        super().setUp()
        weights = self.root / "weights"
        files = [hps.HPS_WEIGHT, "clip-vit-large-patch14/model.safetensors"]
        for pipeline in ("4B", "9B"):
            files.extend(f"FLUX.2-klein-base-{pipeline}/{part}/model.safetensors"
                         for part in ("transformer", "text_encoder", "vae"))
        for name, key in [("full", "stage5_main_long"), ("pruned", "stage5_main_pruned")]:
            path = weights / "hf_models/ecflux" / key
            link = self.root / hps.CHECKPOINTS[name]
            link.parent.mkdir(parents=True)
            link.symlink_to(path, target_is_directory=True)
            files.extend(f"hf_models/ecflux/{key}/{file}" for file in ("model.safetensors", "prune_spec.json"))
        for key in files:
            put(weights / key, key)
        put(weights / "MODEL_SHA256SUMS", "".join(f"{hps.digest(weights / k)}  {k}\n" for k in files))

    def test_historical_models_and_scorers_use_local_checksums(self):
        for name in hps.HISTORY:
            receipt = hps.weight_receipts(name, verify=True)
            self.assertIn(f"weights/{hps.HPS_WEIGHT}", receipt)
            size = "9B" if name == "cloud" else "4B"
            self.assertIn(f"weights/FLUX.2-klein-base-{size}/vae/model.safetensors", receipt)
        put(self.root / hps.CHECKPOINTS["full"] / "model.safetensors", "stale")
        with self.assertRaisesRegex(ValueError, "weight SHA256"):
            hps.weight_receipts("full", verify=True)
        put(self.root / "weights" / hps.HPS_WEIGHT, "stale")
        with self.assertRaisesRegex(ValueError, "weight SHA256"):
            hps.weight_receipts("base", verify=True)

    def test_trained_model_requires_correct_seed_step_arm_and_digest(self):
        name = "n4_mix_s683_2400"
        dest = self.out / "train" / name
        path = dest / "final/model.safetensors"
        put(path, "test weights")
        put(dest / "final/prune_spec.json", "{}")
        config = dict(seed=683, train=dict(max_steps=2400), data=dict(fixed_mix_seed=20261228),
                      distill=dict(use_vel=True, use_hid=True, use_attn=True),
                      paths=dict(teacher_pipeline="weights/FLUX.2-klein-base-4B"))
        put(dest / "run_config.json", json.dumps(dict(config=config)))
        with self.assertRaises(FileNotFoundError):
            hps.weight_receipts(name, verify=True)
        for step in ("step=799", "step=2399 loss=nan", "step=2399 loss=1"):
            put(dest / "complete.json", json.dumps(dict(last_step=step, sha256=hps.digest(path))))
            if step != "step=2399 loss=1":
                with self.assertRaisesRegex(ValueError, "training receipt"):
                    hps.weight_receipts(name, verify=True)
        hps.weight_receipts(name, verify=True)
        for changes in [dict(seed=684), dict(distill=dict(use_vel=True, use_hid=False, use_attn=False))]:
            put(dest / "run_config.json", json.dumps(dict(config=dict(config, **changes))))
            with self.assertRaisesRegex(ValueError, "training receipt"):
                hps.weight_receipts(name, verify=True)
        put(dest / "run_config.json", json.dumps(dict(config=config)))
        put(path, "changed")
        with self.assertRaisesRegex(ValueError, "weight SHA256"):
            hps.weight_receipts(name, verify=True)


def small_grid():
    rows = []
    for cat, count in zip(hps.CATEGORIES, [2, 3, 1, 3], strict=True):
        for i in range(count):
            rows.append(dict(prompt_id=f"{cat}-{i+1:03d}", category=cat, line=i+1,
                             prompt=f"text {len(rows)}", seed=42, batch_index=len(rows) % 4))
    stats = hps.text_stats(rows)
    audit = dict(original=stats, filtered=stats, prompts_sha256=hps.fingerprint(rows), training={},
                 excluded_lines=dict.fromkeys(hps.CATEGORIES, []), exclude_terms=list(hps.EXCLUDE))
    return rows, audit


class RunTests(Workspace):
    def setUp(self):
        super().setUp()
        self.rows, self.audit = small_grid()
        self.dest = self.folder / "base"
        self.calls = []
        self.interrupt = False
        # Exercise the real stage7_eval batch loop with an in-memory stand-in.
        # Only short ASCII tokens ever reach the temporary samples directory.
        fake = Mock()
        fake.T2IGenerator.return_value = self.tokens
        self.scorer = Mock(side_effect=self.score)
        for p in (patch.dict(sys.modules, {"ecflux.generation": fake}),
                  patch.multiple(stage7_eval, image_scores=self.scorer, STOP=float("inf")),
                  patch.object(hps, "weight_receipts", return_value={"test": "checksum"}),
                  redirect_stdout(io.StringIO())):
            p.__enter__()
            self.addCleanup(p.__exit__, None, None, None)

    def tokens(self, texts, **kwargs):
        self.assertEqual(kwargs, dict(seed=42, height=512, width=512, steps=20, guidance_scale=4.0))
        self.calls.append(texts)
        if self.interrupt and texts[0] == "text 4":
            raise TimeoutError
        result = []
        for text in texts:
            token = Mock()
            token.save.side_effect = lambda path, format, data=text: put(path, data)
            result.append(token)
        return result

    def score(self, rows, path):
        results = []
        for i, row in enumerate(rows):
            self.assertEqual(hps.digest(self.root / row["image_path"]), row["image_sha256"])
            results.append(dict(row, hps=i / 32, clip=20+i))
        put(path, "".join(json.dumps(row) + "\n" for row in reversed(results)))

    def worker(self):
        return hps.evaluation("base", self.rows, self.audit, run=True)

    def test_resume_keeps_committed_batches_and_retries_unsealed_files(self):
        self.interrupt = True
        with self.assertRaises(TimeoutError):
            self.worker()
        self.assertTrue((self.dest / "batches/00000.json").exists())
        self.assertFalse((self.dest / "complete.json").exists())
        self.scorer.assert_not_called()
        report = hps.build_report(self.rows, self.audit)
        self.assertEqual(report["runs"]["base"]["batches"], 1)
        self.assertIn("base", report["missing"])
        for i in range(4, 8):
            put(self.dest / f"{i:05d}/samples/0000.png", "unverified")
        self.interrupt = False
        self.calls.clear()
        values = self.worker()
        self.assertEqual(self.calls, [["text 4", "text 5", "text 6", "text 7"], ["text 8"]])
        self.assertEqual(hps.load(self.dest / "complete.json")["count"], 9)
        self.assertEqual((self.dest / "00006/samples/0000.png").read_text(), "text 6")
        np.testing.assert_array_equal(values[:, 1], np.arange(20, 29))
        self.calls.clear()
        np.testing.assert_array_equal(values, self.worker())
        self.assertFalse(self.calls)
        self.scorer.assert_called_once()

    def test_resume_after_scoring_failure_and_missing_final_receipt(self):
        self.scorer.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            self.worker()
        self.calls.clear()
        self.scorer.side_effect = self.score
        self.worker()
        (self.dest / "complete.json").unlink()
        self.worker()
        self.assertEqual(self.scorer.call_count, 2)
        self.assertEqual(self.calls, [])

    def test_changed_image_metadata_or_settings_blocks_resume(self):
        self.interrupt = True
        with self.assertRaises(TimeoutError):
            self.worker()
        self.calls.clear()
        for rel, text in [("00001/samples/0000.png", "other bytes"),
                          ("00001/metadata.jsonl", "{}"), ("settings.json", "{}"),
                          ("batches/00000.json", "{}")]:
            path = self.dest / rel
            original = path.read_text()
            put(path, text)
            with self.subTest(rel=rel), self.assertRaises(ValueError):
                self.worker()
            put(path, original)
        self.assertFalse(self.calls)
        self.scorer.assert_not_called()

    def test_completed_runs_fail_closed_on_file_changes(self):
        self.worker()
        report = hps.build_report(self.rows, self.audit)
        self.assertNotIn("base", report["missing"])
        self.assertIsNone(report["runs"]["base"]["train_seed"])
        for rel in ["aux.jsonl", "00002/samples/0000.png"]:
            path = self.dest / rel
            saved = path.read_text()
            put(path, saved.replace('"clip": 20', '"clip": 30') if rel == "aux.jsonl" else "tampered")
            with self.subTest(rel=rel), self.assertRaises(ValueError):
                hps.build_report(self.rows, self.audit)
            put(path, saved)

    def test_reject_invalid_scores_and_unpaired_identity(self):
        self.worker()
        path = self.dest / "aux.jsonl"
        rows = hps.read(path)
        expected = [{k: v for k, v in row.items() if k not in hps.METRICS} for row in rows]
        for change in [dict(prompt_id="another"), dict(category="anime"), dict(line=1),
                       dict(seed=43), dict(batch_index=False), dict(prompt="wrong"), dict(model="cloud"),
                       dict(image_path="../other"), dict(image_sha256="0"*64), dict(hps=float("nan")),
                       dict(clip=float("inf")), dict(hps=True), dict(clip=None)]:
            changed = [dict(rows[0], **change), *rows[1:]]
            put(path, "".join(json.dumps(r) + "\n" for r in changed))
            with self.subTest(change=change), self.assertRaises(ValueError):
                hps.scores(path, expected)
        for bad in (rows[:-1], rows[1:] + [rows[1]]):
            put(path, "".join(json.dumps(r) + "\n" for r in bad))
            with self.assertRaises(ValueError):
                hps.scores(path, expected)

    def test_cli_rejects_invalid_model_or_no_visible_device(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""), redirect_stderr(io.StringIO()):
            for args in (["run", "other"], ["run", "base"], ["run", "base", "cloud"]):
                with self.assertRaises(SystemExit) as ctx:
                    hps.main(args)
                self.assertEqual(ctx.exception.code, 2)
        self.assertFalse(self.folder.exists())


class ReportTests(Workspace):
    def setUp(self):
        super().setUp()
        self.rows, self.audit = small_grid()

    def summary(self, data):
        for name in data:
            put(self.folder / name / "complete.json", "{}")
        with (patch.object(hps, "prompts", return_value=(self.rows, self.audit)),
              patch.object(hps, "evaluation", side_effect=lambda name, *_: data[name]),
              redirect_stdout(io.StringIO())):
            hps.main(["summary"])
        return hps.load(self.folder / "summary.json"), (self.folder / "summary.md").read_text()

    def test_equal_categories_and_paired_draws_for_both_seeds(self):
        # A shared, varying baseline cancels per prompt. Opposite effects on
        # two rows in the smallest nontrivial stratum cancel across seeds.
        baseline = np.arange(9, dtype=float)
        data = {}
        for name in hps.MODELS:
            values = baseline.copy()
            if name.startswith("n4_mix"):
                values[hps.MODELS[name] - 683] += 2
            if name == "full":
                values += 1
            data[name] = np.column_stack((values / 32, 20 + values))
        report, text = self.summary(data)
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["draws"], 10000)
        self.assertEqual(report["seeds"], [683, 684])
        self.assertEqual(report["primary"], "n4_mix-v4_mix")
        self.assertEqual(len(report["runs"]), 10)
        for name in hps.HISTORY:
            self.assertIsNone(report["runs"][name]["train_seed"])
        for metric, scale in [("hps", 1/32), ("clip", 1)]:
            table = report["metrics"][metric]
            primary = table["contrasts"][report["primary"]]
            for seed in ("683", "684"):
                self.assertEqual(primary["by_seed"][seed]["ci95"], [0, 0.5 * scale])
                self.assertEqual(primary["by_seed"][seed]["categories"]["anime"], scale)
            self.assertEqual(primary["mean"]["macro"], 0.25 * scale)
            self.assertEqual(primary["mean"]["ci95"], [0.25 * scale] * 2)
            np.testing.assert_allclose(table["contrasts"]["n4_mix-full"]["mean"]["ci95"],
                                       [-0.75 * scale] * 2, rtol=0, atol=1e-12)
            np.testing.assert_allclose(table["historical_contrasts"]["full-pruned"]["ci95"],
                                       [scale] * 2, rtol=0, atol=1e-12)
            self.assertNotIn("by_seed", table["historical"]["full"])
        for label in ("筛选后的 HPSv2 子集", "历史全量", "四类等权", "10,000", "HPSv2.1", "CLIP",
                      "n4_mix-v4_mix", "历史模型无训练种子", "不推断训练方差"):
            self.assertIn(label, text)

    def test_missing_seeds_and_incomplete_runs_are_not_pooled(self):
        # A partial job and old unfiltered results must never enter estimates.
        put(self.folder / "base/aux.jsonl", "partial")
        put(self.out / "hpsv2/cloud/complete.json", "{}")
        report, _ = self.summary({})
        self.assertEqual(len(report["missing"]), 10)
        data = {name: np.ones((9, 2)) for name in ("v4_mix_s683_2400", "n4_mix_s683_2400",
                                                   "n4_mix_s684_2400", "pruned")}
        report, text = self.summary(data)
        h = report["metrics"]["hps"]
        paired = h["contrasts"][hps.PRIMARY]
        self.assertEqual(list(paired["by_seed"]), ["683"])
        self.assertIsNone(paired["mean"])
        self.assertIsNone(h["arms"]["v4_mix"]["mean"])
        self.assertIsNone(h["historical"]["cloud"])
        self.assertIsNone(h["historical"]["base"])
        self.assertEqual(h["historical"]["pruned"]["macro"], 1)
        self.assertIn("4 / 10", text)
        self.assertIn("v4_mix_s684_2400", text)

    def test_deterministic_shared_indices_across_models_and_metrics(self):
        source = np.arange(9, dtype=float)
        matrix = np.column_stack((source, 2 * source))
        one = hps.bootstrap(self.rows, {"base": matrix}, draws=271)
        two = hps.bootstrap(self.rows, {"full": matrix + 1, "base": matrix}, draws=271)
        np.testing.assert_array_equal(one["base"], two["base"])
        np.testing.assert_allclose(two["full"] - two["base"], 1)
        np.testing.assert_array_equal(one["base"][:, :, 1], one["base"][:, :, 0] * 2)
        with self.assertRaises(ValueError):
            hps.bootstrap(self.rows, {"base": matrix[1:]})


if __name__ == "__main__":
    unittest.main()
