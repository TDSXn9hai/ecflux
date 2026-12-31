"""Offline tests for the 1,024-row Stage 7 evaluation. All writes are temporary."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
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
from scripts import stage7_subset as subset  # noqa: E402
import stage7_eval  # noqa: E402

hps, train = subset.hps, subset.train


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else hps.encode(data), encoding="utf-8")


def prompts(counts=(792, 794, 799, 800)):
    rows = []
    for cat, count in zip(hps.CATEGORIES, counts, strict=True):
        for i in range(count):
            rows.append(dict(category=cat, line=i + 1, prompt_id=f"{cat}-{i + 1:03d}",
                             prompt=f"text {len(rows)}", seed=42, batch_index=len(rows) % 4))
    return rows, dict(filtered=hps.text_stats(rows), prompts_sha256=hps.fingerprint(rows),
                      category_order=list(hps.CATEGORIES))


class Workspace(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "outputs/stage7_20261228"
        self.folder = self.out / "hpsv2_subset"
        self.old = self.out / "hpsv2_filtered"
        self.use(patch.multiple(hps, ROOT=self.root, OUT=self.out, FOLDER=self.old))
        self.use(patch.object(subset, "FOLDER", self.folder))

    def use(self, ctx):
        result = ctx.__enter__()
        self.addCleanup(ctx.__exit__, None, None, None)
        return result


class SampleTests(Workspace):
    def test_exact_single_random_stream_and_global_batch_positions(self):
        source, audit = prompts()
        selected = subset.select(source, audit)
        indices = selected.audit["source_indices"]
        # Golden indices for the real category lengths catch RNG resets and
        # sampling batches aligned to category boundaries instead of row zero.
        self.assertEqual(hps.fingerprint(indices),
                         "5b4204da88f836379af423421f3cb6d4640ee78befc707d9c9933f8c237d55c5")
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual(selected.audit["categories"], dict.fromkeys(hps.CATEGORIES, 256))
        self.assertEqual([selected.audit["eligible_batches"][c] for c in hps.CATEGORIES], [198, 198, 199, 199])
        self.assertEqual(hps.fingerprint(source), audit["prompts_sha256"])
        self.assertEqual(hps.fingerprint(selected.rows), selected.audit["prompts_sha256"])
        for start in range(0, 1024, 4):
            i = indices[start]
            self.assertEqual(i % 4, 0)
            self.assertEqual(indices[start:start + 4], list(range(i, i + 4)))
            for j in range(4):
                row = selected.rows[start + j]
                self.assertEqual(row, dict(source[i + j], source_index=i + j))
                self.assertEqual(row["category"], hps.CATEGORIES[start // 256])
                self.assertEqual(row["batch_index"], j)

    def test_bad_source_and_manifest_block_scoring(self):
        source, audit = prompts()
        for change in (dict(batch_index=False), dict(seed=43), dict(prompt_id=source[1]["prompt_id"])):
            bad = [dict(source[0], **change), *source[1:]]
            with self.assertRaises(ValueError):
                subset.select(bad, dict(audit, prompts_sha256=hps.fingerprint(bad)))
        with self.assertRaises(ValueError):
            subset.select(source[:-1], audit)
        with self.assertRaises(ValueError):
            subset.select(source, dict(audit, prompts_sha256="0" * 64))
        self.use(patch.object(hps, "prompts", return_value=(source, audit)))
        self.use(redirect_stdout(io.StringIO()))
        subset.main(["check", "--dry-run"])
        self.assertFalse(self.folder.exists())
        subset.main(["check"])
        path = self.folder / "prompts.json"
        manifest = hps.load(path)
        self.assertEqual(manifest, subset.select(source, audit).audit)
        manifest["source_indices"][0] += 4
        put(path, manifest)
        for command in ("check", "summary"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                subset.main([command])
        self.assertEqual(hps.load(path), manifest)
        self.assertFalse(self.old.exists())

    def test_exact_run_allowlist_and_external_device_guard(self):
        expected = {f"{arm}_mix_s{s}_{steps}"
                    for arms, seeds, steps in [
                        (("rv4", "rn4", "capp", "capp31"), (683, 684), 2400),
                        (("a4", "v4", "n4"), (685, 686), 800),
                        (("capp", "capp31", "capd", "capf"), (681, 682), 800),
                    ] for arm in arms for s in seeds}
        self.assertEqual(set(subset.NEW), expected)
        self.assertFalse(expected.intersection(hps.MODELS))
        with (patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""), redirect_stderr(io.StringIO()),
              patch.object(hps, "prompts") as load):
            for name in ("a4_mix_s685_800", "base", "v4_mix_s683_2400", "../other", "n4_mix_s681_800"):
                with self.assertRaises(SystemExit) as err:
                    subset.main(["run", name])
                self.assertEqual(err.exception.code, 2)
            load.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_output_symlink_cannot_redirect_check_to_original(self):
        self.old.mkdir(parents=True)
        self.folder.symlink_to(self.old, target_is_directory=True)
        with (patch.object(hps, "prompts", return_value=prompts()),
              redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
            subset.main(["check"])
        self.assertEqual(list(self.old.iterdir()), [])


class TrainingTests(Workspace):
    def setUp(self):
        super().setUp()
        sources = {k: self.out / "pruning/full/s681_m4" / k[3:].upper() / "final" for k in train.PRUNED_STUDENTS}
        self.use(patch.dict(train.PRUNED_STUDENTS, sources))
        self.use(patch.dict(train.ARMS, {k: train.ARMS["n4"] + [f"student={p}"] for k, p in sources.items()}))
        weights = self.root / "weights"
        files = [hps.HPS_WEIGHT, "clip-vit-large-patch14/model.safetensors",
                 "FLUX.2-klein-base-4B/text_encoder/model.safetensors", "FLUX.2-klein-base-4B/vae/model.safetensors",
                 "hf_models/ecflux/stage5_main_pruned/model.safetensors",
                 "hf_models/ecflux/stage5_main_pruned/prune_spec.json"]
        for key in files:
            put(weights / key, key)
        put(weights / "MODEL_SHA256SUMS", "".join(f"{hps.digest(weights / k)}  {k}\n" for k in files))

    def prepare(self, name):
        from ecflux.utils import load_config

        arm, seed, steps = subset.TRAINED[name]
        dest = self.out / "train" / name
        cmd = train.command(arm, seed, steps, True, dest)
        cfg = load_config(train.ROOT / "configs/stage7.yaml", cmd[cmd.index("--set") + 1:])
        put(dest / "run_config.json", dict(config=cfg, argv=cmd[2:]))
        protocol = dict(cmd=cmd, digests={p: hps.digest(train.ROOT / p) for p in
                                         ("configs/stage7.yaml", "configs/base.yaml", "configs/distill.yaml")})
        student = self.root / cfg["student"]
        structure = dict(single=[1, 3], double=[0])
        put(student / "prune_spec.json", structure)
        if arm in train.PRUNED_STUDENTS:
            put(student / "model.safetensors", arm)
            put(student.parent / "complete.json", dict(seed=681, smoke=False, arm=arm[3:].upper(), attempted_steps=12000))
            protocol.update(source_sha256=hps.digest(student / "model.safetensors"),
                            spec_sha256=hps.digest(student / "prune_spec.json"))
        put(dest / "protocol.json", protocol)
        distill = cfg["distill"]
        distill["grad_diagnostics"]["path"] = str(dest / "grad_diagnostics.jsonl")
        put(dest / "final/prune_spec.json", dict(structure, extra=dict(distill=distill)))
        model = dest / "final/model.safetensors"
        put(model, name)
        last = f"step={steps - 1}"
        for term in ("vel", "hid", "attn", "gt"):
            w = distill[f"lambda_{term}"] if distill.get(f"use_{term}", True) else 0
            last += f" w_{term}={w}" + (f" loss_{term}=0.25" if w else "")
        put(dest / "complete.json", dict(sha256=hps.digest(model), last_step=last))
        return dest

    def test_recipe_and_locked_weights_for_all_arms(self):
        for name in subset.TRAINED:
            dest = self.prepare(name)
            if name in subset.NEW:
                cfg = subset.settings(name, {}, verify=True)
                self.assertEqual(cfg["train_seed"], subset.TRAINED[name][1])
                self.assertEqual(cfg["weights"][str(dest.relative_to(self.root) / "final/model.safetensors")],
                                 hps.load(dest / "complete.json")["sha256"])
                self.assertFalse(any("stage5" in k for k in cfg["weights"]))
                self.assertEqual(cfg["model"], name)
            else:
                subset.training_receipt(name, verify=True)
                with self.assertRaises(ValueError):
                    subset.settings(name, {}, verify=False)

    def test_reject_changed_seed_budget_target_source_or_receipt(self):
        name = "rn4_mix_s684_2400"
        dest = self.prepare(name)
        path = dest / "run_config.json"
        for section, key, value in [
            (None, "seed", 683), ("data", "fixed_mix_seed", 0), ("train", "max_steps", 800),
            ("paths", "teacher_pipeline", "9B"), ("teacher", "embeds_key", "wrong"),
            ("distill", "lambda_gt", 0), ("distill", "lambda_vel", 1), ("distill", "use_attn", False),
            ("distill", "hidden_kind", "cos"), ("distill", "use_hid", 1), (None, "student", "wrong"),
        ]:
            data = hps.load(path)
            cfg = data["config"]
            (cfg[section] if section else cfg)[key] = value
            with self.subTest(key=key), self.replaced(path, data), self.assertRaisesRegex(ValueError, "训练配方"):
                subset.settings(name, {}, verify=False)
        mark = dest / "complete.json"
        done = hps.load(mark)
        for old, new in (("2399", "799"), ("loss_gt=0.25", "loss_gt=nan"), ("w_vel=0.5", "w_vel=1")):
            bad = dict(done, last_step=done["last_step"].replace(old, new))
            with self.replaced(mark, bad), self.assertRaises(ValueError):
                subset.settings(name, {}, verify=False)
        for path in (self.root / "weights" / hps.HPS_WEIGHT, dest / "final/model.safetensors"):
            with self.replaced(path, "modified"), self.assertRaisesRegex(ValueError, "SHA256"):
                subset.settings(name, {}, verify=True)
        spec = dest / "final/prune_spec.json"
        with self.replaced(spec, dict(hps.load(spec), single=[5])), self.assertRaisesRegex(ValueError, "结构"):
            subset.settings(name, {}, verify=False)

    @contextmanager
    def replaced(self, path, data):
        saved = path.read_text()
        put(path, data)
        try:
            yield
        finally:
            put(path, saved)

    def test_pruning_provenance_and_run_dry_run(self):
        name = "capp31_mix_s681_800"
        self.prepare(name)
        source = train.PRUNED_STUDENTS["capp31"]
        with (patch.object(hps, "prompts", return_value=prompts()), redirect_stdout(io.StringIO()),
              patch.object(stage7_eval, "generate") as generate):
            subset.main(["run", name, "--dry-run"])
            generate.assert_not_called()
        self.assertFalse(self.folder.exists())
        mark = source.parent / "complete.json"
        with self.replaced(mark, dict(hps.load(mark), arm="P")), self.assertRaisesRegex(ValueError, "剪枝起点"):
            subset.settings(name, {}, verify=False)
        put(source / "model.safetensors", "other")
        with self.assertRaisesRegex(ValueError, "剪枝起点"):
            subset.settings(name, {}, verify=True)


class EvaluationTests(Workspace):
    def setUp(self):
        super().setUp()
        self.name = "a4_mix_s685_800"
        self.dest = self.folder / self.name
        source, audit = prompts((4, 4, 4, 1))
        indices = list(range(4, 12))
        rows = [dict(source[i], source_index=i) for i in indices]
        manifest = dict(source_indices=indices, indices_sha256=hps.fingerprint(indices),
                        source_prompts_sha256=hps.fingerprint(source), source_audit_sha256=hps.fingerprint(audit),
                        prompts_sha256=hps.fingerprint(rows))
        self.sample = subset.Selection(source, audit, rows, manifest)
        self.use(patch.object(subset, "settings", return_value=dict(train_seed=685, model=self.name)))
        self.use(redirect_stdout(io.StringIO()))
        self.use(patch.multiple(stage7_eval, OUT=self.out, STOP=float("inf"), check_write=Mock()))
        put(self.out / "train" / self.name / "complete.json", {})
        fake = Mock()
        self.generate = fake.T2IGenerator.return_value
        self.generate.side_effect = self.tokens
        self.use(patch.dict(sys.modules, {"ecflux.generation": fake}))
        self.score = self.use(patch.object(stage7_eval, "image_scores", side_effect=self.score_rows))

    def tokens(self, texts, **kwargs):
        self.assertEqual(kwargs, dict(seed=42, height=512, width=512, steps=20, guidance_scale=4.0))
        result = []
        for text in texts:
            token = Mock()
            token.save.side_effect = lambda path, format, data=text: put(path, data)
            result.append(token)
        return result

    def score_rows(self, rows, path):
        output = [dict(row, hps=i / 32, clip=20 + i) for i, row in enumerate(rows)]
        put(path, "".join(hps.encode(r) + "\n" for r in reversed(output)))

    def worker(self):
        return subset.evaluation(self.name, self.sample, run=True)

    def test_resume_uncommitted_batch_and_check_all_receipts(self):
        def interrupt(texts, **kwargs):
            if texts[0] == "text 8":
                raise TimeoutError
            return self.tokens(texts, **kwargs)

        self.generate.side_effect = interrupt
        with self.assertRaises(TimeoutError):
            self.worker()
        self.score.assert_not_called()
        self.assertTrue((self.dest / "batches/00000.json").is_file())
        for i in range(4, 8):
            put(self.dest / f"{i:05d}/samples/0000.png", "unsealed")
        self.generate.reset_mock()
        self.generate.side_effect = self.tokens
        values = self.worker()
        self.assertEqual(self.generate.call_count, 1)
        self.assertEqual(self.generate.call_args.args[0], [f"text {i}" for i in range(8, 12)])
        np.testing.assert_array_equal(values[:, 1], np.arange(20, 28))
        self.assertEqual(hps.load(self.dest / "00000/metadata.jsonl")["source_index"], 4)
        np.testing.assert_array_equal(self.worker(), values)
        self.score.assert_called_once()
        self.assertFalse(self.old.exists())
        for rel in ("settings.json", "complete.json", "batches/00000.json", "00000/metadata.jsonl",
                    "00003/samples/0000.png", "aux.jsonl"):
            path = self.dest / rel
            saved = path.read_text()
            put(path, saved.replace('"clip": 20', '"clip": 10') if rel == "aux.jsonl" else "{}")
            with self.subTest(rel=rel), self.assertRaises(ValueError):
                subset.evaluation(self.name, self.sample)
            put(path, saved)

    def test_reject_mispaired_scores_even_when_aux_digest_matches(self):
        self.worker()
        path, mark = self.dest / "aux.jsonl", self.dest / "complete.json"
        rows = hps.read(path)
        for change in (dict(source_index=7), dict(batch_index=0), dict(prompt="other"),
                       dict(train_seed=686), dict(hps=None), dict(clip=float("nan"))):
            put(path, "".join(json.dumps(r) + "\n" for r in [dict(rows[0], **change), *rows[1:]]))
            put(mark, dict(hps.load(mark), aux_sha256=hps.digest(path)))
            with self.subTest(change=change), self.assertRaises(ValueError):
                subset.evaluation(self.name, self.sample)

    def test_reference_rejects_index_or_position_mismatch_before_reading_scores(self):
        with patch.object(hps, "evaluation") as read:
            for key in ("indices_sha256", "source_prompts_sha256", "prompts_sha256", "source_audit_sha256"):
                with patch.dict(self.sample.audit, {key: "0" * 64}), self.assertRaisesRegex(ValueError, "摘要"):
                    subset.reference("base", self.sample)
            # Even recomputed subset hashes cannot turn another batch position
            # or a different row ID into the originally paired prompt.
            for wrong in (5, 8):
                indices = [wrong, *self.sample.audit["source_indices"][1:]]
                with (patch.dict(self.sample.audit, source_indices=indices, indices_sha256=hps.fingerprint(indices)),
                      self.assertRaisesRegex(ValueError, "参照索引或批内位置")):
                    subset.reference("base", self.sample)
            read.assert_not_called()

    def test_read_only_full_reference_alignment_and_sha(self):
        self.use(patch.object(hps, "weight_receipts", return_value={}))
        folder = self.old / "base"
        config = hps.settings("base", self.sample.source_audit, verify=False)
        grid = hps.GenerationGrid(folder, self.sample.source, config)
        put(folder / "settings.json", config)
        (folder / "batches").mkdir()
        for path, row in zip(grid.paths, grid.meta, strict=True):
            put(path, row["prompt"])
            put(path.parents[1] / "metadata.jsonl", row)
        for i in range(0, len(grid), 4):
            grid.check_batch(i, commit=True)
        aux = folder / "aux.jsonl"
        self.score_rows(grid.records(), aux)
        put(folder / "complete.json", dict(count=len(grid), model="base", settings_sha256=grid.config_sha,
                                            aux_sha256=hps.digest(aux)))
        saved = {p: p.stat().st_mtime_ns for p in folder.rglob("*")}
        values = subset.reference("base", self.sample)
        np.testing.assert_array_equal(values[:, 1], np.arange(24, 32))
        self.assertEqual(saved, {p: p.stat().st_mtime_ns for p in folder.rglob("*")})
        self.generate.assert_not_called()
        self.score.assert_not_called()
        put(grid.paths[5], "tampered")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            subset.reference("base", self.sample)
        self.assertFalse(self.folder.exists())


class ReportTests(Workspace):
    def test_stratified_paired_intervals_average_draws_before_limits(self):
        rows, _ = prompts((2, 3, 1, 3))
        inputs = {}
        for name, (arm, seed, steps) in subset.TRAINED.items():
            values = np.arange(len(rows), dtype=float)
            if arm == "a4":
                values[seed - 685] += 2
            if arm == "capp31":
                values += steps / 800
            inputs[name] = np.column_stack((values / 32, 20 + values))
        samples = hps.bootstrap(rows, inputs)
        for j, scale in enumerate((1 / 32, 1)):
            table = subset.summarize({n: v[:, :, j] for n, v in samples.items()})["groups"]
            row = table["replication"]["contrasts"]["a4-v4"]
            for seed in ("685", "686"):
                self.assertEqual(row["by_seed"][seed]["ci95"], [0, 0.5 * scale])
                self.assertEqual(row["by_seed"][seed]["categories"]["anime"], scale)
            self.assertEqual(row["mean"]["macro"], 0.25 * scale)
            self.assertEqual(row["mean"]["ci95"], [0.25 * scale] * 2)
            for group, diff in (("long", 3), ("short", 1)):
                result = table[group]["contrasts"]["capp31-capp"]["mean"]
                np.testing.assert_allclose(result["ci95"], [diff * scale] * 2)
                self.assertEqual(result["macro"], diff * scale)

    def test_same_historical_reference_in_every_draw(self):
        base = np.arange(20).reshape(5, 4)
        data = {"full": base, "capp31_mix_s683_2400": base + 1, "capp31_mix_s684_2400": base - 1}
        groups = subset.summarize(data)["groups"]
        row = groups["long"]["contrasts"]["capp31-full"]
        self.assertEqual(row["mean"]["ci95"], [0., 0.])
        self.assertEqual(row["by_seed"]["683"]["macro"], 1.)
        self.assertEqual(row["by_seed"]["684"]["macro"], -1.)
        self.assertIsNone(groups["short"]["contrasts"]["capp31-full"]["mean"])
        del data["full"]
        self.assertIsNone(subset.summarize(data)["groups"]["long"]["contrasts"]["capp31-full"]["mean"])

    def test_partial_report_keeps_model_scores_and_never_pools_across_groups(self):
        data = {"full": 5, "a4_mix_s685_800": 2, "v4_mix_s686_800": 3, "n4_mix_s685_800": 4,
                "v4_mix_s683_2400": 11, "rn4_mix_s683_2400": 7, "n4_mix_s683_2400": 9,
                "capp31_mix_s681_800": 10, "capp_mix_s683_2400": 3}
        for name in data:
            put((self.old if name in hps.MODELS else self.folder) / name / "complete.json", {})
        put(self.folder / "a4_mix_s686_800/aux.jsonl", "unverified")
        put(self.old / "a4_mix_s686_800/complete.json", "wrong tree")
        put(self.folder / "base/complete.json", "wrong tree")

        def scores(name, selection):
            return np.full((len(selection.rows), 2), data[name], dtype=float)

        with (patch.object(hps, "prompts", return_value=prompts()), patch.object(hps, "DRAWS", 129),
              patch.object(subset, "reference", side_effect=scores), patch.object(subset, "evaluation", side_effect=scores),
              redirect_stdout(io.StringIO())):
            subset.main(["summary", "--dry-run"])
            self.assertFalse((self.folder / "summary.json").exists())
            subset.main(["summary"])
        report = hps.load(self.folder / "summary.json")
        self.assertTrue(report["exploratory"])
        self.assertEqual(len(report["runs"]), 32)
        self.assertEqual(len(report["missing"]), 32 - len(data))
        self.assertIn("base", report["missing"])
        self.assertIn("a4_mix_s686_800", report["missing"])
        for metrics in report["metrics"].values():
            self.assertEqual(metrics["historical"]["full"]["macro"], 5)
            groups = metrics["groups"]
            a4 = groups["replication"]["models"]["a4"]
            self.assertEqual(a4["by_seed"]["685"]["macro"], 2)
            self.assertIsNone(a4["mean"])
            self.assertEqual(groups["replication"]["contrasts"]["a4-v4"]["by_seed"], {"685": None, "686": None})
            pair = groups["long"]["contrasts"]["rn4-n4"]
            self.assertEqual(pair["by_seed"]["683"]["macro"], -2)
            self.assertIsNone(pair["by_seed"]["684"])
            self.assertIsNone(pair["mean"])
            for group in ("short", "long"):
                row = groups[group]["contrasts"]["capp31-capp"]
                self.assertTrue(all(v is None for v in row["by_seed"].values()))
        text = (self.folder / "summary.md").read_text()
        for phrase in ("事后探索", "缺", "四类等权", "HPSv2.1", "CLIP", "A4−V4", "N4−V4", "N4−A4", "RN4−RV4",
                       "RV4−RF", "RN4−N4", "P31−P", "D−P", "F−P", "双种子均值", "a4_mix_s686_800", "a4_mix_s685_800"):
            self.assertIn(phrase, text)
        self.assertFalse((self.old / "summary.md").exists())


if __name__ == "__main__":
    unittest.main()
