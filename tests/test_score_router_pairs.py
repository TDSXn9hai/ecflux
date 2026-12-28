"""CPU-only tests for the T2I-CompBench router pair bridge."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

from ecflux.router.pairs import sha256_file  # noqa: E402
from scripts import score_router_pairs as bridge  # noqa: E402


SCRIPT = ROOT / "scripts" / "score_router_pairs.py"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def prompt_row(prompt_id, category, prompt, split="train", pilot=True):
    return dict(prompt_id=prompt_id, category=category, prompt=prompt, split=split, pilot=pilot)


class StageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prompts = self.root / "prompts.jsonl"
        self.rows = [
            prompt_row("z", "color", "a red cup"),
            prompt_row("b", "shape", "a round ball"),
            prompt_row("a", "color", "a blue bowl"),
            prompt_row("nonpilot", "color", "a white hat", pilot=False),
            prompt_row("dev", "color", "a green spoon", split="dev"),
        ]
        write_jsonl(self.prompts, self.rows)
        self.pairs = self.root / "pairs"
        self.out = self.root / "staged"
        self.seeds = [702, 701]
        self.indexes = [self.pairs / "edge" / f"shard-0000{i}-of-00002" / "index.jsonl" for i in range(2)]
        self.records = []
        for index, seed in zip(self.indexes, reversed(self.seeds)):
            index.parent.mkdir(parents=True)
            records = []
            for row in reversed(self.rows):
                image = index.parent / f"{row['prompt_id']}.png"
                Image.new("RGB", (2, 2), (0, seed % 256, 0)).save(image)
                record = {key: value for key, value in row.items() if key != "pilot"}
                records.append(dict(record, seed=seed, model_id="edge", image_path=str(image),
                                    image_sha256=sha256_file(image)))
            self.records.append(records)
            write_jsonl(index, records)

    def stage(self, **kwargs):
        return bridge.stage(**dict(dict(prompts=self.prompts, pairs_root=self.pairs, out=self.out,
                                        model_id="edge", split="train", seeds=self.seeds,
                                        pilot_only=True), **kwargs))

    def test_cli_stage_order_mapping_manifest_and_symlink_idempotence(self):
        before = [index.read_bytes() for index in self.indexes]
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "stage", "--prompts", str(self.prompts), "--pairs-root",
             str(self.pairs), "--out", str(self.out), "--model-id", "edge", "--split", "train",
             "--seeds", "702", "701", "--pilot-only"], cwd=self.root, capture_output=True,
            text=True, timeout=30, check=True,
        )
        summary = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(list(summary["categories"]), ["color", "shape"])
        expected_records = {(row["prompt_id"], row["seed"]): row
                            for records in self.records for row in records}
        link_inodes = {}
        for category, prompt_ids in (("color", ["z", "a"]), ("shape", ["b"])):
            directory = self.out / "edge" / category
            mapping_path = directory / "mapping.jsonl"
            mapping = read_jsonl(mapping_path)
            expected = [(pid, seed) for pid in prompt_ids for seed in self.seeds]
            self.assertEqual([(row["prompt_id"], row["seed"]) for row in mapping], expected)
            for qid, (row, key) in enumerate(zip(mapping, expected)):
                record = expected_records[key]
                sample = directory / "samples" / f"{record['prompt']}_{qid:06d}.png"
                self.assertEqual(row, dict(record, question_id=qid, sample_path=str(sample)))
                self.assertTrue(sample.is_symlink())
                self.assertEqual(sample.resolve(), Path(record["image_path"]))
                link_inodes[sample] = sample.lstat().st_ino
            manifest = json.loads((directory / "stage_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest, dict(model_id="edge", split="train", seeds=self.seeds,
                                           pilot_only=True, category=category, format="t2icompbench",
                                           count=len(expected), mapping_sha256=sha256_file(mapping_path),
                                           directory=str(directory)))
            self.assertEqual(summary["categories"][category]["count"], len(expected))
        self.assertEqual(self.stage(), summary)
        self.assertEqual({path: path.lstat().st_ino for path in link_inodes}, link_inodes)
        self.assertEqual([index.read_bytes() for index in self.indexes], before)

    def test_explicit_category_and_relative_index_image_path(self):
        self.records[0][3]["image_path"] = "b.png"
        write_jsonl(self.indexes[0], self.records[0])
        summary = self.stage(category=["shape"])
        self.assertEqual(list(summary["categories"]), ["shape"])
        self.assertFalse((self.out / "edge" / "color").exists())
        row = read_jsonl(self.out / "edge" / "shape" / "mapping.jsonl")[1]
        self.assertEqual(row["image_path"], "b.png")
        self.assertEqual(Path(row["sample_path"]).resolve(), self.indexes[0].parent / "b.png")
        with self.assertRaisesRegex(ValueError, "contains no tasks"):
            self.stage(category=["missing"])

    def test_bad_index_fails_before_staging(self):
        original = self.records[0]
        record = original[-1]
        cases = [
            (original[:-1], "missing 1 tasks"),
            (original + [self.records[1][-1]], "duplicate pair key"),
            (original + [dict(record, seed=999)], "extra task.*seed mismatch"),
            (original + [dict(record, prompt_id="unknown")], "extra task.*unknown prompt_id"),
        ]
        for field, value, error in [
            ("image_sha256", "0" * 64, "SHA256 mismatch"),
            ("image_path", str(self.root / "missing.png"), "missing image"),
            ("model_id", "cloud", "model_id mismatch"),
            ("category", "shape", "category mismatch"),
            ("prompt", "wrong prompt", "prompt mismatch"),
            ("split", "dev", "split mismatch"),
            ("seed", True, "invalid pair key"),
        ]:
            cases.append((original[:-1] + [dict(record, **{field: value})], error))
        for records, error in cases:
            with self.subTest(error=error):
                write_jsonl(self.indexes[0], records)
                with self.assertRaisesRegex(ValueError, error):
                    self.stage()
                self.assertFalse(self.out.exists())

    def test_unsafe_prompt_and_category(self):
        for field, value in [("prompt", "a/b"), ("prompt", "a\0b"), ("prompt", "a\\b"),
                             ("category", "..")]:
            with self.subTest(field=field, value=value):
                write_jsonl(self.prompts, [dict(self.rows[0], **{field: value}), *self.rows[1:]])
                with self.assertRaisesRegex(ValueError, f"unsafe {field}"):
                    self.stage()
                self.assertFalse(self.out.exists())

    def test_existing_sample_collision_is_rejected(self):
        sample = self.out / "edge" / "color" / "samples" / "a red cup_000000.png"
        sample.parent.mkdir(parents=True)
        sample.write_text("keep me", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "is not a symlink"):
            self.stage()
        self.assertEqual(sample.read_text(encoding="utf-8"), "keep me")
        sample.unlink()
        sample.symlink_to(self.records[0][-1]["image_path"])
        with self.assertRaisesRegex(ValueError, "different target"):
            self.stage()


class AttachTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mapping = self.root / "mapping.jsonl"
        self.scores = self.root / "scores.json"
        self.out = self.root / "output"
        self.rows = [
            dict(question_id=qid, prompt_id=pid, seed=seed, category=category, prompt=f"prompt {pid}",
                 split="train", model_id="cloud", image_path=f"{seed}.png", image_sha256="a" * 64,
                 sample_path=f"samples/{qid}.png", extra={"keep": True})
            for qid, (pid, seed, category) in enumerate([("z", 702, "color"), ("z", 701, "color"),
                                                        ("b", 702, "shape"), ("a", 702, "color")])
        ]
        write_jsonl(self.mapping, self.rows)
        self.answers = [dict(question_id=qid, answer=answer, note="preserve")
                        for qid, answer in enumerate([0, "0.50", 0.25, "1"])]
        self.write_scores(list(reversed(self.answers)))

    def write_scores(self, data):
        self.scores.write_text(json.dumps(data), encoding="utf-8")

    def attach(self, **kwargs):
        return bridge.attach(**dict(dict(mapping=self.mapping, scores=self.scores, out=self.out,
                                         metric="vqa"), **kwargs))

    def test_attach_wrappers_aggregation_and_input_preservation(self):
        expected_summary = dict(metric="vqa", model_id="cloud", n_images=4, n_prompts=3,
                                mean_score=0.4375, categories={"color": 0.5, "shape": 0.25})
        mapping_before = self.mapping.read_bytes()
        for key in (None, "vqa_result", "scores", "results"):
            with self.subTest(wrapper=key):
                answers = list(reversed(self.answers))
                self.write_scores({key: answers, "version": 1} if key else answers)
                scores_before = self.scores.read_bytes()
                self.assertEqual(self.attach(out=self.root), expected_summary)
                self.assertEqual(self.mapping.read_bytes(), mapping_before)
                self.assertEqual(self.scores.read_bytes(), scores_before)
        per_image = read_jsonl(self.root / "per_image.jsonl")
        self.assertEqual(per_image, [
            dict(row, metric="vqa", score=score, raw_score=raw)
            for row, raw, score in zip(self.rows, self.answers, [0.0, 0.5, 0.25, 1.0])
        ])
        for row in per_image:
            self.assertIs(type(row["score"]), float)
        self.assertEqual(read_jsonl(self.root / "per_prompt.jsonl"), [
            dict(prompt_id=pid, category=cat, prompt=f"prompt {pid}", split="train", model_id="cloud",
                 metric="vqa", n_images=count, score=score)
            for pid, cat, count, score in [("z", "color", 2, 0.25), ("b", "shape", 1, 0.25),
                                           ("a", "color", 1, 1)]
        ])
        self.assertEqual(json.loads((self.root / "summary.json").read_text(encoding="utf-8")),
                         expected_summary)

    def test_attach_cli_respects_mapping_first_occurrence_order(self):
        write_jsonl(self.mapping, [self.rows[3], *self.rows[:3]])
        official_record = {"question_id": 0, "answer": "0.2125"}
        self.scores = self.root / "vqa_result.json"
        self.write_scores([official_record, *self.answers[1:]])
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "attach", "--mapping", str(self.mapping), "--scores",
             str(self.scores), "--out", str(self.out), "--metric", "vqa"],
            cwd=self.root, capture_output=True, text=True, check=True, timeout=30,
        )
        self.assertEqual(json.loads(result.stdout)["n_images"], 4)
        per_image = read_jsonl(self.out / "per_image.jsonl")
        self.assertEqual([row["question_id"] for row in per_image], [0, 1, 2, 3])
        self.assertEqual(per_image[0]["raw_score"], official_record)
        self.assertEqual(per_image[0]["score"], 0.2125)
        self.assertEqual([row["prompt_id"] for row in read_jsonl(self.out / "per_prompt.jsonl")],
                         ["a", "z", "b"])

    def test_invalid_scores(self):
        cases = [
            (self.answers[:-1], "missing score question_id"),
            (self.answers + [self.answers[0]], "duplicate score question_id"),
            (self.answers + [dict(question_id=9, answer=1)], "extra score question_id"),
            ([dict(question_id=True, answer=1), *self.answers[1:]], "question_id must be an integer"),
            ({"scores": [], "results": []}, "single score list"),
        ]
        for value in (float("nan"), float("inf"), float("-inf"), "", " \t", "abc", "NaN", "Inf",
                      "-Inf", "1e999", "1_0", True, False, None, 10**400):
            cases.append(([dict(question_id=0, answer=value), *self.answers[1:]],
                          "answer must be a finite number"))
        for data, error in cases:
            with self.subTest(data=data):
                self.write_scores(data)
                with self.assertRaisesRegex(ValueError, error):
                    self.attach()
                self.assertFalse(self.out.exists())

    def test_invalid_mapping(self):
        for rows, error in [
            (self.rows + [self.rows[0]], "duplicate mapping question_id"),
            (self.rows[1:], "continuous from 0"),
            ([{k: v for k, v in self.rows[0].items() if k != "seed"}, *self.rows[1:]], "missing.*seed"),
            ([dict(self.rows[0], category="shape"), *self.rows[1:]], "inconsistent mapping metadata"),
        ]:
            with self.subTest(error=error):
                write_jsonl(self.mapping, rows)
                with self.assertRaisesRegex(ValueError, error):
                    self.attach()
                self.assertFalse(self.out.exists())

    def test_input_collision_preserves_original(self):
        collision = self.root / "per_image.jsonl"
        self.mapping.rename(collision)
        before = collision.read_bytes()
        with self.assertRaisesRegex(ValueError, "overwrite an input"):
            self.attach(mapping=collision, out=self.root)
        self.assertEqual(collision.read_bytes(), before)

    def test_failed_atomic_replace_preserves_previous_output(self):
        existing = self.root / "per_image.jsonl"
        existing.write_text("previous output", encoding="utf-8")
        before = set(self.root.iterdir())
        with mock.patch.object(bridge.os, "replace", side_effect=OSError("simulated interruption")):
            with self.assertRaisesRegex(OSError, "simulated interruption"):
                self.attach(out=self.root)
        self.assertEqual(existing.read_text(encoding="utf-8"), "previous output")
        self.assertEqual(set(self.root.iterdir()), before)


class HelpAndImportTest(unittest.TestCase):
    def test_direct_help_and_module_import(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        help_result = subprocess.run([sys.executable, "scripts/score_router_pairs.py", "--help"],
                                     cwd=ROOT, capture_output=True, text=True, env=env, timeout=30, check=True)
        self.assertIn("{stage,attach}", help_result.stdout)
        code = """
import runpy
import sys
import scripts.score_router_pairs
assert not {'torch', 'diffusers', 'PIL'}.intersection(sys.modules)
sys.argv = ['scripts/score_router_pairs.py', '--help']
try:
    runpy.run_path(sys.argv[0], run_name='__main__')
except SystemExit as exc:
    assert exc.code == 0
else:
    raise RuntimeError('expected CLI help exit')
assert not {'torch', 'diffusers', 'PIL'}.intersection(sys.modules)
"""
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                                text=True, env=env, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
