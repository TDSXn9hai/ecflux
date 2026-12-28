"""CPU-only unittest coverage for router pair generation and resumable shard indexes.

Run with:  .venv/bin/python tests/test_router_pairs.py
"""

from __future__ import annotations

import json
import os
import shutil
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

from ecflux.router import pairs  # noqa: E402
from ecflux.router.pairs import (  # noqa: E402
    build_jobs,
    read_prompt_jsonl,
    run_pair_shard,
    sha256_file,
    validate_pair_index,
)
from scripts import generate_router_pairs  # noqa: E402

MODEL_ID = "edge"
MODEL_FP = "fp" + "0" * 62
GEN_CFG = {"height": 8, "width": 8, "steps": 2, "guidance_scale": 4.0, "dtype": "fp32"}
SCRIPT = ROOT / "scripts" / "generate_router_pairs.py"


def make_image(prompt: str, seed: int) -> Image.Image:
    """Tiny deterministic image whose pixels depend on prompt and seed."""
    digest = int.from_bytes(
        (prompt.encode("utf-8") + b"|" + str(seed).encode()).ljust(3, b"\0")[:3], "big"
    )
    return Image.new("RGB", (4, 3), (digest >> 16 & 0xFF, digest >> 8 & 0xFF, digest & 0xFF))


def write_jsonl(path: Path, rows: list) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            if isinstance(row, str):
                stream.write(row + "\n")
            else:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def prompt_row(prompt_id: str, split: str = "train", **extra) -> dict:
    row = {"prompt_id": prompt_id, "category": "cat", "prompt": f"prompt {prompt_id}", "split": split}
    row.update(extra)
    return row


def write_index(shard_dir: Path, records: list[dict]) -> Path:
    shard_dir.mkdir(parents=True, exist_ok=True)
    index_path = shard_dir / "index.jsonl"
    with index_path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return index_path


def read_index(index_path: Path) -> list[dict]:
    with index_path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="router-pairs-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.out = self.tmp / "out"


class ReceiptComponentTest(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        weights = (self.tmp / "weights").resolve()
        self.directory = weights / "pipeline"
        self.directory.mkdir(parents=True)
        self.required_file = "model_index.json"
        receipt_patch = mock.patch.object(generate_router_pairs, "RECEIPT", weights / "receipt.json")
        receipt_patch.start()
        self.addCleanup(receipt_patch.stop)
        self.files = {}
        for name, content in [(self.required_file, b"index"), ("model.safetensors", b"weights")]:
            path = self.directory / name
            path.write_bytes(content)
            self.files[f"pipeline/{name}"] = {"size": len(content), "sha256": sha256_file(path).upper()}
        self.receipt = {"4b": {"revision": "test-revision", "files": self.files}}

    def receipt_component(self) -> dict:
        return generate_router_pairs._receipt_component(self.receipt, "4b", self.directory, self.required_file)

    def test_valid_hashes_are_normalized_to_lowercase(self) -> None:
        self.assertEqual(self.receipt_component(), {
            "revision": "test-revision",
            "files": {name: metadata["sha256"].lower() for name, metadata in self.files.items()},
        })

    def test_same_size_change_to_non_required_file_is_rejected(self) -> None:
        path = self.directory / "model.safetensors"
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch") as error:
            self.receipt_component()
        self.assertIn(str(path), str(error.exception))

    def test_size_mismatch_is_rejected(self) -> None:
        (self.directory / self.required_file).write_bytes(b"different size")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            self.receipt_component()

    def test_missing_required_file_in_receipt_is_rejected(self) -> None:
        del self.files[f"pipeline/{self.required_file}"]
        with self.assertRaisesRegex(ValueError, r"missing 4b\.files\['pipeline/model_index\.json'\]"):
            self.receipt_component()


class ReadPromptJsonlTest(TempDirCase):
    def test_valid_rows_preserve_order_and_optional_fields(self) -> None:
        path = write_jsonl(
            self.tmp / "prompts.jsonl",
            [
                prompt_row("p2", "dev", pilot=True, official_idx=3),
                prompt_row("p1", "train"),
                prompt_row("p3", "calib", pilot=False),
                prompt_row("p4", "test", extra={"unused": 1}),
            ],
        )
        rows = read_prompt_jsonl(path)
        self.assertEqual([row["prompt_id"] for row in rows], ["p2", "p1", "p3", "p4"])
        self.assertIs(rows[0]["pilot"], True)
        self.assertEqual(rows[0]["official_idx"], 3)

    def test_missing_required_fields_are_rejected(self) -> None:
        for field in pairs.PROMPT_FIELDS:
            with self.subTest(field=field):
                row = prompt_row("p1")
                del row[field]
                with self.assertRaisesRegex(ValueError, f": {field} must be a nonempty string"):
                    read_prompt_jsonl(write_jsonl(self.tmp / f"missing-{field}.jsonl", [row]))

    def test_non_string_or_blank_fields_are_rejected(self) -> None:
        for field, value in [("prompt_id", 1), ("category", None), ("prompt", "   "), ("split", "")]:
            with self.subTest(field=field, value=value):
                row = prompt_row("p1")
                row[field] = value
                with self.assertRaisesRegex(ValueError, f": {field} must be a nonempty string"):
                    read_prompt_jsonl(write_jsonl(self.tmp / f"bad-{field}.jsonl", [row]))

    def test_invalid_json_and_non_object_lines_are_rejected(self) -> None:
        path = write_jsonl(self.tmp / "bad.jsonl", [json.dumps(prompt_row("p1")), "{not json"])
        with self.assertRaisesRegex(ValueError, r"bad\.jsonl:2: invalid JSON"):
            read_prompt_jsonl(path)

        path = write_jsonl(self.tmp / "list.jsonl", ["[1, 2]"])
        with self.assertRaisesRegex(ValueError, r"list\.jsonl:1: expected a JSON object"):
            read_prompt_jsonl(path)

    def test_invalid_split_is_rejected(self) -> None:
        path = write_jsonl(self.tmp / "split.jsonl", [prompt_row("p1", "validation")])
        with self.assertRaisesRegex(ValueError, r"split\.jsonl:1: invalid split 'validation'"):
            read_prompt_jsonl(path)

    def test_duplicate_prompt_ids_are_rejected(self) -> None:
        path = write_jsonl(self.tmp / "dup.jsonl", [prompt_row("p1"), prompt_row("p2"), prompt_row("p1")])
        with self.assertRaisesRegex(ValueError, r"dup\.jsonl:3: duplicate prompt_id 'p1'"):
            read_prompt_jsonl(path)


class BuildJobsTest(TempDirCase):
    def rows(self) -> list[dict]:
        return [
            prompt_row("p1", "train", pilot=True),
            prompt_row("p2", "train"),
            prompt_row("p3", "dev", pilot=True),
            prompt_row("p4", "train", pilot=True),
        ]

    def test_stable_prompt_major_seed_minor_order(self) -> None:
        jobs = build_jobs(self.rows(), "train", [7, 3], pilot_only=False, shard_id=0, num_shards=1)
        self.assertEqual(
            [(job.prompt_id, job.seed) for job in jobs],
            [("p1", 7), ("p1", 3), ("p2", 7), ("p2", 3), ("p4", 7), ("p4", 3)],
        )
        self.assertEqual(jobs[0].category, "cat")
        self.assertEqual(jobs[0].prompt, "prompt p1")
        self.assertEqual(jobs[0].split, "train")
        # The seed iterable is materialised exactly once, so a generator works too.
        self.assertEqual(build_jobs(self.rows(), "train", (s for s in [7, 3]), False, 0, 1), jobs)

    def test_pilot_only_keeps_only_truthy_true(self) -> None:
        rows = [
            prompt_row("p_true", "train", pilot=True),
            prompt_row("p_int", "train", pilot=1),
            prompt_row("p_flag", "train"),
            prompt_row("p_false", "train", pilot=False),
        ]
        jobs = build_jobs(rows, "train", [0], pilot_only=True, shard_id=0, num_shards=1)
        self.assertEqual([job.prompt_id for job in jobs], ["p_true"])

    def test_seeds_are_required_unique_and_nonnegative(self) -> None:
        for seeds, message in [
            ([], "nonempty sequence"),
            ([1, 1], "duplicates"),
            ([-1], "nonnegative"),
            ([1.0], "nonnegative"),
            ([True], "nonnegative"),
        ]:
            with self.subTest(seeds=seeds):
                with self.assertRaisesRegex(ValueError, message):
                    build_jobs(self.rows(), "train", seeds, False, 0, 1)

    def test_invalid_split_and_shard_bounds(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid split"):
            build_jobs(self.rows(), "validation", [0], False, 0, 1)
        for shard_id, num_shards in [(1, 1), (-1, 2), (0, 0), (0, -1), (0.0, 1), (0, True)]:
            with self.subTest(shard_id=shard_id, num_shards=num_shards):
                with self.assertRaisesRegex(ValueError, "0 <= shard_id < num_shards"):
                    build_jobs(self.rows(), "train", [0], False, shard_id, num_shards)

    def test_shards_are_disjoint_and_union_is_complete(self) -> None:
        rows = self.rows()
        full = build_jobs(rows, "train", [0, 1], pilot_only=False, shard_id=0, num_shards=1)
        per_shard = [
            build_jobs(rows, "train", [0, 1], pilot_only=False, shard_id=i, num_shards=3)
            for i in range(3)
        ]
        flat = [job for shard in per_shard for job in shard]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(len(flat), len(full))
        self.assertEqual(set(flat), set(full))
        # Same inputs always produce the same assignment.
        self.assertEqual(
            per_shard,
            [build_jobs(rows, "train", [0, 1], pilot_only=False, shard_id=i, num_shards=3) for i in range(3)],
        )


class RunPairShardTest(TempDirCase):
    def setUp(self) -> None:
        super().setUp()
        rows = read_prompt_jsonl(
            write_jsonl(self.tmp / "prompts.jsonl", [prompt_row("p1"), prompt_row("p2"), prompt_row("p3")])
        )
        self.jobs = build_jobs(rows, "train", [3, 5], pilot_only=False, shard_id=0, num_shards=1)
        self.shard_dir = self.out / MODEL_ID / "shard-00000-of-00001"
        self.index_path = self.shard_dir / "index.jsonl"

    def run_shard(self, jobs=None, generate_one=None, **overrides):
        kwargs = {
            "out": self.out,
            "model_id": MODEL_ID,
            "model_fingerprint": MODEL_FP,
            "generation_config": GEN_CFG,
            "shard_id": 0,
            "num_shards": 1,
        }
        kwargs.update(overrides)
        return run_pair_shard(jobs if jobs is not None else self.jobs, generate_one or make_image, **kwargs)

    def validate(self, jobs=None, **overrides):
        kwargs = {
            "out": self.out,
            "model_id": MODEL_ID,
            "model_fingerprint": MODEL_FP,
            "generation_config": GEN_CFG,
            "shard_id": 0,
            "num_shards": 1,
        }
        kwargs.update(overrides)
        return validate_pair_index(jobs if jobs is not None else self.jobs, **kwargs)

    def fail_if_called(self, prompt: str, seed: int):
        raise AssertionError(f"unexpected generation for {prompt!r} seed={seed}")

    def test_fresh_run_records_images_and_rerun_is_idempotent(self) -> None:
        calls = []

        def tracking(prompt: str, seed: int) -> Image.Image:
            calls.append((prompt, seed))
            return make_image(prompt, seed)

        self.assertEqual(self.run_shard(generate_one=tracking), (6, 0))
        self.assertEqual(calls, [(job.prompt, job.seed) for job in self.jobs])
        self.assertEqual(self.validate(), 6)

        records = read_index(self.index_path)
        self.assertEqual(
            [(r["prompt_id"], r["seed"], r["model_id"]) for r in records],
            [(j.prompt_id, j.seed, MODEL_ID) for j in self.jobs],
        )
        for record, job in zip(records, self.jobs):
            self.assertEqual(record["category"], job.category)
            self.assertEqual(record["prompt"], job.prompt)
            self.assertEqual(record["split"], job.split)
            self.assertEqual(record["status"], "ok")
            self.assertEqual(record["model_fingerprint"], MODEL_FP)
            self.assertEqual(record["generation_config"], GEN_CFG)
            image_path = Path(record["image_path"])
            self.assertTrue(image_path.is_file())
            self.assertEqual(sha256_file(image_path), record["image_sha256"])
            with Image.open(image_path) as saved:
                self.assertEqual(saved.format, "PNG")
                self.assertEqual(saved.size, (4, 3))

        # Rerun with a generator that must not be called, and an unchanged index.
        before = self.index_path.read_bytes()
        self.assertEqual(self.run_shard(generate_one=self.fail_if_called), (0, 6))
        self.assertEqual(self.index_path.read_bytes(), before)
        self.assertEqual(self.validate(), 6)

    def test_resume_only_generates_missing_pairs(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        records = read_index(self.index_path)
        kept = records[2:]
        write_index(self.shard_dir, kept)
        # The interrupted run had already written images for the two unindexed pairs.
        for record in records[:2]:
            self.assertTrue(Path(record["image_path"]).is_file())

        generated = []

        def tracking(prompt: str, seed: int) -> Image.Image:
            generated.append((prompt, seed))
            return make_image(prompt, seed)

        self.assertEqual(self.run_shard(generate_one=tracking), (2, 4))
        self.assertEqual(generated, [(job.prompt, job.seed) for job in self.jobs[:2]])
        self.assertEqual(self.validate(), 6)
        self.assertEqual(len(read_index(self.index_path)), 6)

    def test_crash_after_image_write_before_index_append_can_retry(self) -> None:
        real_write = pairs._write_image
        calls = {"n": 0}

        def flaky_write(image: Image.Image, image_path: Path) -> None:
            calls["n"] += 1
            real_write(image, image_path)
            if calls["n"] == 2:
                raise KeyboardInterrupt("simulated crash after image save")

        with mock.patch.object(pairs, "_write_image", flaky_write):
            with self.assertRaises(KeyboardInterrupt):
                self.run_shard()

        # First pair was indexed, second pair's image exists but is not in the index.
        index_records = read_index(self.index_path)
        self.assertEqual(
            [(r["prompt_id"], r["seed"]) for r in index_records],
            [(self.jobs[0].prompt_id, self.jobs[0].seed)],
        )
        expected_second = list(
            pairs._expected_records(self.jobs, self.shard_dir, MODEL_ID, MODEL_FP, GEN_CFG).values()
        )[1]
        orphan = Path(expected_second["image_path"])
        self.assertTrue(orphan.is_file())

        # Retry regenerates and re-indexes the interrupted pair exactly once.
        self.assertEqual(self.run_shard(), (5, 1))
        self.assertEqual(self.validate(), 6)
        keys = [(r["prompt_id"], r["seed"]) for r in read_index(self.index_path)]
        self.assertEqual(keys, [(j.prompt_id, j.seed) for j in self.jobs])
        self.assertEqual(len(keys), len(set(keys)))

    def test_generate_one_must_return_pil_image_and_does_not_record_pair(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        records = read_index(self.index_path)
        write_index(self.shard_dir, records[:5])
        with self.assertRaisesRegex(TypeError, "generate_one must return a PIL.Image.Image"):
            self.run_shard(generate_one=self.retry_after_bad)
        self.assertEqual(read_index(self.index_path), records[:5])
        # A fresh shard never gets a partial index from a bad generator.
        fresh = self.tmp / "fresh"
        with self.assertRaises(TypeError):
            self.run_shard(generate_one=self.retry_after_bad, out=fresh)
        self.assertEqual((fresh / MODEL_ID / "shard-00000-of-00001" / "index.jsonl").read_text(), "")

    def retry_after_bad(self, prompt: str, seed: int):
        return "not an image"

    def test_retry_after_type_error_does_not_duplicate(self) -> None:
        calls = {"n": 0}

        def flaky(prompt: str, seed: int):
            calls["n"] += 1
            if calls["n"] == 3:
                return b"bad"
            return make_image(prompt, seed)

        with self.assertRaises(TypeError):
            self.run_shard(generate_one=flaky)
        self.assertEqual(len(read_index(self.index_path)), 2)
        self.assertEqual(self.run_shard(), (4, 2))
        self.assertEqual(self.validate(), 6)

    def test_repeated_index_key_is_rejected(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        records = read_index(self.index_path)
        write_index(self.shard_dir, records + [records[0]])
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:7: duplicate pair key"):
            self.run_shard(generate_one=self.fail_if_called)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:7: duplicate pair key"):
            self.validate()

    def test_unexpected_index_key_is_rejected(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        records = read_index(self.index_path)
        extra = dict(records[0], seed=99)
        write_index(self.shard_dir, [extra] + records)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:1: unexpected pair key"):
            self.run_shard(generate_one=self.fail_if_called)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:1: unexpected pair key"):
            self.validate()

    def test_config_mismatch_is_rejected(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        changed = dict(GEN_CFG, steps=3)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:1: generation_config mismatch"):
            self.run_shard(generate_one=self.fail_if_called, generation_config=changed)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:1: generation_config mismatch"):
            self.validate(generation_config=changed)

    def test_fingerprint_mismatch_is_rejected(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:1: model_fingerprint mismatch"):
            self.run_shard(generate_one=self.fail_if_called, model_fingerprint="f" * 64)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:1: model_fingerprint mismatch"):
            self.validate(model_fingerprint="f" * 64)

    def test_missing_image_is_rejected(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        records = read_index(self.index_path)
        Path(records[2]["image_path"]).unlink()
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:3: missing image"):
            self.run_shard(generate_one=self.fail_if_called)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:3: missing image"):
            self.validate()

    def test_corrupt_image_sha_is_rejected(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        records = read_index(self.index_path)
        corrupt = Path(records[1]["image_path"])
        corrupt.write_bytes(corrupt.read_bytes() + b"corruption")
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:2: image SHA256 mismatch"):
            self.run_shard(generate_one=self.fail_if_called)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:2: image SHA256 mismatch"):
            self.validate()

    def test_wrong_image_sha_in_record_is_rejected(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        records = read_index(self.index_path)
        records[0]["image_sha256"] = "0" * 64
        write_index(self.shard_dir, records)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:1: image SHA256 mismatch"):
            self.run_shard(generate_one=self.fail_if_called)
        with self.assertRaisesRegex(ValueError, r"index\.jsonl:1: image SHA256 mismatch"):
            self.validate()

    def test_incomplete_coverage_is_rejected_and_resumable(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        records = read_index(self.index_path)
        write_index(self.shard_dir, records[:4])
        with self.assertRaisesRegex(ValueError, r"missing 2 pairs"):
            self.validate()
        # run_pair_shard resumes the two missing pairs instead of failing.
        self.assertEqual(self.run_shard(), (2, 4))
        self.assertEqual(self.validate(), 6)

    def test_missing_index_fails_coverage_but_empty_jobs_pass(self) -> None:
        with self.assertRaisesRegex(ValueError, r"missing index for 6 jobs"):
            self.validate()
        self.assertEqual(self.validate(jobs=[]), 0)
        self.assertEqual(self.run_shard(jobs=[]), (0, 0))
        self.assertTrue(self.index_path.exists())

    def test_unsafe_model_id_and_invalid_shard_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsafe model_id"):
            self.run_shard(model_id="../escape")
        with self.assertRaisesRegex(ValueError, "0 <= shard_id < num_shards"):
            self.run_shard(shard_id=1, num_shards=1)

    def test_existing_index_without_trailing_newline_is_repaired(self) -> None:
        self.assertEqual(self.run_shard(), (6, 0))
        lines = self.index_path.read_text(encoding="utf-8").splitlines()
        self.index_path.write_text("\n".join(lines[:5]), encoding="utf-8")
        self.assertEqual(self.run_shard(), (1, 5))
        self.assertEqual(self.validate(), 6)
        self.assertEqual(len(read_index(self.index_path)), 6)


class DryRunCliTest(TempDirCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            cwd=str(ROOT), capture_output=True, text=True, env=env, timeout=180,
        )

    def test_non_dry_run_refuses_output_path_outside_weights_receipt(self) -> None:
        # model_fingerprint resolves receipt-listed files under weights/, so a
        # temp pipeline is rejected before any generation or output creation.
        prompts = write_jsonl(
            self.tmp / "prompts.jsonl",
            [{"prompt_id": "a", "category": "cat", "prompt": "p a", "split": "train"}],
        )
        pipeline = self.tmp / "pipeline"
        pipeline.mkdir()
        result = self.run_cli(
            "--prompts", str(prompts), "--out", str(self.out), "--model-id", "edge",
            "--pipeline", str(pipeline), "--seeds", "1", "--device", "cpu", "--dtype", "fp32",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("outside the receipt's weights directory", result.stderr)
        self.assertFalse(self.out.exists())

    def test_importing_script_and_pairs_does_not_load_torch_or_diffusers(self) -> None:
        script = (
            "import sys;"
            "assert 'torch' not in sys.modules;"
            "import scripts.generate_router_pairs as g;"
            "import ecflux.router.pairs as p;"
            "print('torch' in sys.modules, 'diffusers' in sys.modules)"
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=str(ROOT), capture_output=True, text=True, env=env, timeout=180,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertEqual(result.stdout.strip(), "False False")

    def test_dry_run_validates_arguments_without_side_effects(self) -> None:
        prompts = write_jsonl(
            self.tmp / "prompts.jsonl",
            [{"prompt_id": "a", "category": "cat", "prompt": "p", "split": "train"}],
        )
        pipeline = self.tmp / "pipeline"
        pipeline.mkdir()
        common = [
            "--prompts", str(prompts), "--out", str(self.out), "--model-id", "edge",
            "--pipeline", str(pipeline), "--seeds", "1", "--dry-run",
        ]
        for bad, needle in [
            (["--steps", "0"], "must be positive"),
            (["--guidance-scale", "nan"], "must be finite and nonnegative"),
            (["--split", "validation"], "invalid choice"),
        ]:
            with self.subTest(args=bad):
                result = self.run_cli(*common, *bad)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(needle, result.stderr)
                self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
