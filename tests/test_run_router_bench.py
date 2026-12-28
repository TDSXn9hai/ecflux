"""CPU-only integration tests for the sharded T2I-CompBench runner."""

import contextlib
import io
import json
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
from scripts import run_router_bench as runner, _router_bench_eval as ev  # noqa: E402
from scripts.score_router_pairs import _jsonl  # noqa: E402


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


class BenchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pairs = self.root / "pairs"
        self.prompts = self.root / "prompts.jsonl"
        self.out = self.root / "bench"
        self.seeds = [704, 701, 702, 703]
        self.indexes = [self.pairs / "edge" / f"shard-{i}" / "index.jsonl" for i in range(2)]
        self.calls = []
        write(self.root / ev.EVALUATORS["complex"].script, "num=10 #number of images for each prompt\n")
        for patch in (mock.patch.object(ev, "BENCH", self.root),
                      mock.patch.object(ev, "DATA", self.root / "dataset"),
                      mock.patch.object(ev, "fingerprints", return_value={"eval": "abc"}),
                      mock.patch.object(ev, "execute", side_effect=self.fake_eval)):
            patch.start()
            self.addCleanup(patch.stop)

    def fixture(self, cat, test=False):
        self.category = cat
        self.directory = self.out / "edge" / cat
        prompts, shards = [], [[], []]
        for source, splits in (("train", ["train", "dev", "calib"]), ("val", ["test"] * 3)):
            texts = [f"{source} prompt {i}." for i in range(3)]
            write(ev.DATA / f"{cat}_{source}.txt", "\n".join(texts))
            for idx, group in enumerate(("spatial", "action", "spatialaction")):
                write(ev.DATA / f"complex_{source}_{group}.txt", texts[idx].upper())
                prompt = dict(prompt_id=f"{source}-{idx}", category=cat, prompt=texts[idx],
                              split=splits[idx], official_idx=idx, group_id=f"g{idx}")
                prompts.append(prompt)
                if (source == "val") != test:
                    continue
                for s, seed in enumerate(self.seeds):
                    shard = s % 2
                    image = self.indexes[shard].parent / f"{idx}-{seed}.png"
                    image.parent.mkdir(parents=True, exist_ok=True)
                    Image.new("RGB", (2, 2), (idx, s, 0)).save(image)
                    shards[shard].append(dict(prompt, seed=seed, model_id="edge", status="ok",
                                              generation_config={"width": 2}, model_fingerprint="model",
                                              runtime={"seconds": 2}, image_path=image.name,
                                              image_sha256=sha256_file(image)))
        write(self.prompts, _jsonl(reversed(prompts)))
        for path, shard in zip(self.indexes, shards):
            write(path, _jsonl(reversed(shard)))

    def run_task(self, **kwargs):
        options = dict(prompts=self.prompts, pairs=self.pairs, model_id="edge", out=self.out,
                       category=self.category, seeds=self.seeds)
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.run(**{**options, **kwargs})

    def fake_eval(self, name, category, directory, seeds):
        self.calls.append(name)
        spec = ev.EVALUATORS[name]
        result = directory / spec.result
        samples = sorted((self.directory / "samples").iterdir(), key=lambda p: p.name.split("_")[-1])
        refs = [dict(question_id=i, image=p.name) for i, p in enumerate(samples)]
        answers = []
        for qid in range(len(samples)):
            value = {"attribute": 0.1, "spatial": 0.3, "action": 0.8,
                     "complex": [0.2, 0.45, 0.4][qid // 4]}.get(name, 0.25)
            answers.append(dict(question_id=qid, answer=str(value + qid / 100), note="retained"))
        if name == "attribute":
            for i in range(1, 9):
                target = directory / f"annotation{i}_blip"
                write(target / "vqa_test.json", [dict(row, question="object?" if i == 1 else "") for row in refs])
                write(target / "VQA/result/vqa_result.json", answers)
        if name == "spatial":
            write(result.with_name("mapping.json"), refs[::-1])
        if name == "complex":
            self.assertTrue((directory / "3_in_1.py").read_text().startswith("num=4 "))
            for part in ev.COMPONENT_FILES.values():
                records = json.loads((directory / part).read_text())
                self.assertEqual([r["question_id"] for r in records], list(range(len(samples))))
            self.assertEqual(len((directory / "dataset/complex_val.txt").read_text().splitlines()), 3)
        total = sum(float(r["answer"]) for r in answers)
        prefix = f"total:{total} num:{len(samples)} avg:" if name == "numeracy" else spec.prefix
        write(result, answers[::-1])
        write(result.with_name(spec.summary), prefix + str(total / len(samples)))

    def test_all_categories_and_verified_resume(self):
        for cat, components in ev.TASKS.items():
            with self.subTest(category=cat):
                self.calls.clear()
                self.fixture(cat)
                dry = self.run_task(dry_run=True)
                self.assertFalse(self.directory.exists())
                self.assertEqual(dry["split_counts"], {"train": 4, "dev": 4, "calib": 4})
                summary = self.run_task()
                self.assertEqual(self.calls, list(components))
                self.assertTrue(summary["verified"])
                self.assertEqual(summary["n_images"], 12)
                self.assertAlmostEqual(summary["mean_score"], summary["official_mean"])
                path = self.directory / "per_image.jsonl"
                self.assertEqual(sha256_file(path), summary["per_image_sha256"])
                records = rows(path)
                for qid, record in enumerate(records):
                    self.assertEqual(record["question_id"], qid)
                    self.assertEqual(record["seed"], self.seeds[qid % 4])
                    self.assertEqual(record["group_id"], f"g{qid // 4}")
                    self.assertEqual(record["model_fingerprint"], "model")
                    self.assertEqual(record["runtime"], {"seconds": 2})
                    self.assertEqual(record["raw_score"]["question_id"], qid)
                    self.assertEqual(record["raw_score"]["note"], "retained")
                    self.assertTrue(Path(record["sample_path"]).is_symlink())
                    self.assertEqual(record["score"], float(record["raw_score"]["answer"]))
                if cat == "complex":
                    self.assertEqual(set(records[0]["raw_components"]), set(ev.COMPONENT_FILES))
                    self.assertEqual([r["complex_group"] for r in records[::4]],
                                     ["spatial", "action", "spatialaction"])
                self.assertEqual(self.run_task(), summary)
                path.unlink()
                self.assertEqual(self.run_task(), summary)
                self.assertEqual(records, rows(path))
                self.assertEqual(self.calls, list(components))

    def test_test_uses_val_and_official_order(self):
        self.fixture("complex", test=True)
        summary = self.run_task()
        self.assertEqual(summary["source"], "val")
        self.assertEqual(summary["split_counts"], {"test": 12})
        images = rows(self.directory / "per_image.jsonl")
        self.assertEqual([r["official_idx"] for r in images[::4]], [0, 1, 2])
        self.assertEqual(summary["complex_group_counts"], {"spatial": 4, "action": 4, "spatialaction": 4})

    def test_resume_after_failed_component_uses_fresh_directory(self):
        for cat, failed in (("complex", "action"), ("3d_spatial", "3d_spatial")):
            self.fixture(cat)
            self.calls.clear()

            def fail(name, category, directory, seeds):
                if name == failed:
                    write(directory / "labels/depth/partial", "keep")
                    raise RuntimeError("stopped")
                self.fake_eval(name, category, directory, seeds)

            with mock.patch.object(ev, "execute", side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, "stopped"):
                    self.run_task()
            self.assertFalse((self.directory / "per_image.jsonl").exists())
            summary = self.run_task()
            self.assertEqual(self.calls, list(ev.TASKS[cat]))
            partial = next(self.directory.glob("raw/*/labels/depth/partial"))
            self.assertEqual(partial.read_text(), "keep")
            self.assertNotEqual(partial.parents[2].name, summary["checks"][failed]["attempt"])

    def test_bad_inputs_fail_before_scoring(self):
        self.fixture("non_spatial")
        index = self.indexes[0]
        original = rows(index)
        first = original[0]
        for data, error in (
                (original[1:], "missing pair"),
                (original + [first], "duplicate pair"),
                (original + [dict(first, seed=900)], "unexpected seed"),
                ([dict(first, split="test"), *original[1:]], "split mismatch"),
                ([dict(first, model_id="cloud"), *original[1:]], "model_id"),
                ([dict(first, model_fingerprint="changed"), *original[1:]], "model_fingerprint"),
                ([dict(first, image_sha256="bad"), *original[1:]], "SHA256"),
                ([dict(first, status="failed"), *original[1:]], "failed generation"),
                ([dict(first, score=1), *original[1:]], "reserved"),
                (original + [dict(first, **rows(self.prompts)[0])], "mixed development")):
            with self.subTest(error=error):
                write(index, _jsonl(data))
                with self.assertRaisesRegex(ValueError, error):
                    self.run_task()
        self.assertFalse(self.out.exists())
        self.assertFalse(self.calls)

    def test_incompatible_or_foreign_output_is_never_overwritten(self):
        self.fixture("numeracy")
        target = self.directory / "per_image.jsonl"
        write(target, "previous")
        with self.assertRaisesRegex(ValueError, "without a run manifest"):
            self.run_task()
        self.assertEqual(target.read_text(), "previous")
        target.unlink()
        summary = self.run_task()
        before = target.read_bytes()
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.run_task(seeds=self.seeds[::-1])
        path = Path(summary["checks"]["numeracy"]["result_path"])
        records = json.loads(path.read_text())
        records[0]["answer"], records[1]["answer"] = records[1]["answer"], records[0]["answer"]
        write(path, records)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.run_task()
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(self.calls, ["numeracy"])

    def test_numeracy_denominator_total_and_average(self):
        self.fixture("numeracy")
        check = self.run_task()["checks"]["numeracy"]
        path = Path(check["summary_path"])
        for bad in ("total:3.66 num:3 avg:0.305", "total:0 num:12 avg:0.305",
                    "total:3.66 num:12 avg:0.31", "total:nan num:12 avg:0.305"):
            write(path, bad)
            with self.assertRaisesRegex(ValueError, "score.txt"):
                self.run_task()

    def test_misaligned_blip_and_unidet_mapping_rejected(self):
        self.fixture("complex")
        checks = self.run_task()["checks"]
        raw = self.directory / "raw"
        for path in (raw / checks["attribute"]["attempt"] / "annotation1_blip/VQA/result/vqa_result.json",
                     Path(checks["spatial"]["result_path"]).with_name("mapping.json")):
            text = path.read_text()
            records = json.loads(text)
            records[0]["question_id"], records[1]["question_id"] = records[1]["question_id"], records[0]["question_id"]
            write(path, records)
            with self.assertRaisesRegex(ValueError, "question_id"):
                self.run_task()
            write(path, text)

    def test_blip_product_checked_even_when_reported_mean_matches(self):
        self.fixture("color")
        check = self.run_task()["checks"]["attribute"]
        path = self.directory / "raw" / check["attempt"] / "annotation1_blip/VQA/result/vqa_result.json"
        records = json.loads(path.read_text())
        records[0]["answer"] = "0.75"
        write(path, records)
        with self.assertRaisesRegex(ValueError, "BLIP question_id 0"):
            self.run_task()

    def test_official_options_and_filename_contract(self):
        for category, names in ev.TASKS.items():
            for name in names:
                _, cmd = ev.command(name, category, self.root)
                self.assertIn(Path(ev.EVALUATORS[name].script).name, cmd)
                if name == "3d_spatial":
                    self.assertFalse(cmd[cmd.index("--outpath") + 1].endswith("/"))
                self.assertEqual("--complex" in cmd, category == "complex" and name in ("spatial", "action"))
        for text in ("under_score", "x/y", "x\ny", "x" * 245):
            with self.assertRaisesRegex(ValueError, "unsafe prompt"):
                runner.bridge.sample_name(text, 0)


@unittest.skipUnless(ev.PYTHON.is_file() and (ev.BENCH / ev.EVALUATORS["complex"].script).is_file(),
                     "local T2I-CompBench and evaluation environment unavailable")
class OfficialReducerTest(unittest.TestCase):
    def test_official_train_and_val_with_four_seeds_and_shuffled_components(self):
        seeds = [701, 702, 703, 704]
        for source, count in (("train", 70), ("val", 300)):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp:
                if source == "train":
                    texts = [text for group, size in (("spatial", 12), ("action", 47), ("spatialaction", 11))
                             for text in (ev.DATA / f"complex_train_{group}.txt").read_text().splitlines()[:size]]
                else:
                    texts = (ev.DATA / "complex_val.txt").read_text().splitlines()
                mapping = dict(enumerate(dict(prompt_id=i, prompt=text, seed=seed)
                                         for i, text in enumerate(texts) for seed in seeds))
                groups = runner.complex_groups(ev.DATA, source, {q: r["prompt"] for q, r in mapping.items()})
                self.assertEqual(set(groups.values()), {"spatial", "action", "spatialaction"})
                components = {}
                for offset, name in enumerate(ev.COMPONENT_FILES):
                    values = {qid: offset * 0.3 + qid / 10000 for qid in reversed(mapping)}
                    components[name] = {qid: (v, dict(question_id=qid, answer=str(v)))
                                        for qid, v in values.items()}
                directory = Path(tmp)
                ev.prepare_complex(directory, mapping, components, source, seeds)
                ev.execute("complex", "complex", directory, seeds)
                components["complex"], audit = ev.verify("complex", directory, mapping)
                self.assertEqual(audit["n_images"], count * 4)
                ev.check_complex(groups, components)
                components["complex"][0], components["complex"][1] = (
                    components["complex"][1], components["complex"][0])
                with self.assertRaisesRegex(ValueError, "complex question_id 0"):
                    ev.check_complex(groups, components)


if __name__ == "__main__":
    unittest.main()
