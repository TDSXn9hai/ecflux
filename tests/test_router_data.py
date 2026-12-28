"""CPU-only checks of the pinned router inventory and its isolation rules."""

import json
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import prepare_router_data as data  # noqa: E402


class GroupTests(unittest.TestCase):
    def test_normalization_multiset_and_relations(self):
        self.assertEqual(data.normalize("  \uff21\tBlue,  BOAT!"), "a blue boat")
        for left, right in (
            ("a blue cup and a red plate", "the red cup and a blue plate."),
            ("a book on the left of a cup", "a cup on the right of the book"),
            ("a phone behind a vase", "the vase in front of a phone"),
            ("The laptop sat on top of the desk", "the laptop sat on a desk"),
            ("a cubic block and a cylindrical bottle", "a cubic block and a cylindrical water bottle"),
        ):
            groups = data.near_groups({"a": {"prompt": left}, "b": {"prompt": right}})
            self.assertEqual(groups["a"], groups["b"], (left, right))

    def test_complex_threshold_after_articles_and_transitive_closure(self):
        for category, n, joined in (
            ("complex", 5, False), ("complex", 6, True), ("complex", 7, True),
            ("shape", 6, False), ("color", 7, False), ("color", 8, True),
        ):
            with self.subTest(category=category, tokens=n):
                tail = " ".join(f"w{i}" for i in range(n - 2))
                sources = {pid: dict(category=category, prompt=f"the {left} an {right} a {tail}")
                           for pid, left, right in (("first", "red", "big"), ("bridge", "red", "small"),
                                                    ("last", "blue", "small"))}
                groups = data.near_groups(sources)
                self.assertEqual(groups["first"] == groups["last"], joined)

    def test_protected_directories_and_preflight(self):
        for directory in (data.ORIGINAL, data.V1, data.V2):
            with self.assertRaisesRegex(ValueError, "protected"):
                data.publish(directory, {})
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "existing").write_bytes(b"keep")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                data.publish(out, {"new": b"x", "existing": b"changed"})
            self.assertFalse((out / "new").exists())
            self.assertEqual((out / "existing").read_bytes(), b"keep")
            with self.assertRaisesRegex(ValueError, "missing"):
                data.publish(out, {"new": b"abc"}, check=True)
            self.assertFalse((out / "new").exists())


@unittest.skipUnless(data.BENCHMARK.is_dir(), "requires pinned local T2I-CompBench sources")
class FrozenDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.out = Path(temp.name) / "v3"
        cls.audit = data.prepare(out=cls.out)
        cls.sources, cls.fingerprints = data.read_sources(data.BENCHMARK)
        cls.groups = data.near_groups(cls.sources)
        cls.old, pools = data.original_sample(cls.sources)
        cls.v1 = data.repair(cls.old, pools, cls.sources, data.near_groups(cls.sources, version=1))
        cls.rows = [json.loads(line) for line in (cls.out / "prompts.jsonl").read_bytes().splitlines()]

    def test_pinned_sources_and_old_inventory(self):
        self.assertEqual(len(self.fingerprints), 16)
        self.assertEqual(len(self.sources), 8000)
        self.assertEqual(data.sha256(data.jsonl(self.old)), data.OLD_SHA256)
        if data.ORIGINAL.is_dir():
            self.assertEqual(data.jsonl(self.old), (data.ORIGINAL / "prompts.jsonl").read_bytes())
            manifest = json.loads((data.ORIGINAL / "split_manifest.json").read_bytes())
            self.assertEqual(manifest["source_sha256"], self.fingerprints)
            self.assertEqual(manifest["benchmark_commit"], data.COMMIT)
        self.assertEqual(len(self.audit["source_train_raw_overlap"]), 2)
        self.assertEqual(len(self.audit["source_train_normalized_overlap"]), 6)
        self.assertEqual(len(self.audit["original_cross_split_groups"]), 43)
        self.assertEqual(self.audit["replacements"], 41)
        self.assertEqual(self.audit["pilot_replacements"], 5)

    def test_all_official_indices_order_counts_and_isolation(self):
        self.assertEqual(len({r["prompt_id"] for r in self.rows}), 2960)
        self.assertEqual(Counter(r["split"] for r in self.rows), dict(train=392, dev=84, calib=84, test=2400))
        for category in data.CATEGORIES:
            rows = [r for r in self.rows if r["category"] == category]
            self.assertEqual(len(rows), 370)
            self.assertEqual([r["split"] for r in rows if r["pilot"]], ["train"] * 10)
            test = [r for r in rows if r["split"] == "test"]
            source = data.BENCHMARK / f"examples/dataset/{category}_val.txt"
            self.assertEqual([(r["official_idx"], r["prompt"]) for r in test],
                             list(enumerate(source.read_text(encoding="utf-8").splitlines())))
        for key in ("group_id", "prompt"):
            owners = {}
            for row in self.rows:
                value = row[key] if key == "group_id" else data.normalize(row[key])
                self.assertEqual(owners.setdefault(value, row["split"]), row["split"])

    def test_complex_repairs_minimize_v1_regeneration(self):
        self.assertEqual(data.sha256(data.jsonl(self.v1)), data.V1_SHA256)
        self.assertEqual(self.groups["complex-train-0243"], self.groups["complex-val-0083"])
        for train_id in ("0108", "0172"):
            self.assertEqual(self.groups["complex-train-0073"], self.groups[f"complex-train-{train_id}"])
        self.assertNotIn("complex-train-0073", {r["prompt_id"] for r in self.rows})
        changes = {}
        for a, b in zip(self.v1, self.rows, strict=True):
            if a["category"] != "complex":
                self.assertEqual(a, b)
            self.assertEqual((a["split"], a["pilot"]), (b["split"], b["pilot"]))
            if a["prompt_id"] != b["prompt_id"]:
                changes[a["prompt_id"]] = b["prompt_id"]
        self.assertEqual(changes, {"complex-train-0199": "complex-train-0050",
                                   "complex-train-0152": "complex-train-0459",
                                   "complex-train-0243": "complex-train-0099",
                                   "complex-train-0010": "complex-train-0451"})
        self.assertEqual(data.sha256(data.jsonl(self.rows)),
                         "5865599fc2ce88d9456c5f38f35716c5df1192c09745b8d1f8209bd25f305732")

    def test_every_complex_one_word_pair_shares_a_group(self):
        # Independent pairwise check of the full source, including unselected train rows.
        by_length = {}
        for pid, row in self.sources.items():
            if row["category"] != "complex":
                continue
            words = [w for w in data.normalize(row["prompt"]).split() if w not in {"a", "an", "the"}]
            if len(words) < 6:
                continue
            bucket = by_length.setdefault(len(words), [])
            for other_pid, other in bucket:
                if sum(x != y for x, y in zip(words, other)) == 1:
                    self.assertEqual(self.groups[pid], self.groups[other_pid], (pid, other_pid))
            bucket.append((pid, words))

    def test_latency_is_frozen_and_independent(self):
        rng = random.Random(20261225)
        expected = []
        for category in data.CATEGORIES:
            test = [r for r in self.rows if r["category"] == category and r["split"] == "test"]
            expected.extend(test[i] for i in sorted(rng.sample(range(300), 12)))
        self.assertEqual(len({r["prompt_id"] for r in expected}), 96)
        latency = (self.out / "latency_prompts.jsonl").read_bytes()
        self.assertEqual(data.jsonl(expected), latency)
        self.assertEqual(data.jsonl(data.latency_sample(self.v1)), latency)
        self.assertEqual(data.sha256(latency), "b0c66d9e884b65334b4c40aaaba3cc27494233f951a8603e1d04a6d98c9ac2d2")

    def test_rebuild_raw_original_and_frozen_bytes(self):
        data.prepare(out=self.out, check=True)
        original = self.out.parent / "old.jsonl"
        original.write_bytes(data.jsonl(self.old))
        data.prepare(out=self.out, frozen=original, check=True)
        replay = self.out.parent / "replay"
        with patch.object(data.random, "Random", side_effect=AssertionError("unexpected RNG")):
            data.prepare(out=replay, frozen=self.out / "sampling_table.json")
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()},
                         {p.name: p.read_bytes() for p in replay.iterdir()})

    def test_reject_tampered_inventory_and_sources(self):
        for field, bad in (("official_idx", True), ("prompt", "changed"), ("group_id", "fake"),
                           ("prompt_id", self.rows[1]["prompt_id"]), ("pilot", 1), ("split", "test")):
            with self.subTest(field=field), self.assertRaises(ValueError):
                data.audit_rows([dict(self.rows[0], **{field: bad}), *self.rows[1:]], self.sources, self.groups)
        swapped = self.rows.copy()
        swapped[70], swapped[71] = swapped[71], swapped[70]
        with self.assertRaisesRegex(ValueError, "order"):
            data.audit_rows(swapped, self.sources, self.groups)
        read_bytes = Path.read_bytes
        with patch.object(Path, "read_bytes", lambda p: read_bytes(p).replace(b"a ", b"A ", 1)):
            with self.assertRaisesRegex(ValueError, "source SHA256"):
                data.read_sources(data.BENCHMARK)
        bad = self.out.parent / "bad.json"
        table = json.loads((self.out / "sampling_table.json").read_bytes())
        table["latency"]["color"].reverse()
        bad.write_bytes(data.json_bytes(table))
        with self.assertRaisesRegex(ValueError, "latency SHA256"):
            data.prepare(out=self.out, frozen=bad, check=True)


if __name__ == "__main__":
    unittest.main()
