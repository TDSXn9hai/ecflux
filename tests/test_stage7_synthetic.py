"""CPU-only tests for the Stage 7 synthetic training inventory."""

import itertools
import json
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stage7_synthetic as synthetic  # noqa: E402


class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.rows = synthetic.generate()

    def test_deterministic_inventory(self):
        self.assertEqual(self.rows, synthetic.generate())
        categories = ("interaction", "objects", "architecture", "composition")
        self.assertEqual(Counter(r["category"] for r in self.rows), {c: 256 for c in categories})
        self.assertEqual(len({r["seed"] for r in self.rows}), 1024)
        self.assertEqual(len({r["prompt_id"] for r in self.rows}), 1024)
        self.assertEqual(len({synthetic.router.normalize(r["prompt"]) for r in self.rows}), 1024)
        for r in self.rows:
            self.assertEqual(set(r), {"prompt_id", "category", "prompt", "seed"})
            self.assertTrue(r["prompt_id"].startswith(f"synthetic-{r['category']}-"))
            self.assertIs(type(r["seed"]), int)
            self.assertTrue(0 <= r["seed"] < 2**32)
            self.assertRegex(r["prompt"], r"^[A-Z][A-Za-z ,.'-]+\.$")
        synthetic.validate(self.rows, {})

    def test_clothed_adults_and_bound_actions(self):
        interactions = [r["prompt"] for r in self.rows if r["category"] == "interaction"]
        self.assertEqual(sum("two adults" in text for text in interactions), 64)
        for text in interactions:
            self.assertRegex(text, r"\b(an adult|two adults) in .+ and trousers\b")
        for row in self.rows:
            self.assertNotRegex(row["prompt"].lower(), r"\b(child|kid|teen|boy|girl|baby|nude|celebrity|logo)s?\b")
        for place, items, actions in synthetic.SOLO + synthetic.PAIRS:
            prompts = [p for p in interactions if p.startswith(place + ",")]
            self.assertEqual(len(prompts), 16)
            for item, action in itertools.product(items, actions):
                self.assertEqual(sum(action.format(item=item) in p for p in prompts), 1)

    def test_two_group_counts_and_agreement(self):
        counts = Counter()
        for r in self.rows:
            if r["category"] == "composition":
                text = r["prompt"]
                counts[tuple(re.findall(r"\b(?:one|two|three|four)\b", text))] += 1
                self.assertNotRegex(text, r"\bone [\w -]+ are\b|\b(?:two|three|four) [\w -]+ is\b")
        self.assertEqual(counts, {pair: 16 for pair in itertools.product(synthetic.NUMBERS, repeat=2)})

    def test_rejects_duplicates(self):
        for key in ("seed", "prompt_id", "prompt"):
            with self.subTest(key=key):
                rows = self.rows.copy()
                rows[1] = dict(rows[1], **{key: rows[0][key]})
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    synthetic.validate(rows, {})

    def test_rejects_held_out_variants_and_fragments(self):
        text = self.rows[0]["prompt"]
        for reference in ("  " + text.upper().replace(" ", "\t") + "!",
                          " ".join(["Different", *text.split()[1:]]),
                          "A new setting with " + " ".join(text.split()[-8:]),
                          "two green apples"):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                synthetic.validate(self.rows, {reference: "held-out"})

    def test_missing_references_prevent_output(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out.jsonl"
            with self.assertRaises(FileNotFoundError):
                synthetic.write(path, root=Path(folder))
            self.assertFalse(path.exists())

    @unittest.skipUnless((ROOT / "data/benchmarks/geneval/prompts/evaluation_metadata.jsonl").is_file()
                         and (ROOT / "data/benchmarks/T2I-CompBench").is_dir(),
                         "requires local benchmark sources")
    def test_cli_against_real_references(self):
        frozen = ROOT / "data/structure_20261228.jsonl"
        before = frozen.read_bytes()
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "nested/train.jsonl"
            cmd = [sys.executable, "-B", str(ROOT / "scripts/stage7_synthetic.py"), "--out", str(destination)]
            subprocess.run(cmd, cwd=folder, check=True, capture_output=True)
            raw = destination.read_bytes()
            self.assertEqual([json.loads(line) for line in raw.splitlines()], self.rows)
            subprocess.run(cmd, cwd=folder, check=True, capture_output=True)
            self.assertEqual(destination.read_bytes(), raw)
            destination.write_bytes(b"other inventory")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                synthetic.write(destination)
            self.assertEqual(destination.read_bytes(), b"other inventory")
        self.assertEqual(before, frozen.read_bytes())


if __name__ == "__main__":
    unittest.main()
