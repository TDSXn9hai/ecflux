"""CPU-only tests. All pixels, IDs and vote patterns are temporary test fixtures."""

import copy
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import structure_blind as blind  # noqa: E402


PASS = (0, 1, 2)
FAIL = (2, 3, 1)
SPLIT = ("NA", 0, 3)
UNKNOWN = ("NA", "NA", 0)


def write_manifest(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def fixture_rows(root, models=blind.MODELS):
    rows = []
    for pid, category in (("hidden-A", "人物"), ("hidden-B", "建筑")):
        for seed in (1234567, 1234568):
            for model in models:
                path = root / f"secret-{pid}-{seed}-{model}.png"
                info = PngImagePlugin.PngInfo()
                info.add_text("private", "secret-generator-" + model)
                exif = Image.Exif()
                exif[270] = "private-exif"
                exif[274] = 6
                image = Image.new("RGB", (12, 8), (len(rows) + 1, 30, 70))
                image.save(path, pnginfo=info, exif=exif)
                rows.append(dict(prompt_id=pid, category=category, difficulty="hidden-level",
                                 prompt='观察 "</script><b>标记</b>"', focus="手指与物体接触处",
                                 seed=seed, model=model, image_path=str(path),
                                 image_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return rows


def fixture_votes(key, patterns):
    """Input vectors for testing the JSON contract, never used as study results."""
    docs = []
    for r, name in enumerate(blind.REVIEWERS):
        records = [dict(id=e["id"], structure=patterns[e["index"]][r], clarity=r, adherence=3 - r)
                   for e in reversed(key["assignments"][name])]
        docs.append(dict(schema=key["schema"], study_id=key["study_id"], reviewer=name, ratings=records))
    return docs


def contrast(scope, source, target):
    return next(c for c in scope["comparisons"] if (c["source"], c["target"]) == (source, target))


class StudyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.rows = fixture_rows(self.root)
        self.rows[0]["image_path"] = os.path.relpath(self.rows[0]["image_path"], ROOT)
        self.manifest = self.root / "images.jsonl"
        self.study = self.root / "study"
        self.key = self.study / "admin/key.json"
        self.out = self.root / "report"
        write_manifest(self.manifest, self.rows)

    def pack(self):
        self.assertEqual(blind.build(self.manifest, self.study), len(self.rows))
        return json.loads(self.key.read_text())

    def store(self, docs):
        paths = []
        for i, doc in enumerate(docs):
            path = self.root / f"fixture-{i}.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            paths.append(path)
        return paths

    def test_blind_zip_pixels_metadata_and_order(self):
        key = self.pack()
        self.assertEqual(key["rows"], self.rows)
        self.assertEqual(self.key.stat().st_mode & 0o777, 0o600)
        self.assertEqual((self.key.parent.stat().st_mode & 0o077), 0)
        all_tokens, orders = set(), set()
        for name in blind.REVIEWERS:
            with ZipFile(self.study / "packages" / (name + ".zip")) as archive:
                page = archive.read("index.html").decode()
                for secret in ("secret-", "hidden-", "1234567", "image_sha256", "prompt_id", "model\"",
                               "image_path", self.rows[0]["image_sha256"], key["manifest_sha256"],
                               "</script><b>", "admin/key", "__STUDY_DATA__"):
                    self.assertNotIn(secret, page)
                data = json.loads(re.search(r'<script id="study" type="application/json">(.*?)</script>',
                                            page, re.S)[1])
                self.assertEqual(set(data), {"reviewer", "study_id", "schema", "items"})
                self.assertEqual((data["reviewer"], data["study_id"]), (name, key["study_id"]))
                entries = key["assignments"][name]
                self.assertEqual(len(entries), len(self.rows))
                self.assertEqual(archive.namelist(), [f"images/{e['id']}.png" for e in entries] + ["index.html"])
                self.assertEqual(len({i.date_time for i in archive.infolist()}), 1)
                order = tuple(e["index"] for e in entries)
                orders.add(order)
                self.assertEqual(sorted(order), list(range(len(self.rows))))
                for item, entry in zip(data["items"], entries, strict=True):
                    token, index = entry["id"], entry["index"]
                    self.assertNotIn(token, all_tokens)
                    all_tokens.add(token)
                    self.assertEqual(item, dict(id=token, prompt=self.rows[index]["prompt"],
                                                focus=self.rows[index]["focus"]))
                    png = archive.read("images/" + token + ".png")
                    with Image.open(io.BytesIO(png)) as image:
                        self.assertEqual(image.info, {})
                        self.assertEqual(image.size, (8, 12))
                        self.assertEqual(image.getpixel((0, 0)), (index + 1, 30, 70))
        self.assertEqual(len(orders), 3)
        with self.assertRaisesRegex(ValueError, "已存在"):
            self.pack()
        self.assertEqual(json.loads(self.key.read_text()), key)

    def test_bad_manifest_or_pixels_leave_no_package(self):
        for case in ([], self.rows[:-1], self.rows + self.rows[:1]):
            write_manifest(self.manifest, case)
            with self.assertRaises(ValueError):
                blind.build(self.manifest, self.study)
        for field, bad in [("model", "extra"), ("category", "错"), ("difficulty", "错"), ("prompt", "错"),
                           ("focus", ""), ("seed", True), ("seed", 2.5), ("image_sha256", "0" * 64),
                           ("image_path", str(self.root / "missing.png")), ("image_sha256", None)]:
            with self.subTest(field=field, bad=bad):
                rows = copy.deepcopy(self.rows)
                rows[0][field] = bad
                write_manifest(self.manifest, rows)
                with self.assertRaises((ValueError, OSError)):
                    blind.build(self.manifest, self.study)
                self.assertFalse(self.study.exists())
        self.manifest.write_text('{"seed":42,"seed":43}\n')
        with self.assertRaisesRegex(ValueError, "重复 JSON"):
            blind.build(self.manifest, self.study)
        path = self.root / "bad.png"
        path.write_bytes(b"invalid PNG")
        self.rows[0].update(image_path=str(path), image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        write_manifest(self.manifest, self.rows)
        with self.assertRaises(OSError):
            blind.build(self.manifest, self.study)
        self.assertFalse(self.study.exists())

    def test_incomplete_mixed_and_invalid_exports_are_rejected(self):
        key = self.pack()
        original = fixture_votes(key, [PASS] * len(self.rows))
        other = original[1]["ratings"][0]["id"]
        for edit in (lambda doc: doc.update(reviewer="R2"), lambda doc: doc.update(reviewer="unknown"),
                     lambda doc: doc.update(schema="machine"), lambda doc: doc.update(schema=blind.SCHEMA + "-draft"),
                     lambda doc: doc.update(study_id="another"), lambda doc: doc["ratings"].pop(),
                     lambda doc: doc["ratings"][0].update(id=other), lambda doc: doc["ratings"][0].pop("clarity"),
                     lambda doc: doc["ratings"].append(doc["ratings"][0]),
                     lambda doc: doc["ratings"][0].update(structure=True),
                     lambda doc: doc["ratings"][0].update(structure="2"),
                     lambda doc: doc["ratings"][0].update(structure=None),
                     lambda doc: doc["ratings"][0].update(clarity=1.0),
                     lambda doc: doc["ratings"][0].update(clarity="NA"),
                     lambda doc: doc["ratings"][0].update(adherence=4)):
            docs = copy.deepcopy(original)
            edit(docs[0])
            with self.assertRaises(ValueError):
                blind.aggregate(self.key, self.store(docs), self.out)
            self.assertFalse(self.out.exists())
        with self.assertRaisesRegex(ValueError, "三份"):
            blind.aggregate(self.key, self.store(original[:2]), self.out)
        paths = self.store(original)
        write_manifest(self.manifest, self.rows[::-1])
        with self.assertRaisesRegex(ValueError, "清单与密钥"):
            blind.aggregate(self.key, paths, self.out, manifest=self.manifest)
        key["rows"].reverse()
        self.key.write_text(json.dumps(key))
        with self.assertRaisesRegex(ValueError, "密钥校验"):
            blind.aggregate(self.key, paths, self.out)
        self.assertFalse(self.out.exists())

    def test_cli_majority_denominators_and_transitions(self):
        command = [sys.executable, str(ROOT / "scripts/structure_blind.py")]
        subprocess.run([*command, "build", "--manifest", self.manifest, "--out", self.study],
                       check=True, capture_output=True, cwd=self.root, timeout=30)
        key = json.loads(self.key.read_text())
        patterns = [PASS, FAIL, PASS, FAIL,  FAIL, PASS, FAIL, PASS,
                    SPLIT, FAIL, FAIL, FAIL,  UNKNOWN, PASS, PASS, PASS]
        paths = self.store(fixture_votes(key, patterns))
        subprocess.run([*command, "aggregate", "--manifest", self.manifest, "--key", self.key,
                        "--ratings", *paths[::-1], "--out", self.out, "--draws", "80", "--seed", "9"],
                       check=True, capture_output=True, cwd=self.root, timeout=30)
        report = json.loads((self.out / "summary.json").read_text())
        markdown = (self.out / "summary.md").read_text(encoding="utf-8")
        self.assertIn("| base | 1/2 | 50.00% | 1 | 1 | 3/12 | 25.00% 至 75.00%", markdown)
        self.assertIn("| pruned → full | 4/4 | 1/2 | 1/2 | +0.00", markdown)
        items = [json.loads(line) for line in (self.out / "items.jsonl").read_text().splitlines()]
        self.assertEqual([item["status"] for item in items[::4]], ["pass", "fail", "split", "unjudgeable"])
        self.assertEqual(report["protocol"]["draws"], 80)
        overall = report["overall"]
        self.assertEqual((overall["prompts"], overall["requests"]), (2, 4))
        base = overall["models"]["base"]
        self.assertEqual((base["total"], base["decided"], base["failed"], base["failure_rate"]), (4, 2, 1, .5))
        self.assertEqual((base["unjudgeable"], base["split"], base["unresolved_rate"]), (1, 1, .5))
        self.assertEqual((base["na_votes"], base["votes_total"], base["na_vote_rate"]), (3, 12, .25))
        self.assertEqual((base["sensitivity_all_pass"], base["sensitivity_all_fail"]), (.25, .75))
        self.assertEqual((base["clarity"]["mean"], base["adherence"]["mean"]), (1, 2))
        self.assertEqual(base["structure"]["n"], 9)
        missing = report["by_category"]["建筑"]
        self.assertIsNone(missing["models"]["base"]["failure_rate"])
        self.assertIsNone(contrast(missing, "base", "full")["ci95"])
        self.assertEqual(contrast(overall, "base", "pruned")["excluded"], 2)
        for pair in [("base", "pruned"), ("pruned", "full"), ("full", "cloud")]:
            result = contrast(overall, *pair)
            self.assertEqual((result["repairs"], result["new_failures"], result["ci95"]), (1, 1, [0, 0]))
        self.assertEqual(contrast(overall, "pruned", "full")["repair_rate"], .5)
        self.assertEqual(contrast(overall, "full", "cloud")["new_failure_rate"], .5)
        with self.assertRaisesRegex(ValueError, "已存在"):
            blind.aggregate(self.key, paths, self.out, draws=8)

    def test_all_na_and_three_model_subset(self):
        self.rows = [row for row in self.rows if row["model"] != "cloud"]
        write_manifest(self.manifest, self.rows)
        key = self.pack()
        paths = self.store(fixture_votes(key, [("NA",) * 3] * len(self.rows)))
        summary = blind.aggregate(self.key, paths, self.out, draws=20)["overall"]
        self.assertIn("| base | 0/0 | 无定义 |", (self.out / "summary.md").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["comparisons"]), 3)
        self.assertEqual(summary["models"]["base"]["na_vote_rate"], 1)
        self.assertIsNone(summary["agreement"]["fleiss_kappa_binary"])
        self.assertIsNone(summary["models"]["full"]["structure"]["mean"])
        pair = contrast(summary, "pruned", "full")
        self.assertEqual((pair["valid_draws"], pair["paired_n"]), (0, 0))
        for field in ("failure_rate_delta", "ci95", "repair_rate", "new_failure_rate"):
            self.assertIsNone(pair[field])


class StatisticsTest(unittest.TestCase):
    @staticmethod
    def item(category, pid, seed, model, pattern):
        votes = [dict(structure=s, clarity=3, adherence=1) for s in pattern]
        return blind._decision(dict(category=category, prompt_id=pid, seed=seed, model=model), votes)

    def test_agreement_and_one_na_majority(self):
        patterns = [(0, 1, 1), (2, 3, 2), (0, 2, 2), (2, 0, 1), (0, "NA", 0), ("NA", 3, 2)]
        items = [self.item("a", i, 42, "base", p) for i, p in enumerate(patterns)]
        self.assertEqual([i["status"] for i in items[-2:]], ["pass", "fail"])
        agreement = blind._agreement(items)
        self.assertEqual((agreement["complete_n"], agreement["unanimous_binary_n"]), (4, 2))
        self.assertAlmostEqual(agreement["fleiss_kappa_binary"], 1 / 3)
        self.assertEqual(agreement["pairwise"]["R1-R2"], dict(n=4, binary=.5, exact=0))
        self.assertIsNone(blind._agreement(items[:1])["fleiss_kappa_binary"])

    def test_whole_prompt_resampling_and_category_strata(self):
        items = []
        # Two seeds per prompt. Both prompts in A have a net +1 failure.
        # B is a singleton with -2, so every stratified draw must give zero.
        for pid, deltas in enumerate([(1, 0), (0, 1), (-1, -1)]):
            for seed, delta in enumerate(deltas):
                cat = "A" if pid < 2 else "B"
                items.append(self.item(cat, pid, seed, "base", FAIL if delta < 0 else PASS))
                items.append(self.item(cat, pid, seed, "full", FAIL if delta > 0 else PASS))
        result = blind.summarize(items, ["base", "full"], 200, 17)
        overall = result["overall"]["comparisons"][0]
        self.assertEqual((overall["failure_rate_delta"], overall["ci95"]), (0, [0, 0]))
        self.assertEqual(result["by_category"]["A"]["comparisons"][0]["ci95"], [.5, .5])
        self.assertEqual(result, blind.summarize(items[::-1], ["base", "full"], 200, 17))

    def test_direction_and_conditional_denominators(self):
        items = []
        for seed, patterns in enumerate([(FAIL, PASS), (FAIL, PASS), (FAIL, FAIL),
                                         (PASS, FAIL), (PASS, PASS), (PASS, SPLIT)]):
            for name, pattern in zip(("full", "cloud"), patterns):
                items.append(self.item("A", 1, seed, name, pattern))
        pair = blind.summarize(items, ["full", "cloud"], 100, 9)["overall"]["comparisons"][0]
        self.assertEqual((pair["repairs"], pair["new_failures"], pair["paired_n"]), (2, 1, 5))
        self.assertEqual((pair["repair_rate"], pair["new_failure_rate"]), (2 / 3, .5))
        self.assertEqual((pair["failure_rate_delta"], pair["ci95"]), (-.2, [-.2, -.2]))

    def test_resample_keeps_zero_support_prompts_and_uses_pair_denominators(self):
        items = []
        for pid, patterns in enumerate([(FAIL, PASS), (PASS, FAIL), (UNKNOWN, FAIL)]):
            for name, pattern in zip(("base", "full"), patterns):
                items.append(self.item("A", pid, 42, name, pattern))
        result = blind.summarize(items, ["base", "full"], 1000, 71)["overall"]["comparisons"][0]
        self.assertEqual((result["paired_n"], result["excluded"], result["ci95"]), (2, 1, [-1, 1]))
        self.assertEqual(result["failure_rate_delta"], 0)
        self.assertTrue(0 < result["valid_draws"] < 1000)
        with self.assertRaises(ValueError):
            blind.summarize(items, ["base", "full"], 0, 0)


if __name__ == "__main__":
    unittest.main()
