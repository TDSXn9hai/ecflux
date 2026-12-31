"""CPU-only fixtures. No generated study data or checkpoints are read."""

from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stage7_candidate_review as review  # noqa: E402

images = review.images
MODELS = ("full", "vel_s681_800")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fixtures():
    prompts = [dict(prompt_id=f"{cat}-{i:03}", category=cat, difficulty="standard" if i <= 20 else "hard",
                    prompt=f"hidden prompt {cat} {i}", focus=f"观察连接处 {i}")
               for cat in review.CATEGORIES for i in range(1, 41)]
    write_rows(images.SOURCE, prompts)
    for m, model in enumerate(MODELS):
        folder = images.OUT / model
        folder.mkdir(parents=True)
        config = dict(model=model, seeds=images.SEEDS, side=512, steps=20, cfg=4, batch=1, dtype="bf16",
                      prompts_sha256=images.digest(images.SOURCE), transformer="hidden checkpoint")
        (folder / "settings.json").write_text(json.dumps(config))
        info = PngImagePlugin.PngInfo()
        info.add_text("private", model)
        rows = []
        for i, (path, row) in enumerate(images.jobs(prompts, model)):
            image = Image.new("RGB", (512, 512), (m, i, 30))
            image.putpixel((511, 511), (60, 70, 80))
            image.save(path, pnginfo=info, compress_level=1)
            row["image_sha256"] = images.digest(path)
            path.with_suffix(".json").write_text(json.dumps(row))
            rows.append(row)
        write_rows(folder / "manifest.jsonl", rows[::-1])


class CandidateStudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        mock = patch.multiple(images, ROOT=cls.root, SOURCE=cls.root / "prompts.jsonl",
                              OUT=cls.root / "stage/structure")
        mock.start()
        cls.addClassCleanup(mock.stop)
        fixtures()
        cls.study = cls.root / "study"
        cls.packages = cls.study / "packages"
        cls.key_path = cls.study / "admin/key.json"
        with redirect_stdout(io.StringIO()):
            review.main(["build", "--models", *MODELS, "--out", str(cls.study), "--batches", "6"])
        cls.key = json.loads(cls.key_path.read_text())
        cls.replies = []
        for name, batch in cls.key["batches"].items():
            template = (cls.packages / name / f"{name}.tsv").read_text().splitlines()
            entries = dict(batch["entries"])
            lines = [template[0]]
            for line in template[1:][::-1]:
                code, _, _ = line.split("\t")
                index = entries[code]
                lines.append(f"{code}\t{review.GRADES[index % 5]}\t核对边缘 {index}")
            path = cls.root / f"{name}.tsv"
            path.write_text("\n".join(lines) + "\n")
            cls.replies.append(path)

    def test_private_key_balanced_packages_and_pixels(self):
        self.assertEqual(self.key_path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.key_path.parent.stat().st_mode & 0o777, 0o700)
        indices, codes = [], set()
        for name, batch in self.key["batches"].items():
            folder = self.packages / name
            self.assertEqual({p.name for p in folder.iterdir()}, {
                "REVIEW.txt", "focus.tsv", f"{name}.tsv", *(f"{i:03}.png" for i in range(1, 6))})
            entries = batch["entries"]
            self.assertEqual(Counter(index // 240 for _, index in entries), {0: 40, 1: 40})
            indices.extend(index for _, index in entries)
            codes.update(code for code, _ in entries)
            text = "".join(p.read_text() for p in folder.iterdir() if p.suffix != ".png")
            for secret in (*MODELS, "hidden", "prompt_id", "image_path", "image_sha256", "people-", "standard",
                           "settings", str(self.root), self.key["rows"][0]["image_sha256"]):
                self.assertNotIn(secret, text)
            self.assertEqual((folder / "focus.tsv").read_text().splitlines(),
                             [f"{code}\t{self.key['rows'][idx]['focus']}" for code, idx in entries])
            with Image.open(folder / "001.png") as sheet:
                self.assertEqual((sheet.size, sheet.info), ((2080, 2176), {}))
                for i, (_, idx) in enumerate(entries[:16]):
                    x, y = i % 4 * 520 + 4, i // 4 * 544 + 28
                    self.assertEqual(sheet.getpixel((x, y)), (*divmod(idx, 240), 30))
                    self.assertEqual(sheet.getpixel((x + 511, y + 511)), (60, 70, 80))
        self.assertEqual(sorted(indices), list(range(480)))
        self.assertEqual(len(codes), 480)
        self.assertNotEqual(indices, sorted(indices))
        with self.assertRaisesRegex(ValueError, "已存在"):
            review.build(MODELS, self.study)

    def test_cli_batch_import_and_trace(self):
        report = self.root / "report"
        with redirect_stdout(io.StringIO()):
            review.main(["summary", "--key", str(self.key_path), "--out", str(report),
                         "--ratings", *map(str, self.replies[::-1])])
        summary = json.loads((report / "summary.json").read_text())
        self.assertEqual(summary["protocol"]["draws"], 10000)
        self.assertEqual(summary["overall"]["models"][MODELS[1]]["judged"], 192)
        self.assertEqual(summary["overall"]["comparisons"][0]["paired_n"], 192)
        rows = images.read(report / "observations.jsonl")
        self.assertEqual(len(rows), 480)
        for row in rows:
            entries = self.key["batches"][row["batch"]]["entries"]
            code, index = entries[(row["page"] - 1) * 16 + row["tile"] - 1]
            self.assertEqual(row["code"], code)
            self.assertIs(row["human"], False)
            self.assertEqual(row["reason"], f"核对边缘 {index}")
            self.assertEqual(row["image_sha256"], self.key["rows"][index]["image_sha256"])
            self.assertEqual(row["ai_severity"], review.GRADES[index % 5])

    def test_reject_bad_votes_mixed_or_incomplete_batches(self):
        first, *rest = self.replies
        header, line, *others = first.read_text().splitlines()
        code, grade, _ = line.split("\t")
        invalid = self.root / "invalid.tsv"
        for replacement in ([], [line, line], [f"{code}\t4\t错误"], [f"{code}\t{grade}\t  "],
                            [rest[0].read_text().splitlines()[1]], [line + "\textra"]):
            invalid.write_text("\n".join([header, *replacement, *others]))
            with self.assertRaises(ValueError):
                review._collect(self.key, self.packages, [invalid, *rest])
        invalid.write_text(first.read_text().replace(self.key["study_id"], "other"))
        for paths in ([invalid, *rest], [first, first, *rest], rest):
            with self.assertRaises(ValueError):
                review._collect(self.key, self.packages, paths)

    def test_binding_and_input_audit(self):
        out = self.root / "bad"
        wrong = self.root / "key.json"
        wrong.write_text(self.key_path.read_text().replace(MODELS[1], "other"))
        with self.assertRaisesRegex(ValueError, "密钥"):
            review.aggregate(wrong, self.replies, out)
        for name in ("001.png", "focus.tsv"):
            file = self.packages / "B001" / name
            data = file.read_bytes()
            try:
                file.write_bytes(data + b"x")
                with self.assertRaisesRegex(ValueError, name):
                    review._collect(self.key, self.packages, self.replies)
            finally:
                file.write_bytes(data)
        image = images.ROOT / self.key["rows"][0]["image_path"]
        self.addCleanup(image.write_bytes, image.read_bytes())
        image.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "出图核验"):
            review.aggregate(self.key_path, self.replies, out)
        self.assertFalse(out.exists())

    def test_missing_seed_and_invalid_names(self):
        out = self.root / "broken"
        for names in (["full"], ["full", "full"], ["full", "../other"]):
            with self.assertRaises(ValueError):
                review.build(names, out)
        with self.assertRaisesRegex(ValueError, "独立"):
            review.build(MODELS, images.OUT.parent / "ai_review/candidate")
        path = images.ROOT / self.key["rows"][0]["image_path"]
        sidecar = path.with_suffix(".json")
        self.addCleanup(sidecar.write_bytes, sidecar.read_bytes())
        sidecar.write_text(json.dumps(dict(self.key["rows"][0], seed=813)))
        with self.assertRaisesRegex(ValueError, "出图核验"):
            review.build(MODELS, out)
        self.assertFalse(out.exists())


class StatisticsTest(unittest.TestCase):
    def test_denominators_transitions_and_extremes(self):
        models = [*MODELS, "third_long_name"]
        rows = []
        for category in review.CATEGORIES:
            for i, pair in enumerate([(2, 0), (3, 1), (1, 2), (3, 3), ("NA", 3), (0, "NA")]):
                for model, grade in zip(models, (*pair, "NA")):
                    rows.append(dict(model=model, category=category, prompt_id=f"{category}-{i // 2}",
                                     seed=images.SEEDS[i % 2], ai_severity=str(grade)))
        result = review.summarize(rows, models, 500)
        self.assertEqual(result, review.summarize(rows[::-1], models, 500))
        group = result["people"]
        self.assertEqual(len(group["comparisons"]), 3)
        a = group["models"][models[0]]
        self.assertEqual((a["severe"], a["judged"], a["rate"], a["lower"], a["upper"]), (3, 5, .6, .5, 4 / 6))
        pair, unknown, _ = group["comparisons"]
        self.assertEqual((pair["paired_n"], pair["repairs"], pair["new_failures"]), (4, 2, 1))
        self.assertEqual((pair["repair_rate"], pair["new_failure_rate"]), (2 / 3, 1))
        self.assertEqual((pair["repair_rate_ci95"], pair["new_failure_rate_ci95"]), ([0, 1], [1, 1]))
        self.assertEqual(pair["failure_rate_delta"], -.25)
        self.assertAlmostEqual(pair["lower"], -1 / 6)
        self.assertAlmostEqual(pair["upper"], 1 / 6)
        self.assertTrue(0 < pair["valid_draws"] < 500)
        self.assertEqual((unknown["paired_n"], unknown["valid_draws"]), (0, 0))
        for key in ("failure_rate_delta", "ci95", "repair_rate", "new_failure_rate",
                    "repair_rate_ci95", "new_failure_rate_ci95"):
            self.assertIsNone(unknown[key])
        third = group["models"][models[2]]
        self.assertEqual((third["rate"], third["ci95"], third["lower"], third["upper"]), (None, None, 0, 1))
        self.assertEqual(third["counts"], {"0": 0, "1": 0, "2": 0, "3": 0, "NA": 6})

    def test_whole_prompt_draws_in_each_category(self):
        rows = []
        for cat, grades in zip(review.CATEGORIES, [(2, 0), (0, 0), (2, 2)]):
            for pid in range(3):
                for seed, grade in zip(images.SEEDS, grades[::-1] if pid % 2 else grades):
                    for model, score in zip(MODELS, (0, grade)):
                        rows.append(dict(category=cat, prompt_id=f"{cat}-{pid}", seed=seed,
                                         model=model, ai_severity=str(score)))
        report = review.summarize(rows, MODELS, 200)
        for cat, rate in zip((*review.CATEGORIES, "overall"), [.5, 0, 1, .5]):
            self.assertEqual(report[cat]["models"][MODELS[1]]["ci95"], [rate, rate])
            self.assertEqual(report[cat]["comparisons"][0]["ci95"], [rate, rate])


if __name__ == "__main__":
    unittest.main()
