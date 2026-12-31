import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import stage7_repeat as repeat, stage7_results as results


class ResultsTests(unittest.TestCase):
    def test_change_direction_and_visibility(self):
        for left in ("0", "1", "2", "3", "NA"):
            self.assertEqual(repeat.change(left, "NA"), "na")
            self.assertEqual(repeat.change("NA", left), "na")
        self.assertEqual(repeat.change("3", "1"), "repair")
        self.assertEqual(repeat.change("0", "2"), "new_failure")
        self.assertEqual(repeat.change("2", "3"), "unchanged")
        self.assertEqual(repeat.change("1", "0"), "unchanged")

    def test_distinct_seeds_and_budgets(self):
        def score(n):
            return {"macro": n, "categories": dict.fromkeys("abcd", n)}

        groups = {"long": dict(arms=["x"], seeds=[683, 684], steps=2400),
                  "short": dict(arms=["x"], seeds=[681, 682], steps=800)}
        data = dict(historical={"full": score(.24)}, groups={
            "short": dict(models={"x": {"by_seed": {"681": score(.21)}}}),
            "long": dict(models={"x": {"by_seed": {"683": score(.22), "684": score(.23)}}})})
        runs = {name: {"complete": True} for name in
                ("full", "x_mix_s681_800", "x_mix_s683_2400", "x_mix_s684_2400")}
        runs["x_mix_s682_800"] = {"complete": False}
        summary = dict(groups=groups, metrics={"hps": data, "clip": data}, runs=runs)
        values = results.preference_scores(summary, 1024)
        self.assertEqual([v["hps_1024"] for v in values.values()], [.24, .21, .22, .23])
        data["historical"]["full"]["macro"] = .33
        with self.assertRaises(ValueError):
            results.preference_scores(summary, 1024)

    def test_repeated_ai_review_is_not_an_extra_image(self):
        with TemporaryDirectory() as directory, patch.object(results.images, "prompts",
                                                             return_value=[{"prompt_id": "p"}]):
            root = Path(directory)
            rows = [dict(model="x", prompt_id="p", seed=s, image_sha256=str(s),
                         human=False, ai_severity="NA") for s in results.images.SEEDS]

            def put(path, data):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(r) + "\n" for r in data))

            put(root / "structure/x/aux.jsonl", rows)
            put(root / "ai_review/observations.jsonl", rows)
            repeat = root / "repeat_round/report/observations.jsonl"
            put(repeat, rows[::-1])
            self.assertEqual(results.structure_counts(root), {"x": (2, 4)})
            for invalid in [rows[:1], rows * 2, [dict(rows[0], image_sha256="invalid"), rows[1]]]:
                put(repeat, invalid)
                with self.assertRaises(ValueError):
                    results.structure_counts(root)
