from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class AlignmentPreparationTests(unittest.TestCase):
    def module(self):
        from scripts import prepare_teacher_alignment
        return prepare_teacher_alignment

    def test_splits_are_deterministic_disjoint_and_unseen(self):
        records = [{"image_sha256": f"{i:03d}", "caption": f"caption {i}"} for i in range(20)]
        module = self.module()
        result = module.partition_records(records, {0, 1, 2}, 2, 2, 3)
        self.assertEqual(result, module.partition_records(records, {0, 1, 2}, 2, 2, 3))
        selected = result["fit"] + result["feature_val"] + result["confirmation"]
        self.assertTrue(all(r["image_sha256"] not in {"000", "001", "002"} for r in selected))
        self.assertEqual(len({r["image_sha256"] for r in selected + result["train"]}), 20)
        self.assertEqual([len(result[k]) for k in ("fit", "feature_val", "confirmation", "train")], [2, 2, 3, 13])
        import itertools
        for a, b in itertools.combinations(result.values(), 2):
            self.assertFalse({r["image_sha256"] for r in a} & {r["image_sha256"] for r in b})
            self.assertFalse({self.module().normalized(r["caption"]) for r in a} &
                             {self.module().normalized(r["caption"]) for r in b})

    def test_caption_duplicates_are_excluded_from_training(self):
        records = [{"image_sha256": f"{i:03d}", "caption": f"caption {i}"} for i in range(10)]
        records[-1]["caption"] = records[0]["caption"].upper()
        result = self.module().partition_records(records, set(), 1, 1, 1)
        captions = {" ".join(r["caption"].casefold().split()) for r in result["train"]}
        self.assertNotIn("caption 0", captions)

    def test_insufficient_unseen_candidates_refused(self):
        records = [{"image_sha256": str(i), "caption": str(i)} for i in range(4)]
        with self.assertRaises(ValueError):
            self.module().partition_records(records, {0, 1}, 1, 1, 1)

    def test_relative_source_images_resolved_before_relocation(self):
        result = self.module().absolute_records([{"image": "images/a.png"}], Path("/data/source"))
        self.assertEqual(result[0]["image"], "/data/source/images/a.png")

    def test_protected_output_refused(self):
        with self.assertRaises(ValueError):
            self.module().validate_output(Path("/repo"), Path("/repo/data/val/new"))


if __name__ == "__main__":
    unittest.main()
