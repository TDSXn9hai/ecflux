from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class FeatureManifestTests(unittest.TestCase):
    def rows(self):
        return [{"image": f"/images/{i}.png", "caption": f"image {i}", "source": str(i),
                 "image_sha256": f"{i:064x}"} for i in range(640)]

    def test_manifest_roles_and_shape_config_preserved(self):
        from scripts.prepare_alignment_features import build_manifest
        rows = self.rows()
        config = {"resolution": 512, "max_length": 512}
        manifest = build_manifest(rows[:512], rows[512:], config, "a" * 64)
        self.assertEqual(manifest["counts"]["diagnostics"], 640)
        self.assertEqual(sum(r["role"] == "fit" for r in manifest["diagnostics"]), 512)
        self.assertEqual(manifest["config"]["resolution"], 512)
        self.assertNotIn("feature_roles", config)

    def test_duplicate_captions_and_bad_counts_refused(self):
        from scripts.prepare_alignment_features import build_manifest
        rows = self.rows()
        rows[512]["caption"] = rows[0]["caption"]
        with self.assertRaises(ValueError):
            build_manifest(rows[:512], rows[512:], {"resolution": 512, "max_length": 512}, "a" * 64)
        with self.assertRaises(ValueError):
            build_manifest([], [], {"resolution": 512, "max_length": 512}, "a" * 64)
