from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class TeacherDriverTests(unittest.TestCase):
    def module(self):
        from scripts import teacher_alignment_driver
        return teacher_alignment_driver

    def test_teacher_paths_keys_maps_and_shared_budget(self):
        module = self.module()
        root, repo = Path("/root/experiment"), Path("/root/repo")
        configs = [module.build_config(name, 173, repo, root, {4: .2, 9: .05}, 800)
                   for name in ("V4", "V4H4", "V9", "V9H9")]
        self.assertEqual([c["train"]["max_steps"] for c in configs], [800] * 4)
        self.assertTrue(all(c["train"]["global_batch_size"] == 64 for c in configs))
        self.assertEqual([c["teacher"]["embeds_key"] for c in configs],
                         ["prompt_embeds", "prompt_embeds", "teacher_prompt_embeds", "teacher_prompt_embeds"])
        self.assertEqual(configs[1]["distill"]["teacher_hidden_layers"], ["double:3", "double:4", "single:11"])
        self.assertEqual(configs[3]["distill"]["teacher_hidden_layers"], ["double:5", "double:7", "single:13"])
        self.assertEqual([c["distill"]["lambda_hid"] for c in configs], [0., .2, 0., .05])
        self.assertTrue(all(c["distill"]["use_attn"] is False for c in configs))
        self.assertTrue(all(c["train"]["deterministic_plan"] for c in configs))
        self.assertEqual(len({str(c["data"]["sources"]) for c in configs}), 1)

    def test_unknown_group_and_unvalidated_weight_refused(self):
        module = self.module()
        with self.assertRaises(ValueError):
            module.build_config("other", 173, Path("/root/repo"), Path("/root/out"), {4: .2, 9: .05}, 800)
        with self.assertRaises(ValueError):
            module.build_config("V4H4", 173, Path("/root/repo"), Path("/root/out"), {4: 0., 9: .05}, 800)

    def test_resource_probe_activates_hidden_from_first_step(self):
        cfg = self.module().build_config("V4H4", 173, Path("/root/repo"), Path("/root/out"), {4: .2, 9: .05}, 20)
        self.assertFalse(cfg["distill"].get("progressive", True))

    def test_calibration_cross_config_records_rejected(self):
        import json, hashlib
        repo = Path("/root/repo")
        identity = {"student": str(repo / "weights/hf_models/ecflux/stage5_main_pruned"),
                    "teacher": str(repo / "weights/FLUX.2-klein-base-4B")}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        manifest = {"identity": identity, "config_hash": digest}
        summary = progress = {"config_hash": digest}
        records = [{"config_hash": "wrong"}]
        with self.assertRaises(ValueError):
            self.module().validate_calibration_identity(summary, progress, manifest, records, repo, 4)


if __name__ == "__main__":
    unittest.main()
