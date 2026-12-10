from pathlib import Path
import tempfile
import unittest
import hashlib
import torch


class ProjectorInitializationTests(unittest.TestCase):
    def test_strict_initialization_restores_without_changing_student(self):
        from ecflux.distill.trainer import initialize_projectors
        from ecflux.distill.losses import HiddenProjectors
        projectors = HiddenProjectors(["double:0"], 2, 3)
        expected = {k: torch.ones_like(v) for k, v in projectors.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "projectors.pt"
            torch.save(expected, path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            initialize_projectors(projectors, {"projectors_init": str(path), "projectors_init_sha256": sha})
            for k, value in projectors.state_dict().items():
                torch.testing.assert_close(value, expected[k])
            with self.assertRaises(ValueError):
                initialize_projectors(projectors, {"projectors_init": str(path), "projectors_init_sha256": "wrong"})

    def test_missing_or_wrong_keys_refused(self):
        from ecflux.distill.trainer import initialize_projectors
        projectors = torch.nn.Linear(2, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "projectors.pt"
            with self.assertRaises(FileNotFoundError):
                initialize_projectors(projectors, {"projectors_init": str(path), "projectors_init_sha256": "x"})
            torch.save({}, path)
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(RuntimeError):
                initialize_projectors(projectors, {"projectors_init": str(path), "projectors_init_sha256": sha})

    def test_fresh_projector_run_rejects_existing_resume(self):
        from ecflux.distill.trainer import require_fresh_output
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "resume").mkdir()
            with self.assertRaises(ValueError):
                require_fresh_output(root)

    def test_fresh_output_allows_entrypoint_configuration_only(self):
        from ecflux.distill.trainer import require_fresh_output
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_config.json").write_text("{}")
            require_fresh_output(root)
