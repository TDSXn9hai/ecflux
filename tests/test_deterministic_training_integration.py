"""Opt-in deterministic training exercises logs and safe deadline termination."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

class DeterministicIntegrationTests(unittest.TestCase):
    def test_deadline_saves_resume_not_final(self):
        from ecflux.data import SyntheticCachedDataset
        from ecflux.distill.trainer import train
        from ecflux.flux_utils import tiny_transformer
        cfg = {"seed": 42, "distill": {"use_hid": False, "use_attn": False, "robust": False},
               "teacher": {"embeds_key": "prompt_embeds"}, "train": {
                   "deterministic_plan": True, "global_batch_size": 2, "micro_batch_size": 1,
                   "max_steps": 1, "use_8bit_adam": False, "mixed_precision": "no",
                   "gradient_checkpointing": False, "num_workers": 0, "save_every": 0,
                   "deadline_utc": "2020-01-01T00:00:00Z"}}
        with tempfile.TemporaryDirectory() as directory:
            train(tiny_transformer(), tiny_transformer(seed=1), SyntheticCachedDataset(n=4),
                  cfg, torch.device("cpu"), directory)
            root = Path(directory)
            self.assertFalse((root / "final").exists())
            self.assertTrue((root / "resume" / "stochastic_plan.json").is_file())
            self.assertEqual(json.loads((root / "deadline_stop.json").read_text())["step"], 0)

if __name__ == "__main__":
    unittest.main()
