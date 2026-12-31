import csv
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import save_file

from scripts import stage7_inventory as inventory


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(student, seed, steps, *, mixed=False, teacher="9B"):
    losses = {f"use_{k}": teacher is not None for k in ("vel", "hid", "attn")}
    losses.update(lambda_vel=1.0, lambda_hid=0.1, lambda_attn=0.12)
    return dict(student=str(student), seed=seed, train={"max_steps": steps}, distill=losses,
                paths={"teacher_pipeline": f"weights/FLUX.2-klein-base-{teacher or '9B'}"},
                data={"fixed_mix_seed": 20261228} if mixed else {})


def checkpoint(folder, width, value, extra):
    folder.mkdir(parents=True, exist_ok=True)
    save_file({"w": np.full((2, width), value, dtype=np.float32),
               "b": np.zeros(width, dtype=np.float32)}, str(folder / inventory.MODEL))
    write_json(folder / inventory.SPEC, dict(base_config={"width": width}, double=[], single=[], extra=extra))


class InventoryTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.stage = self.root / inventory.STAGE7
        self.out = self.stage / "preview"
        self.models = []
        manifest = []
        for index, suffix in enumerate(("pruned", "long")):
            folder = self.root / inventory.HISTORY / f"stage5_main_{suffix}"
            extra = {"history": dict(params_final=9, trained_steps=10000)} if not index else {}
            checkpoint(folder, 3, index, extra)
            # The config next to pruned belongs to the subsequent training run.
            write_json(folder / "run_config.json",
                       {"config": config(inventory.STUDENT, 42, 20000 if index else 4000)})
            self.models.append(folder / inventory.MODEL)
            for path in folder.iterdir():
                manifest.append(f"{sha(path)}  {path.relative_to(self.root / 'weights')}\n")
        (self.root / "weights/MODEL_SHA256SUMS").write_text("".join(manifest))
        for i, arm in enumerate(("P", "D", "F", "P31")):
            folder = self.root / inventory.PRUNING / arm
            steps, width = (10000 if arm == "D" else 12000), (4 if arm == "P31" else 3)
            receipt = dict(arm=arm, seed=681, smoke=False, attempted_steps=12000,
                           trained_steps=steps, params_final=3 * width)
            write_json(folder / "complete.json", receipt)
            checkpoint(folder / "final", width, i + 2, {"history": {"trained_steps": steps}})
            self.models.append(folder / "final" / inventory.MODEL)

        self.audit = {}
        self.rf = self.add_training("rf_s681_800", inventory.STUDENT, 681, 800, teacher=None)
        self.cap = self.add_training("capp31_mix_s683_2400", self.models[-1].parent, 683, 2400,
                                     mixed=True, teacher="4B")
        self.audit_path = self.stage / "audit_hash.json"
        self.save_audit()

    def add_training(self, name, student, seed, steps, **options):
        folder = self.stage / "train" / name
        write_json(folder / "run_config.json", {"config": config(student, seed, steps, **options)})
        if student != inventory.STUDENT:
            write_json(folder / "protocol.json", dict(source_sha256=sha(student / inventory.MODEL),
                                                       spec_sha256=sha(student / inventory.SPEC)))
        checkpoint(folder / "final", 4 if student != inventory.STUDENT else 3, seed, {"distill": {}})
        digest = sha(folder / "final" / inventory.MODEL)
        write_json(folder / "complete.json", dict(sha256=digest, last_step=f"step={steps-1} loss=1"))
        self.audit[name] = dict(hash_rechecked=True, sha256=digest, max_step=steps, seed=seed)
        return folder

    def save_audit(self):
        write_json(self.audit_path, {"train": self.audit})

    def generate(self, count=None):
        with patch("sys.stdout", new=io.StringIO()):
            inventory.generate(self.root, self.out, count)
        with (self.out / "checkpoints.csv").open(newline="") as stream:
            return {r["name"]: r for r in csv.DictReader(stream)}

    def test_complete_inventory_and_read_budget(self):
        # No completion marker, hidden staging folder and unrelated checkpoints.
        for path in ("train/unfinished/final", "train/.tmp", "pruning/full/s681_m4/drift",
                     "train/rf_s681_800/step_1"):
            folder = self.stage / path
            write_json(folder / "complete.json", {})
            (folder / inventory.MODEL).write_bytes(b"must not be read")

        opened = []
        original = Path.open

        def check_open(path, *args, **kwargs):
            if path.name == inventory.MODEL:
                self.assertIn(path, self.models)
                opened.append(path)
            return original(path, *args, **kwargs)

        with patch.object(Path, "open", check_open):
            with patch.object(inventory, "safe_open", wraps=inventory.safe_open) as safe:
                rows = self.generate(2)
        self.assertCountEqual(opened, self.models)
        self.assertCountEqual([c.args[0] for c in safe.call_args_list], self.models)
        self.assertEqual(set(rows), {"pruned", "full", "prune_P", "prune_D", "prune_F", "prune_P31",
                                     self.cap.name, self.rf.name})
        self.assertEqual(rows["pruned"]["prune_seed"], "")
        self.assertEqual(rows["pruned"]["train_steps"], "")
        self.assertEqual(rows["prune_D"]["prune_steps"], "10000")
        self.assertEqual(rows["full"]["train_seed"], "42")
        self.assertEqual(rows["full"]["train_steps"], "20000")
        self.assertEqual(rows["full"]["teacher"], "FLUX.2-klein-base-9B")
        rf, cap = rows[self.rf.name], rows[self.cap.name]
        self.assertEqual((rf["mixed"], rf["teacher"], rf["prune_seed"], rf["prune_steps"]),
                         ("false", "none", "", "10000"))
        self.assertEqual((cap["train_seed"], cap["train_steps"], cap["teacher"], cap["mixed"]),
                         ("683", "2400", "FLUX.2-klein-base-4B", "true"))
        self.assertEqual((cap["kind"], cap["prune_source"], cap["prune_seed"], cap["prune_steps"]),
                         ("stage7_train", "prune_P31", "681", "12000"))
        self.assertEqual((rf["dit_params"], cap["dit_params"]), ("9", "12"))
        self.assertEqual({p.name for p in self.out.iterdir()}, {"checkpoints.csv", "SHA256SUMS"})
        expected = []
        for row in rows.values():
            self.assertFalse(Path(row["path"]).is_absolute())
            for filename, field in ((inventory.MODEL, "model_sha256"), (inventory.SPEC, "prune_spec_sha256")):
                path = Path(row["path"]) / filename
                self.assertEqual(row[field], sha(self.root / path))
                expected.append(f"{row[field]}  {path}")
        self.assertEqual((self.out / "SHA256SUMS").read_text().splitlines(), expected)

    def test_pending_rows_and_strict_count(self):
        del self.audit[self.rf.name]
        self.audit[self.cap.name]["hash_rechecked"] = False
        self.save_audit()
        for count in (0, 2, 62):
            with self.assertRaisesRegex(ValueError, "pending audit"):
                self.generate(count)
            self.assertFalse(self.out.exists())
        rows = self.generate()
        sums = (self.out / "SHA256SUMS").read_text()
        self.assertEqual(len(sums.splitlines()), 12)
        for run in (self.rf, self.cap):
            row = rows[run.name]
            self.assertEqual(row["model_verification"], "pending_audit")
            self.assertEqual((row["model_sha256"], row["dit_params"]), ("", ""))
            self.assertNotIn(run.name, sums)

    def test_count_excludes_six_starts_and_output_is_exclusive(self):
        with self.assertRaisesRegex(ValueError, "expected 8"):
            self.generate(8)
        self.assertFalse(self.out.exists())
        self.generate(2)
        with self.assertRaises(FileExistsError):
            self.generate()

    def test_final_cli_with_62_synthetic_runs(self):
        for seed in range(700, 760):
            self.add_training(f"vel_s{seed}_800", inventory.STUDENT, seed, 800)
        self.save_audit()
        argv = ["stage7_inventory.py", "--out", str(self.out), "--require-count", "62"]
        with patch.object(inventory, "ROOT", self.root), patch("sys.argv", argv), patch("sys.stdout", io.StringIO()):
            inventory.main()
        with (self.out / "checkpoints.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 68)
        self.assertEqual(sum(r["model_verification"] == "audit_hash.json" for r in rows), 62)
        self.assertEqual(len((self.out / "SHA256SUMS").read_text().splitlines()), 136)

    def test_audit_must_match_receipt_and_config(self):
        record = self.audit[self.rf.name]
        for key, wrong in (("sha256", "a" * 64), ("max_step", 801), ("seed", 682)):
            with self.subTest(key=key):
                self.audit[self.rf.name] = dict(record, **{key: wrong})
                self.save_audit()
                with self.assertRaisesRegex(ValueError, "audit_hash.json"):
                    self.generate()
                self.assertFalse(self.out.exists())

    def test_changed_model_or_structure(self):
        model = self.rf / "final" / inventory.MODEL
        later = self.audit_path.stat().st_mtime_ns + 10**9
        os.utime(model, ns=(later, later))
        with self.assertRaisesRegex(ValueError, "changed after"):
            self.generate()
        write_json(model.parent / inventory.SPEC, {"base_config": {"width": 7}})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            self.generate()
        self.assertFalse(self.out.exists())

    def test_history_and_pruning_provenance(self):
        for path in (self.models[0], self.models[1].parent / inventory.SPEC):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "MODEL_SHA256SUMS"):
                self.generate()
            path.write_bytes(original)
        write_json(self.cap / "protocol.json", {"source_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "protocol.json"):
            self.generate()
        self.assertFalse(self.out.exists())
