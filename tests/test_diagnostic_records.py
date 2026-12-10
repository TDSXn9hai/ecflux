import importlib
from pathlib import Path
import tempfile
import unittest

class DiagnosticRecordTests(unittest.TestCase):
    def module(self):
        return importlib.import_module("ecflux.distill.diagnostic_records")

    def test_truncated_tail_can_be_recovered_but_middle_corruption_cannot(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_bytes(b'{"record_id":"ok"}\n{"record')
            rows = module.load_committed_records(path, repair_tail=True)
            self.assertEqual(rows, [{"record_id": "ok"}])
            self.assertEqual(path.read_bytes(), b'{"record_id":"ok"}\n')
            self.assertTrue(path.with_suffix(".jsonl.tail_backup").exists())
            path.write_bytes(path.read_bytes() + b'{"second')
            self.assertEqual(module.load_committed_records(path, repair_tail=True), [{"record_id": "ok"}])
            path.write_bytes(b'{"record_id":"ok"}\ninvalid\n{"record_id":"other"}\n')
            with self.assertRaises(ValueError):
                module.load_committed_records(path, repair_tail=True)

    def test_runtime_identity_changes_when_model_or_dependency_changes(self):
        module = self.module()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dependency.py"
            path.write_text("original")
            before = module.content_identity([path])
            path.write_text("changed")
            self.assertNotEqual(before, module.content_identity([path]))

if __name__ == "__main__":
    unittest.main()
