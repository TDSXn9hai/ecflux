from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage7_attention_queue as queue


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.folder = self.out / "replication"
        self.folder.mkdir()
        self.done = self.folder / (queue.LATE + ".done.json")
        for name, mock in [
            ("out", patch.object(queue, "OUT", self.out)),
            ("run", patch.object(queue, "run")),
            ("dispatch", patch.object(queue, "dispatch")),
            ("clock", patch.object(queue.time, "time", return_value=0)),
            ("stop", patch.object(queue, "STOP", 321*60)),
            ("space", patch.object(queue.shutil, "disk_usage", return_value=type("Disk", (), {"free": 550*2**30}))),
        ]:
            setattr(self, name, mock.start())
            self.addCleanup(mock.stop)
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def mark(self, scope, filename):
        path = self.out / scope / queue.LATE / filename
        path.parent.mkdir(parents=True)
        path.touch()

    def test_split_requires_both_evaluations(self):
        queue.late(5, "train")
        queue.late(5, "train")
        self.assertEqual(self.run.call_args_list,
                         [call("train:n4:686:800:mix"), call("geneval:n4_mix_s686_800:4")])
        self.assertFalse(self.done.exists())
        queue.late(7, "aux")
        self.assertEqual(self.run.call_count, 2)
        self.mark("train", "complete.json")
        self.mark("geneval_4", "scores.json")
        self.mark("holdout", "aux.jsonl")
        queue.late(7, "aux")
        self.run.assert_called_with("holdout:n4_mix_s686_800")
        self.assertEqual(self.dispatch.call_args_list, [call("t4:" + queue.LATE), call("images:" + queue.LATE)])
        self.assertTrue(self.done.exists())

    def test_deadline_and_disk(self):
        self.clock.return_value = 61
        queue.late(5, "train")
        self.clock.return_value = 0
        self.space.return_value = type("Disk", (), {"free": 349*2**30})
        queue.late(5, "train")
        self.run.assert_not_called()

    def test_ordinary_work_is_untouched(self):
        self.mark("train", "complete.json")
        queue.late(5, "train")
        queue.late(7, "aux")
        self.done.touch()
        queue.late(5, "train")
        self.run.assert_not_called()
        self.dispatch.assert_not_called()
