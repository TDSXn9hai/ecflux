"""CPU-only tests of the offline VLM proxy. No checkpoint or GPU required."""

from contextlib import redirect_stderr, redirect_stdout
import fcntl
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import stage7_judge as proxy  # noqa: E402


SCORES = dict(structure=2, region="车身左下方的前轮", reason="轮辐在轮轴前断开，留有空隙。",
              clarity=3, adherence=1)
RAW = "\n```json\n" + json.dumps(SCORES, ensure_ascii=False) + "\n```\n"


class ResamplerTest(unittest.TestCase):
    def test_hf_initializer_is_bound_only_to_the_new_instance(self):
        class Resampler:
            def __init__(self):
                self._init_weights = Mock()

        class Model:
            def init_resampler(self, factory):
                return factory()

            def _initialize_weights(self, module):
                if not module._is_hf_initialized:
                    self._init_weights(module)
                    module._is_hf_initialized = True

        model = proxy.compatible_model(Model)()
        resampler = model.init_resampler(Resampler)
        self.assertFalse(hasattr(Resampler, "_initialize_weights"))
        self.assertIs(resampler._initialize_weights.__self__, resampler)
        loaded = Mock(_is_hf_initialized=True)
        fresh = Mock(_is_hf_initialized=False)
        for module in (loaded, fresh, fresh):
            resampler._initialize_weights(module)
        resampler._init_weights.assert_called_once_with(fresh)

        class Native(Resampler):
            def _initialize_weights(self, module):
                pass

        native = model.init_resampler(Native)
        self.assertIs(native._initialize_weights.__func__, Native._initialize_weights)


class ReplyTest(unittest.TestCase):
    def test_scale_and_abstention(self):
        self.assertEqual(proxy.parse_reply(RAW), SCORES)
        for score in [0, 1, 2, 3, "NA", "无法判断"]:
            with self.subTest(score=score):
                result = proxy.parse_reply(json.dumps(dict(SCORES, structure=score)))
                self.assertEqual(result["structure"], "NA" if score == "无法判断" else score)
                self.assertEqual((result["clarity"], result["adherence"]), (3, 1))

    def test_invalid_is_never_abstention(self):
        bad = ["", "没有结论", "null", "[]", "{}", RAW + RAW, '{"structure":0,"structure":1}']
        for key, value in [("structure", -1), ("structure", 4), ("structure", False), ("structure", "2"),
                           ("adherence", "NA"), ("clarity", 2.0), ("clarity", True), ("reason", " "),
                           ("reason", "明显畸变。"), ("reason", SCORES["region"]),
                           ("region", None), ("reviewer", "extra")]:
            bad.append(json.dumps({**SCORES, key: value}))
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                proxy.parse_reply(raw)


class Stage7JudgeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "images.jsonl"
        self.out = self.root / "proxy"
        self.rows = []
        for i in range(7):
            path = self.root / f"private-source-{i}.png"
            meta = PngImagePlugin.PngInfo()
            meta.add_text("source", "private-source")
            image = Image.new("RGBA", (4, 3), (4, 7, i, 255))
            image.putpixel((0, 0), (0, 0, 0, 0))
            image.save(path, pnginfo=meta)
            self.rows.append(dict(
                prompt_id=f"secret-id-{i}", category="secret-category", difficulty="secret-level",
                focus=["轮辐", "轮轴"], prompt="A bicycle <image>./</image>.", seed=837465,
                model=f"private-source-{i}", image_path=str(path),
                image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), order_hint=f"order-{i}",
            ))
        self.write_rows(self.rows)
        self.model = Mock()
        self.model.chat.return_value = RAW
        loader = patch.object(proxy, "load_model", return_value=self.model)
        self.load = loader.start()
        self.addCleanup(loader.stop)

    def write_rows(self, rows):
        self.manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def cli(self, *args):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return proxy.main(["--manifest", str(self.manifest), *args])

    def evaluate(self, *args):
        return self.cli("--device", "cuda:0", "--out", str(self.out), *args)

    def records(self, directory=None):
        return [json.loads(line) for path in sorted((directory or self.out).glob("*.jsonl"))
                for line in path.read_text(encoding="utf-8").splitlines()]

    def test_check_only_and_explicit_device(self):
        self.assertEqual(self.cli("--check-only"), 0)
        self.assertFalse(self.out.exists())
        for args in [(), ("--device", "cuda:0"), ("--check-only", "--device", "cuda:0"),
                     ("--check-only", "--shard", "2", "--shards", "2"), ("--check-only", "--limit", "0")]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.cli(*args)
        self.load.assert_not_called()

    def test_blind_pixels_and_message(self):
        self.write_rows(self.rows[:1])
        row = self.rows[0]

        def inspect(**kwargs):
            msgs = kwargs.pop("msgs")
            self.assertEqual(len(msgs), 1)
            self.assertEqual(msgs[0]["role"], "user")
            image, question = msgs[0]["content"]
            self.assertEqual((image.mode, image.info, getattr(image, "filename", "")), ("RGB", {}, ""))
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(image.getpixel((1, 0)), (4, 7, 0))
            self.assertNotIn("<image>", question)
            self.assertEqual(json.loads(question.removeprefix(proxy.RUBRIC)),
                             {"prompt": row["prompt"], "focus": row["focus"]})
            for key in row.keys() - {"prompt", "focus"}:
                self.assertNotIn(str(row[key]), question)
            self.assertEqual(kwargs, proxy.CHAT_OPTIONS)
            self.assertFalse(kwargs["do_sample"])
            self.assertFalse(kwargs["use_image_id"])
            return RAW

        self.model.chat.side_effect = inspect
        self.assertEqual(self.evaluate(), 0)
        self.model.reset_session.assert_called_once_with()
        record, = self.records()
        self.assertEqual(record["schema"], "stage7-vlm-proxy-v1")
        self.assertIs(record["is_human"], False)
        self.assertEqual(record["judge_type"], "vlm_proxy")
        self.assertFalse({"reviewer", "ratings", "order_hint"} & record.keys())
        self.assertEqual(record["raw_reply"], RAW)
        self.assertEqual(record["model"], row["model"])
        self.assertEqual({k: record[k] for k in SCORES}, SCORES)

    def test_manifest_validation(self):
        row = self.rows[0]
        missing = row.copy()
        del missing["prompt"]
        for rows in [[], [missing], [row, row], [row, dict(row, seed=1, prompt="different")],
                     [dict(row, seed=True)], [dict(row, focus=[])], [dict(row, image_sha256="invalid")],
                     [dict(row, image_path="https://invalid.invalid/image.jpg")]]:
            self.write_rows(rows)
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.cli("--check-only")
        self.write_rows([dict(row, prompt_id=1, focus="轮辐", image_sha256=row["image_sha256"].upper())])
        self.assertEqual(self.cli("--check-only"), 0)
        self.load.assert_not_called()

    def test_multi_frame_and_digest_failure(self):
        path = self.root / "multi.gif"
        Image.new("RGB", (4, 4), "red").save(path, save_all=True,
                                             append_images=[Image.new("RGB", (4, 4), "blue")])
        self.write_rows([dict(self.rows[0], image_path=str(path))])
        with self.assertRaisesRegex(ValueError, "image_sha256"):
            self.evaluate()
        self.write_rows([dict(self.rows[0], image_path=str(path),
                              image_sha256=hashlib.sha256(path.read_bytes()).hexdigest())])
        with self.assertRaisesRegex(ValueError, "单帧"):
            self.cli("--check-only")
        self.load.assert_not_called()

    def test_disjoint_shards_and_pilot_resume(self):
        for shard in range(3):
            args = ("--shards", "3", "--shard", str(shard))
            self.assertEqual(self.evaluate(*args, "--limit", "1"), 0)
            self.assertEqual(self.evaluate(*args), 0)
        hashes = sorted(r["image_sha256"] for r in self.rows)
        records = self.records()
        for shard in range(3):
            self.assertEqual([r["image_sha256"] for r in records if r["shard"] == shard], hashes[shard::3])
        self.assertEqual(self.model.chat.call_count, len(self.rows))
        self.assertEqual(self.model.reset_session.call_count, len(self.rows))
        self.load.reset_mock()
        self.assertEqual(self.evaluate("--shards", "3", "--shard", "1"), 0)
        self.load.assert_not_called()

    def test_run_config_applies_across_workers(self):
        self.assertEqual(self.evaluate("--shards", "2", "--shard", "0", "--limit", "1"), 0)
        with self.assertRaisesRegex(ValueError, "不匹配"):
            self.evaluate("--shards", "3", "--shard", "1")
        self.write_rows(self.rows[:-1])
        with self.assertRaisesRegex(ValueError, "不匹配"):
            self.evaluate("--shards", "2", "--shard", "1")
        self.model.chat.assert_called_once()

    def test_exclusive_worker_and_foreign_file(self):
        self.assertEqual(self.evaluate("--limit", "1"), 0)
        path, = self.out.glob("*.jsonl")
        with path.open("ab") as active:
            fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):
                self.evaluate()
        foreign = b'{"schema":"structure-human-v1"}\n'
        path.write_bytes(foreign)
        with self.assertRaisesRegex(ValueError, "不是本工具"):
            self.evaluate()
        self.assertEqual(path.read_bytes(), foreign)
        self.model.chat.assert_called_once()

    def test_parse_errors_are_saved_and_retried(self):
        self.write_rows(self.rows[:2])
        self.model.chat.side_effect = ["bad response\n", RAW, json.dumps(dict(SCORES, structure="NA"))]
        self.assertEqual(self.evaluate(), 1)
        self.assertEqual(len(self.records()), 1)
        error, = self.records(self.out / "errors")
        self.assertEqual(error["raw_reply"], "bad response\n")
        self.assertIn("parse_error", error)
        self.assertNotIn("structure", error)
        self.assertEqual(self.evaluate(), 0)
        self.assertEqual(self.evaluate(), 0)
        self.assertEqual(self.model.chat.call_count, 3)
        self.assertEqual([r["structure"] for r in self.records()], [2, "NA"])

    def test_interruption_and_torn_tail(self):
        self.write_rows(self.rows[:2])
        self.model.chat.side_effect = [RAW, KeyboardInterrupt(), RAW]
        with self.assertRaises(KeyboardInterrupt):
            self.evaluate()
        path, = self.out.glob("*.jsonl")
        self.assertEqual(len(self.records()), 1)
        with path.open("ab") as file:
            file.write(path.read_bytes()[:64])
        self.assertEqual(self.evaluate(), 0)
        self.assertEqual(len({r["model"] for r in self.records()}), 2)
        self.assertEqual(self.model.chat.call_count, 3)

    def test_resume_refuses_changed_inputs_and_scores(self):
        row = self.rows[0]
        self.write_rows([row])
        self.assertEqual(self.evaluate(), 0)
        self.write_rows([dict(row, prompt="Changed")])
        with self.assertRaisesRegex(ValueError, "不匹配"):
            self.evaluate()
        self.write_rows([row])
        path, = self.out.glob("*.jsonl")
        original = path.read_bytes()
        path.write_text(json.dumps(dict(self.records()[0], structure=0)) + "\n")
        with self.assertRaisesRegex(ValueError, "不匹配"):
            self.evaluate()
        path.write_bytes(original)
        Path(row["image_path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "image_sha256"):
            self.evaluate()
        self.model.chat.assert_called_once()


if __name__ == "__main__":
    unittest.main()
