"""CPU-only regression tests for paired holdout alignment."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ecflux.distill.relations import hidden_relation_loss, spatial_attention_loss
from ecflux.flux_utils import add_noise, fm_forward, pack_latents, tiny_transformer
from ecflux.hooks import FeatureRecorder
from ecflux.pruning.prune_ops import remove_single_blocks, save_pruned_transformer
from scripts import stage7_alignment as a


def setUpModule():
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


def sample(i):
    gen = torch.Generator(device="cpu").manual_seed(123 + i)
    return dict(sample_index=i, caption=f"sample {i}", latents=torch.randn(16, 5, 5, generator=gen),
                prompt_embeds=torch.randn(18, 32, generator=gen, dtype=torch.bfloat16),
                teacher_prompt_embeds=torch.randn(18, 48, generator=gen, dtype=torch.bfloat16),
                txt_mask=(torch.arange(18) < 13 + i % 6).long())


def tiny(seed=0, large=False):
    return tiny_transformer(num_layers=8 if large else 5, num_single_layers=24 if large else 20,
                            heads=3 if large else 2, joint_dim=48 if large else 32, seed=seed).to(a.DTYPE).eval()


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        clock = patch.object(a, "STOP", float("inf"))
        clock.start()
        self.addCleanup(clock.stop)

    def test_independent_noise_and_paired_inputs(self):
        batch = [sample(i) for i in (1, 3, 2, 0)]
        solo = list(a.inputs([batch[1]], 4, "cpu"))
        for (t, fb, kwargs), (single_t, one, same) in zip(a.inputs(batch, 9, "cpu"), solo, strict=True):
            self.assertEqual(t, single_t)
            self.assertEqual(same, {})
            self.assertEqual(fb["x_t"].dtype, torch.bfloat16)
            self.assertEqual(fb["t"].dtype, torch.bfloat16)
            self.assertEqual(fb["target"].dtype, torch.float32)
            torch.testing.assert_close(kwargs["prompt_embeds"][1], batch[1]["teacher_prompt_embeds"])
            torch.testing.assert_close(fb["prompt_embeds"][1], batch[1]["prompt_embeds"])
            for k in ("x_t", "noise", "t", "target", "txt_mask"):
                torch.testing.assert_close(fb[k][1], one[k][0], rtol=0, atol=0)
            for j, row in enumerate(batch):
                x0 = pack_latents(row["latents"][None])
                gen = torch.Generator(device="cpu").manual_seed(740000 + row["sample_index"])
                noise = torch.randn(x0.shape, generator=gen)
                x_t, target = add_noise(x0, torch.tensor([t]), noise)
                torch.testing.assert_close(fb["x_t"][j], x_t[0].bfloat16(), rtol=0, atol=0)
                torch.testing.assert_close(fb["target"][j], target[0], rtol=0, atol=0)

    @torch.inference_mode()
    def test_per_image_matches_original_losses_and_shares_teacher(self):
        teacher, student = tiny(1, large=True), tiny(2)
        remove_single_blocks(student, [2, 6, 8])
        samples = [sample(i) for i in range(4)]
        mapping = {"double:3": "double:5", "double:4": "double:7", "single:11": "single:13"}
        with patch.object(teacher, "forward", wraps=teacher.forward) as spy:
            output = a.evaluate_batch(teacher, {"s": student, "copy": student}, samples, 9, "cpu", mapping)
            self.assertEqual(spy.call_count, 3)
        self.assertEqual(output["s"], output["copy"])
        self.assertEqual(len(output["s"]), 12)
        self.assertFalse(student._forward_pre_hooks)
        self.assertFalse(teacher._forward_pre_hooks)
        for k, (_, fb, kwargs) in enumerate(a.inputs(samples, 9, "cpu")):
            with FeatureRecorder(teacher, mapping.values(), [0, 1], query_stride=2) as tr:
                v_t = fm_forward(teacher, fb, **kwargs)
            with FeatureRecorder(student, mapping, [0, 1], query_stride=2) as sr:
                v_s = fm_forward(student, fb)
            for i in range(4):
                j = slice(i, i + 1)
                row = output["s"][3 * i + k]
                self.assertEqual(row["vel_mse"], (v_s[j].float() - v_t[j].float()).square().mean().item())
                self.assertEqual(row["rf_mse"], (v_s[j].float() - fb["target"][j]).square().mean().item())
                hidden = {s: hidden_relation_loss(sr.hidden[s][j], tr.hidden[t][j]).item()
                          for s, t in mapping.items()}
                attn = {f"double:{l}": spatial_attention_loss(sr.attn[l][j], tr.attn[l][j],
                                                             fb["txt_mask"][j]).item() for l in (0, 1)}
                self.assertEqual(row["hid_layers"], hidden)
                self.assertEqual(row["attn_layers"], attn)
                self.assertEqual(row["hid_sum"], sum(hidden.values()))
                self.assertEqual(row["attn_sum"], sum(attn.values()))


class AlignmentFilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        shapes = {k: tuple(v.shape) for k, v in sample(0).items() if torch.is_tensor(v)}
        constants = patch.multiple(a, ROOT=root, OUT=root / "out", CACHE=root / "cache", N=5,
                                   SOURCE=root / "hps_holdout.jsonl", SHAPES=shapes, STOP=float("inf"))
        constants.start()
        self.addCleanup(constants.stop)
        a.cache_path(0).parent.mkdir(parents=True)
        self.rows = []
        for i in range(a.N):
            s = sample(i)
            self.rows.append(dict(caption=s["caption"], image_sha256=hashlib.sha256(str(i).encode()).hexdigest()))
            torch.save(s, a.cache_path(i))
        a.SOURCE.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
        a.SOURCE.with_name("train_A.jsonl").write_text("")
        sha = a.digest(a.SOURCE)
        (a.CACHE / "source.sha256").write_text(sha)
        for i in range(2):
            (a.CACHE / f"shard-{i}-of-2.json").write_text(json.dumps(dict(source_sha256=sha, n=3 - i)))

    def checkpoints(self, teacher):
        model = tiny()
        folder = a.ROOT / f"weights/FLUX.2-klein-base-{teacher}B/transformer"
        (tiny(5, large=True) if teacher == 9 else model).save_pretrained(folder)
        save_pruned_transformer(model, a.student_path("full"))
        remove_single_blocks(model, [2, 8])
        save_pruned_transformer(model, a.student_path("pruned"))
        path = a.OUT / "train/vel_s681_800"
        save_pruned_transformer(model, path / "final")
        sha = a.digest(path / "final/model.safetensors")
        (path / "complete.json").write_text(json.dumps({"sha256": sha}))

    def test_cli_smoke_groups_and_reentry(self):
        self.checkpoints(9)
        names = ["pruned", "full", "vel_s681_800"]
        argv = ["--teacher", "9", "--models", *names, "--limit", "2", "--group-size", "2", "--batch", "1"]
        with patch.object(a, "evaluate_batch", wraps=a.evaluate_batch) as evaluate:
            a.main(argv)
            self.assertEqual(evaluate.call_count, 4)
        self.assertFalse((a.OUT / "alignment").exists())
        dest = a.OUT / "alignment_smoke/n2/t9"
        for name in names:
            path = dest / f"{name}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([(r["sample_index"], r["t"]) for r in rows],
                             [(i, t) for i in range(2) for t in (0.2, 0.5, 0.8)])
            for row in rows:
                self.assertEqual(row["model"], name)
                self.assertEqual(row["teacher"], 9)
                self.assertEqual(row["teacher_hidden"]["single:11"], "single:13")
                self.assertEqual(row["noise_seed"], 740000 + row["sample_index"])
                self.assertEqual(row["image_sha256"], self.rows[row["sample_index"]]["image_sha256"])
                self.assertGreater(row["attn_sum"], 0)
        with patch.object(a, "load_model", side_effect=AssertionError("unexpected reload")):
            a.main(argv)
            with self.assertRaisesRegex(ValueError, "misaligned"):
                a.main([*argv[:-1], "4"])
            row["vel_mse"] = float("nan")
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                a.main(argv)
            path.write_text(json.dumps(rows[0]) + "\n")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                a.main(argv)

    def test_resume_uneven_students_and_four_b_identity(self):
        self.checkpoints(4)
        argv = ["--teacher", "4", "--models", "full", "pruned"]
        dest = a.OUT / "alignment/t4"
        original = a.Result.append

        def interrupt(result, values):
            if result.meta["model"] == "pruned":
                raise TimeoutError("simulated cutoff")
            original(result, values)

        with patch.object(a.Result, "append", interrupt), self.assertRaises(TimeoutError):
            a.main(argv)
        self.assertFalse(list(dest.glob("*.jsonl")))
        prefix = (dest / "full.partial").read_text()
        self.assertEqual(len(prefix.splitlines()), 12)
        last = a.cache_path(4)
        original_cache = last.read_bytes()
        torch.save(sample(0), last)
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            a.main(argv)
        self.assertEqual((dest / "full.partial").read_text(), prefix)
        last.write_bytes(original_cache)
        active = []
        evaluate = a.evaluate_batch

        def record(teacher, students, *args):
            active.append(list(students))
            return evaluate(teacher, students, *args)

        with patch.object(a, "evaluate_batch", record):
            a.main(argv)
        self.assertEqual(active, [["pruned"], ["full", "pruned"]])
        self.assertFalse(list(dest.glob("*.partial")))
        text = (dest / "full.jsonl").read_text()
        self.assertTrue(text.startswith(prefix))
        self.assertEqual(len(text.splitlines()), 15)
        for row in map(json.loads, text.splitlines()):
            self.assertEqual(row["vel_mse"], 0)
            self.assertEqual(row["hid_sum"], 0)
            self.assertEqual(row["attn_sum"], 0)
            self.assertGreater(row["rf_mse"], 0)
        torch.save(sample(2), a.cache_path(1))
        with self.assertRaisesRegex(ValueError, "changed inputs"):
            a.main(argv)

    def test_reject_bad_cache_and_overlap(self):
        _, frozen = a.holdout(None)
        torch.save(sample(1), a.cache_path(0))
        with self.assertRaisesRegex(ValueError, "changed during evaluation"):
            a.read_sample(0, frozen[0])
        for change in (dict(sample_index=1), dict(caption="wrong"), dict(txt_mask=torch.ones(10)),
                       dict(txt_mask=torch.zeros(18)), dict(txt_mask=torch.arange(18) > 1),
                       dict(latents=torch.full((16, 5, 5), float("inf"))), dict(teacher_prompt_embeds=None)):
            torch.save(dict(sample(0), **change), a.cache_path(0))
            row = dict(self.rows[0], cache_sha256=a.digest(a.cache_path(0)))
            with self.assertRaises(ValueError):
                a.read_sample(0, row)
        a.cache_path(0).unlink()
        with self.assertRaisesRegex(ValueError, "cache index"):
            a.holdout(None)
        (a.CACHE / "shard-1-of-2.json").unlink()
        with self.assertRaisesRegex(ValueError, "shards"):
            a.holdout(None)
        (a.CACHE / "source.sha256").write_text("wrong")
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            a.holdout(None)
        a.SOURCE.with_name("train_A.jsonl").write_text(json.dumps(self.rows[0]))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            a.holdout(None)

    def test_cutoff_and_checkpoint_guards(self):
        with patch.object(a, "STOP", 0), self.assertRaises(TimeoutError):
            a.main(["--teacher", "9", "--models", "pruned"])
        self.assertFalse(a.OUT.exists())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            a.student_path("vel_s681_800")
        self.checkpoints(4)
        (a.OUT / "train/vel_s681_800/complete.json").write_text('{"sha256":"invalid"}')
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            a.main(["--teacher", "4", "--models", "vel_s681_800"])


if __name__ == "__main__":
    unittest.main()
