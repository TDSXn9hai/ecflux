"""蒸馏诊断接口的失败先行测试（接口约定，实现前应全部 FAIL）。

JSON schema 约定（实现须匹配；消费方据此读取）::

  DistillLoss.forward / Distiller.compute(..., return_terms=False):
      False -> (loss, logs)                                  # 与旧版逐位一致
      True  -> (loss, logs, terms)                           # terms[name]=该项 raw 标量，保留原计算图
      terms 仅含本次激活项（键 ∈ {vel,hid,attn,gt}），权重×terms 之和 == loss。

  gradient_report(terms, named_parameters, weights=None) -> JSON 可序列化 dict::
      {"items": {name: {"weight", "raw_norm", "weighted_norm"=|w|·raw_norm, "finite",
                        "zero_gradient", "direction": {"cos_vel","cos_hid","cos_attn","cos_gt"}}},
       "pairwise_cosine": {"vel_hid","vel_attn","vel_gt","hid_attn","hid_gt","attn_gt"},  # 任一方 null 则 null
       "unused": [name...], "constant": [name...], "finite": bool,
       "n_params_used": int, "n_params_unused": int}
      方向 = 各参数梯度展平拼接并归一化；零梯度项 direction 全 null、列入 constant；unused 为无梯度参数。
      诊断后必须恢复每个参数原有 .grad（含 None），不得残留。

  token_alignment_report(student_tokenizer, teacher_tokenizer, prompts, max_length) -> dict::
      {"n_prompts","max_length","per_prompt":[{"index","prompt","student_ids","teacher_ids",
        "student_mask","teacher_mask","student_truncated","teacher_truncated","matched",
        "student_len","teacher_len","student_hash","teacher_hash"}],
       "summary": {"identical_prompts","truncated_prompts","mean_matched_rate"}, "note"}
      tokenizer 契约 = 生产 TextEncoder.attention_mask 同一路径：
        apply_chat_template([{"role":"user","content":p}], tokenize=False,
                            add_generation_prompt=True, enable_thinking=False)
        -> tokenizer(text, return_tensors="pt", padding="max_length", truncation=True, max_length=...)
      不得要求 tokenize=True 的假协议。

  scripts/diagnose_distill.py --tokens-only --student-pipeline D --teacher-pipeline D --out J：
      不加载模型，输出 {"token_alignment": {...}}；--tiny --out J：输出 {"gradient": {"items": {...,"vel"}}}。
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

DEV = torch.device("cpu")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TERMS = ("vel", "hid", "attn")


def diag():
    from ecflux.distill import diagnostics

    return diagnostics


def make_tok(d):
    """确定性真实 tokenzier：WordLevel + chat_template，保存到目录 d（离线）。"""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers.trainers import WordLevelTrainer
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tk = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tk.pre_tokenizer, tk.decoder = pre_tokenizers.Whitespace(), decoders.WordPiece()
    tk.train_from_iterator(["a red cube", "two cats", "[UNK] USER ASSISTANT hello world"],
                           WordLevelTrainer(special_tokens=["[UNK]", "[PAD]"]))
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]")
    fast.chat_template = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }} {% endfor %}"
    fast.save_pretrained(d)
    return AutoTokenizer.from_pretrained(d)


def rec(hidden, attn):
    class Rec:
        pass

    r = Rec()
    r.hidden, r.attn = hidden, attn
    return r


def cfg(**over):
    d = {"lambda_vel": 1.0, "lambda_hid": 0.5, "lambda_attn": 0.1, "lambda_gt": 0.0, "use_vel": True,
         "use_hid": True, "use_attn": True, "progressive": False, "hidden_kind": "cos",
         "attn_head_mode": "mean", "attn_kind": "fro", "attn_reduction": "mean"}
    d.update(over)
    return d


class TestReturnTerms(unittest.TestCase):
    def setUp(self):
        from ecflux.distill.losses import DistillLoss, HiddenProjectors

        self.proj = HiddenProjectors(["double:0"], 8, 8)
        self.loss = DistillLoss(cfg(), self.proj, ["double:0"], ["double:0"], [0])
        torch.manual_seed(0)
        self.v_s = torch.randn(2, 4, 8, requires_grad=True)
        self.th = {"double:0": torch.randn(2, 4, 8)}
        self.ta = {0: torch.randn(2, 2, 4, 3)}

    def _call(self, **kw):
        # 学生侧 hidden/attn 来自真实前向，须带计算图，故 requires_grad
        r = rec({"double:0": torch.randn(2, 4, 8, requires_grad=True)},
                {0: torch.randn(2, 2, 4, 3, requires_grad=True)})
        return self.loss(0, self.v_s, torch.randn(2, 4, 8), r, self.th, self.ta, **kw)

    def test_default_two_tuple(self):
        self.assertEqual(len(self._call()), 2)

    def test_terms_preserve_graph_and_sum(self):
        loss, _, terms = self._call(return_terms=True)
        self.assertEqual(set(terms), set(TERMS))
        for t in terms.values():
            self.assertTrue(t.requires_grad and t.dim() == 0)
        w = self.loss.weights(0)
        self.assertTrue(torch.allclose(loss.detach(), sum(w[k] * terms[k] for k in TERMS).detach(), atol=1e-5))


class TestDefaultSum(unittest.TestCase):
    def test_progressive_step0_aux_inactive(self):
        from ecflux.distill.losses import DistillLoss, HiddenProjectors

        proj = HiddenProjectors(["double:0"], 8, 8)
        loss = DistillLoss(cfg(progressive=True, ramp_start=1000, ramp_end=5000), proj,
                           ["double:0"], ["double:0"], [0])
        v_s = torch.randn(2, 4, 8, requires_grad=True)
        r = rec({"double:0": torch.randn(2, 4, 8, requires_grad=True)},
                {0: torch.randn(2, 2, 4, 3, requires_grad=True)})
        _, _, terms = loss(0, v_s, torch.randn(2, 4, 8), r, {"double:0": torch.randn(2, 4, 8)},
                           {0: torch.randn(2, 2, 4, 3)}, return_terms=True)
        self.assertEqual(set(terms), {"vel"}, "progressive 第0步 hid/attn 未激活")


class TestReject(unittest.TestCase):
    def _mod(self):
        from ecflux.distill.losses import DistillLoss, HiddenProjectors

        return DistillLoss(cfg(), HiddenProjectors(["double:0", "double:1"], 8, 8),
                           ["double:0", "double:1"], ["double:0", "double:1"], [0, 1])

    def _in(self):
        hs = {"double:0": torch.randn(2, 4, 8), "double:1": torch.randn(2, 4, 8)}
        at = {0: torch.randn(2, 2, 4, 3), 1: torch.randn(2, 2, 4, 3)}
        return (torch.randn(2, 4, 8, requires_grad=True), torch.randn(2, 4, 8),
                rec(dict(hs), dict(at)), dict(hs), dict(at))

    def test_missing_hidden(self):
        m = self._mod(); v_s, v_t, r, th, ta = self._in(); del th["double:1"]
        with self.assertRaises((KeyError, ValueError)):
            m(0, v_s, v_t, r, th, ta, return_terms=True)

    def test_missing_attn(self):
        m = self._mod(); v_s, v_t, r, th, ta = self._in(); del r.attn[1]
        with self.assertRaises((KeyError, ValueError)):
            m(0, v_s, v_t, r, th, ta, return_terms=True)

    def test_hidden_pair_length_mismatch(self):
        m = self._mod()
        m.t_hidden = ["double:0"]
        v_s, v_t, r, th, ta = self._in()
        with self.assertRaises(ValueError):
            m(0, v_s, v_t, r, th, ta, return_terms=True)


class TestGradientReport(unittest.TestCase):
    def test_same_direction_exact(self):
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        report = diag().gradient_report({"vel": p.sum(), "hid": 2 * p.sum()}, [("p", p)])
        self.assertAlmostEqual(report["pairwise_cosine"]["vel_hid"], 1.0, places=6)

    def test_canonical_pairwise_keys_for_gt_first(self):
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        report = diag().gradient_report({"gt": p.sum(), "attn": 2 * p.sum(),
                                        "hid": 3 * p.sum(), "vel": 4 * p.sum()}, [("p", p)])
        for key in ("vel_hid", "vel_attn", "vel_gt", "hid_attn", "hid_gt", "attn_gt"):
            self.assertAlmostEqual(report["pairwise_cosine"][key], 1.0, places=6)

    def test_opposite_and_orthogonal_exact(self):
        p0 = torch.nn.Parameter(torch.randn(4)); p1 = torch.nn.Parameter(torch.randn(4))
        t_vel, t_hid, t_attn = (p0 * 2).sum(), (-p0 * 2).sum(), (p1 * 3).sum()
        params = [("p0", p0), ("p1", p1)]
        rep = diag().gradient_report({"vel": t_vel, "hid": t_hid, "attn": t_attn}, params,
                                     {"vel": 1.0, "hid": 1.0, "attn": 1.0})
        it = rep["items"]
        self.assertAlmostEqual(it["vel"]["direction"]["cos_hid"], -1.0, places=5)
        self.assertAlmostEqual(it["vel"]["raw_norm"], it["hid"]["raw_norm"], places=5)  # 2·||p0||
        self.assertAlmostEqual(it["vel"]["direction"]["cos_attn"], 0.0, places=5)       # 正交
        self.assertAlmostEqual(rep["pairwise_cosine"]["vel_hid"], -1.0, places=5)

    def test_weighted_ratio(self):
        p0 = torch.nn.Parameter(torch.randn(4))
        t = (p0 * 2).sum()
        rep = diag().gradient_report({"vel": t}, [("p0", p0)], {"vel": 3.0})
        it = rep["items"]["vel"]
        self.assertAlmostEqual(it["weight"], 3.0)
        self.assertAlmostEqual(it["weighted_norm"], 3.0 * it["raw_norm"], places=5)

    def test_raw_direction_independent_of_weight(self):
        p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        report = diag().gradient_report({"vel": p.sum(), "hid": 2 * p.sum()},
                                       [("p", p)], {"vel": 1.0, "hid": 0.0})
        self.assertAlmostEqual(report["pairwise_cosine"]["vel_hid"], 1.0, places=6)
        self.assertEqual(report["items"]["hid"]["weighted_norm"], 0.0)
        self.assertIsNone(report["items"]["hid"]["direction"]["cos_total"])

    def test_no_dependence_null_and_constant(self):
        p = torch.nn.Parameter(torch.randn(4))
        rep = diag().gradient_report({"gt": torch.tensor(1.0, requires_grad=True)}, [("p", p)])
        it = rep["items"]["gt"]
        self.assertTrue(it["zero_gradient"])
        self.assertEqual(it["raw_norm"], 0.0)
        self.assertTrue(all(v is None for v in it["direction"].values()))
        self.assertIn("gt", rep["constant"])
        self.assertIn("p", rep["unused"])

    def test_grad_restored(self):
        p0 = torch.nn.Parameter(torch.randn(4)); p1 = torch.nn.Parameter(torch.randn(4))
        prior = torch.full((4,), 0.5)
        p0.grad = prior.clone()
        diag().gradient_report({"vel": (p0 * 2).sum()}, [("p0", p0), ("p1", p1)])
        self.assertTrue(torch.allclose(p0.grad, prior))
        self.assertIsNone(p1.grad)
        json.dumps(diag().gradient_report({"vel": (p0 * 2).sum()}, [("p0", p0)]))


class TestTinyCompute(unittest.TestCase):
    def _setup(self):
        from ecflux.data import SyntheticCachedDataset, collate_cached
        from ecflux.distill.trainer import Distiller
        from ecflux.flux_utils import tiny_transformer

        student = tiny_transformer(seed=0)
        teacher = tiny_transformer(num_layers=6, num_single_layers=24, heads=6, head_dim=16, joint_dim=48,
                                   seed=1).eval().requires_grad_(False)
        c = {"distill": cfg(progressive=True, ramp_start=0, ramp_end=2, robust=False, attn_k=2,
                            attn_query_stride=2, teacher_hidden_layers="auto"),
             "teacher": {"embeds_key": "teacher_prompt_embeds"},
             "train": {"micro_batch_size": 2, "gradient_checkpointing": True}, "seed": 0}
        ds = SyntheticCachedDataset(n=2, embed_dim=32, teacher_embed_dim=48)
        return Distiller(student, teacher, c, DEV), collate_cached([ds[0], ds[1]]), student

    def test_compute_terms_and_ramped_gradients(self):
        dist, batch, student = self._setup()
        try:
            student.train().requires_grad_(True).enable_gradient_checkpointing()
            out = dist.compute(batch, 2, return_terms=True)  # step=2 -> ramp=1，三项激活
            self.assertEqual(len(out), 3)
            _, _, terms = out
            self.assertEqual(set(terms), set(TERMS))
            params = list(student.named_parameters()) + [("proj." + n, p) for n, p in dist.projectors.named_parameters()]
            w = dist.loss.weights(2)
            rep = diag().gradient_report(terms, params, {k: w[k] for k in TERMS})
            for k in TERMS:
                self.assertTrue(rep["items"][k]["finite"] and rep["items"][k]["raw_norm"] > 0)
            self.assertTrue(all(p.grad is None for _, p in params))
        finally:
            dist.close()


class TestTokenAlignment(unittest.TestCase):
    def test_identical_and_truncation(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            s, t = make_tok(a), make_tok(b)
        prompts = ["a red cube", "two cats and a red cube and more words to force truncation here"]
        fid = diag().token_alignment_report(s, s, prompts, max_length=64)
        self.assertEqual(fid["summary"]["identical_prompts"], len(prompts))
        self.assertEqual(fid["summary"]["truncated_prompts"], 0)
        tr = diag().token_alignment_report(s, t, [prompts[1]], max_length=6)
        self.assertTrue(tr["per_prompt"][0]["student_truncated"])
        self.assertEqual(tr["summary"]["truncated_prompts"], 1)
        json.dumps(fid)
        self.assertTrue({"per_prompt", "summary", "note"} <= set(fid))


class TestCLI(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "diagnose_distill.py"), *args],
                              cwd=ROOT, capture_output=True, text=True, timeout=300,
                              env={**os.environ, "OMP_NUM_THREADS": "2"})

    def test_tokens_only(self):
        with tempfile.TemporaryDirectory() as d:
            for sub in ("s", "t"):
                os.makedirs(os.path.join(d, sub))
                make_tok(os.path.join(d, sub))
            out = os.path.join(d, "tok.json")
            r = self._run("--tokens-only", "--student-pipeline", os.path.join(d, "s"),
                          "--teacher-pipeline", os.path.join(d, "t"), "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(out) as f:
                self.assertIn("per_prompt", json.load(f)["token_alignment"])

    def test_tiny_gradient(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "g.json")
            r = self._run("--tiny", "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(out) as f:
                self.assertIn("vel", json.load(f)["gradient"]["items"])

    def test_tiny_feasible_budget_reserves_projector(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "budget.json")
            r = self._run("--tiny", "--max-parameters", "12000", "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            with open(out) as stream:
                report = json.load(stream)
            self.assertLessEqual(report["metadata"]["total_sampled_numel"], 12000)


class TestProjectorRestore(unittest.TestCase):
    def test_checkpoint_projector_weights_restored(self):
        import importlib.util
        from ecflux.distill.losses import HiddenProjectors

        spec = importlib.util.spec_from_file_location("diagnose_cli", os.path.join(ROOT, "scripts", "diagnose_distill.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        projectors = HiddenProjectors(["double:0"], 8, 12)
        state = {key: torch.full_like(value, 0.123) for key, value in projectors.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            torch.save(state, os.path.join(directory, "projectors.pt"))
            source = module.restore_projectors(projectors, directory)
        self.assertEqual(source["mode"], "checkpoint")
        for value in projectors.state_dict().values():
            self.assertTrue(torch.equal(value, torch.full_like(value, 0.123)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
