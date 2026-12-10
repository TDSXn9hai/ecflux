"""显式随机计划（StochasticPlan）的失败先行测试：接口约定，实现前应全部 FAIL。

背景：原 save_resume 只存 opt/sched/step，未存 RNG / loader 位置，不能称严格断点复现
（见 .planning/2026-12-03-distill-loss-calibration/findings.md）。本模块把「某 step 某 rank
用哪些样本、用哪些随机数」变成可从 (seed, step) 纯函数重建的计划，使续训和跨 world size
复现无需先消耗历史随机状态。

待实现对象（签名以此为准）::

    ecflux.distill.stochastic.StochasticPlan(seed, length, global_batch, micro_batch, world_size)

契约（测试据此断言，不依赖尚未实现的具体 JSON 键名）：
- 合法性：global_batch > 0；global_batch % micro_batch == 0；micro_batch > 0；
  全局 micro 数 global_batch // micro_batch >= world_size；否则构造时抛 ValueError。
- micro_count == global_batch // micro_batch == 每 step 全局 micro-batch 数。
- sample_indices(step, rank) -> list[int]，长度 == 该 rank 本 step 的 micro 数
  （micro_count // world，前 micro_count % world 个 rank 各 +1）。同一 global step 内，
  跨所有 rank 拼接的样本索引恰好等于该 step 的全局样本集合，一一覆盖、无重复、无遗漏。
  seed 约定：sample_seed = seed + step*1_000_003 + micro_index；每个全局 micro index
  用该 seed 独立随机抽一个 [0, length) 的样本（不共享全局 torch RNG）。
- generators(step, global_micro_index) -> (rf_gen, robust_gen)，两个相互独立的 torch CPU
  Generator（device_type == "cpu"）：rf_gen 生成 noise 与 t（保证与样本 + step + micro 绑定），
  robust_gen 生成 robust 扰动。抽取大量 robust_gen 不改变 rf_gen 输出的 noise / t。
- 可从任意 step 直接重建：不依赖此前 step 的随机状态，plan_at_step_k 与「从头逐步走到 k」
  得到的 generators 输出一致。
- state_dict() 可 json.dumps；config_fingerprint() 返回可 JSON 序列化值（str 或可序列化 dict）。
  accepts_state(other) 用于 resume 校验：当 config fingerprint 不一致时拒绝（返回 False 或抛
  ValueError），一致时返回 True。同 global step 同 sample 的 generators 跨 (plan, rank) 一致，
  不依赖进程全局 RNG。

六个测试方法依次覆盖：合法性 / 跨 rank 覆盖 / world size 无关 / generators 语义 /
任意 step 重建 / 状态与指纹 resume 校验（含全局 RNG 隔离）。
"""

import json
import os
import sys
import unittest
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402


def plan_module():
    from ecflux.distill import stochastic

    return stochastic


def make_plan(**over):
    mod = plan_module()
    kw = {"seed": 0, "length": 1000, "global_batch": 8, "micro_batch": 2, "world_size": 2}
    kw.update(over)
    return mod.StochasticPlan(**kw)


def micro_count_for_rank(micro_count, world, rank):
    return micro_count // world + (1 if rank < micro_count % world else 0)


class TestStochasticPlan(unittest.TestCase):
    # 1) 合法性 + micro_count 定义
    def test_validity(self):
        cases = [
            {"global_batch": 0},                       # 非正
            {"global_batch": 6, "micro_batch": 4},     # 不能整除
            {"micro_batch": 0},                        # 非正 micro
            {"micro_batch": 4, "world_size": 3},       # micro_count < world
        ]
        # 不用 subTest：pytest 下 subTest 失败仍把父用例计为 passed，掩盖真实信号
        for over in cases:
            with self.assertRaises(ValueError, msg=f"should reject {over}"):
                make_plan(**over)
        self.assertEqual(make_plan(global_batch=8, micro_batch=2).micro_count, 4)

    # 2) 每个 step 跨所有 rank 一一覆盖全局 micro
    def test_coverage_each_step_across_ranks(self):
        p = make_plan(seed=7, length=1000, global_batch=12, micro_batch=4, world_size=3)
        micro_count, world = 3, 3
        for step in range(3):
            seen = []
            for rank in range(world):
                idx = p.sample_indices(step, rank)
                self.assertIsInstance(idx, list)
                self.assertEqual(len(idx), micro_count_for_rank(micro_count, world, rank))
                seen.extend(idx)
            self.assertEqual(len(seen), micro_count)          # 无遗漏
            self.assertEqual(len(set(seen)), micro_count)     # 无重复
            self.assertTrue(all(0 <= i < 1000 for i in seen))
        # 不同 step 抽样通常不同（并非恒定 step 0 的切片）
        self.assertNotEqual(p.sample_indices(0, 0), p.sample_indices(1, 0))

    # 3) 不同 world size 保持相同全局计划
    def test_world_size_invariance(self):
        base = dict(seed=11, length=1000, global_batch=8, micro_batch=2)
        p1, p2, p4 = (make_plan(world_size=w, **base) for w in (1, 2, 4))

        def draw(plan, step, g):
            rf, _ = plan.generators(step, g)
            return torch.randn(4, generator=rf), torch.rand(1, generator=rf)

        for step in range(3):
            ref = p1.sample_indices(step, 0)                  # world=1 只有 1 个 rank
            self.assertEqual(len(ref), 4)
            for p, w in ((p2, 2), (p4, 4)):
                merged = []
                for rank in range(w):
                    merged.extend(p.sample_indices(step, rank))
                self.assertEqual(sorted(merged), sorted(ref), f"world={w} step={step}")
        # 同一全局 micro 的 generators 输出不随 world size 改变
        for step in range(2):
            for g in range(4):
                n1, t1 = draw(p1, step, g)
                n2, t2 = draw(p4, step, g)
                self.assertTrue(torch.equal(n1, n2) and torch.equal(t1, t2),
                                f"generators(step={step}, g={g}) must be world-size invariant")

    # 4) generators：独立 CPU、robust 不扰动 rf、不同 micro/step 不同流
    def test_generators_semantics(self):
        p = make_plan()
        rf, robust = p.generators(step=0, global_micro_index=0)
        self.assertIsInstance(rf, torch.Generator)
        self.assertIsInstance(robust, torch.Generator)
        self.assertEqual(rf.device, torch.device("cpu"))
        self.assertEqual(robust.device, torch.device("cpu"))
        self.assertIsNot(rf, robust)
        # 先抽大量 robust 再抽 rf，与参考 rf 输出一致
        rf_a, _ = make_plan().generators(step=5, global_micro_index=2)
        noise_a, t_a = torch.randn(8, generator=rf_a), torch.rand(1, generator=rf_a)
        rf_b, robust_b = make_plan().generators(step=5, global_micro_index=2)
        for _ in range(1000):
            torch.randn(64, generator=robust_b)
        noise_b, t_b = torch.randn(8, generator=rf_b), torch.rand(1, generator=rf_b)
        self.assertTrue(torch.equal(noise_a, noise_b), "robust draws must not shift RF noise")
        self.assertTrue(torch.equal(t_a, t_b), "robust draws must not shift RF t")

        def draw(step, g):
            g_rf, _ = p.generators(step, g)
            return torch.randn(4, generator=g_rf)
        self.assertFalse(torch.equal(draw(0, 0), draw(0, 1)), "different micro -> different noise")
        self.assertFalse(torch.equal(draw(0, 0), draw(1, 0)), "different step -> different noise")

    # 5) 任意 step 直接重建，无需先消耗历史随机状态
    def test_direct_reconstruction_from_arbitrary_step(self):
        walked = make_plan(seed=3)                    # 从 step 0 逐步消费到目标 step
        target_step, target_g = 4, 1
        for s in range(target_step):
            for g in range(walked.micro_count):
                rf, robust = walked.generators(s, g)
                torch.randn(16, generator=rf)
                torch.randn(16, generator=robust)
        rf_w, robust_w = walked.generators(target_step, target_g)
        ref = (torch.randn(8, generator=rf_w), torch.rand(1, generator=rf_w),
               torch.randn(8, generator=robust_w))
        rebuilt = make_plan(seed=3)                   # 全新计划，未消耗任何历史
        rf_r, robust_r = rebuilt.generators(target_step, target_g)
        got = (torch.randn(8, generator=rf_r), torch.rand(1, generator=rf_r),
               torch.randn(8, generator=robust_r))
        for a, b in zip(ref, got):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(walked.sample_indices(target_step, 1), rebuilt.sample_indices(target_step, 1))

    # 6) state/fingerprint 可 JSON 序列化 + resume 拒绝不一致 + 不依赖全局 RNG
    def test_state_fingerprint_resume_and_global_rng_isolation(self):
        p = make_plan(seed=5)
        json.dumps(p.state_dict())                    # 不抛即通过
        fp = p.config_fingerprint()
        json.dumps(fp)
        self.assertEqual(fp, make_plan(seed=5).config_fingerprint())
        self.assertNotEqual(fp, make_plan(seed=99).config_fingerprint())
        self.assertNotEqual(fp, make_plan(global_batch=16).config_fingerprint())
        # 一致 -> 接受；不一致 -> 拒绝（False 或 ValueError）
        try:
            self.assertTrue(p.accepts_state(make_plan(seed=5).state_dict()))
        except ValueError as exc:
            self.fail(f"accepts_state must accept matching config, raised {exc!r}")
        with self.assertRaises(ValueError):
            p.accepts_state(make_plan(seed=5, length=777).state_dict())
        # generators 不受进程全局 torch RNG 影响
        torch.manual_seed(1234)
        rf1, _ = p.generators(step=2, global_micro_index=1)
        n1 = torch.randn(8, generator=rf1)
        torch.manual_seed(9999)
        torch.randn(1024)
        rf2, _ = p.generators(step=2, global_micro_index=1)
        self.assertTrue(torch.equal(n1, torch.randn(8, generator=rf2)),
                        "generators must be independent of global torch RNG")


class TestDeterministicTrainConstraints(unittest.TestCase):
    def test_fp16_and_multi_root_cache_rejected(self):
        from ecflux.data import CachedLatentDataset, SyntheticCachedDataset
        from ecflux.distill.trainer import train
        from ecflux.flux_utils import tiny_transformer
        multi = CachedLatentDataset.__new__(CachedLatentDataset)
        multi.files, multi.length = [["a"], ["b"]], 2
        for dataset, precision in ((multi, "no"), (SyntheticCachedDataset(n=2), "fp16")):
            cfg = {"seed": 42, "train": {"deterministic_plan": True, "global_batch_size": 2,
                   "micro_batch_size": 1, "mixed_precision": precision}, "distill": {}}
            with tempfile.TemporaryDirectory() as out, self.assertRaises(ValueError):
                train(tiny_transformer(), None, dataset, cfg, torch.device("cpu"), out)

if __name__ == "__main__":
    unittest.main()
