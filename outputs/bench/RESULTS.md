# 表2 / 表3 基准评测（2026-11-30）

- 模型：FLUX.2 Klein 9B Base（教师）、FLUX.2 Klein 4B Base（原始学生）、Ours-PruneOnly（`stage5_apra/main/pruned`，2.891B，未蒸馏）、Ours-Full（`stage5_apra/main_long/final`，20000 步 × 64 蒸馏）。
- 设置：512px（GenEval 另测 1024px），20 步，CFG 4.0，seed 42。GenEval 553 条 × 4 张；T2I-CompBench val 8 类 × ~300 条 × 4 张；COCO-30k 前 10k 条（FID-10k / CLIP）；HPSv2 benchmark 4 类 × 800 条；HPSv3 benchmark 12 类 × 250 条（seed 42 抽样）。命令：`bash scripts/bench_chain.sh`（`scripts/run_bench.sh` + `scripts/summarize_bench.py`）。
- 效率在 A800 上测（开题写的是 RTX 4090，本机没有），只计 DiT 20 步，bf16。
- 完整表格见 `summary.md` / `summary.json`。论文不报文本渲染准确率（官方 GenEval 没有 text 子集）。

## 1. 主表

| 模型 | 参数 | GenEval 512 | GenEval 1024 | COCO-10k FID↓ | CLIP↑ | HPSv2↑ | HPSv3↑ | T2I 空间↑ | T2I 复杂↑ | 512 延迟 s | 峰值显存 GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 9B（教师） | 9.08B | 0.800 | 0.809 | 17.81 | 27.19 | 0.2864 | 9.99 | 0.394 | 0.391 | 2.54 | 17.2 |
| 4B Base | 3.88B | 0.774 | 0.786 | 23.42 | 26.94 | 0.2846 | 9.87 | 0.366 | 0.383 | 1.25 | 7.4 |
| Ours-PruneOnly | 2.89B | 0.607 | 0.597 | 30.90 | 25.86 | 0.2260 | 4.70 | 0.267 | 0.356 | 0.96 | 5.6 |
| **Ours-Full** | 2.89B | 0.620 | 0.600 | 22.07 | 26.76 | 0.2419 | 7.59 | 0.286 | 0.366 | 0.95 | 5.6 |

## 2. 观察
1. **效率**：相对 4B，参数 −25.4%，512px 延迟 −24%（1.25 → 0.95s），1024px 延迟 −26%（3.98 → 2.94s），峰值显存 −24%（7.4 → 5.6GB）。
2. **蒸馏的作用**：PruneOnly → Full，FID 30.9 → 22.1（低于 4B 的 23.4），CLIP +0.9，HPSv2 +0.016，HPSv3 +2.9（12 类全部提升），T2I 各类小幅提升；GenEval 只 +0.013。
3. **与 4B 的差距主要在组合能力和偏好分**：GenEval 0.774 → 0.620，掉分集中在 color_attr（0.61 → 0.43）、counting（0.72 → 0.51）、position（0.50 → 0.30）、two_object（0.90 → 0.69），single_object 基本不变；这些项剪枝后掉下去，蒸馏几乎没有拉回来。HPSv2 差 0.043、HPSv3 差 2.3，比 D_val HPS200 上的差距（0.024）大得多。
4. **D_val 低估了差距**：D_val 是 pexels 风格的长描述（以风景、物体为主），而 GenEval / T2I-CompBench 是短的组合式 prompt，HPSv2/v3 benchmark 覆盖动漫、绘画、设计等风格。训练与蒸馏数据都是 pexels 照片描述，没有覆盖这些分布；开题里"混入 20% 教师合成样本"一项尚未实施，是可能的补救方向。
5. **FID 与其他指标不一致**：Full 的 FID 低于原始 4B，但其余指标都低于 4B。与 stage1_v2 的结论一致（FID 偏向某些风格），论文中 FID 只作辅助。
6. 1024px 下学生的 GenEval 与 512px 持平（0.600 vs 0.620），没有因为只在 512px 训练而明显崩坏。
