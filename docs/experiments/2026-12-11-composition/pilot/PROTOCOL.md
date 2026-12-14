# EC-FLUX 组合数据与蒸馏短筛 · 2026-12-11

用同一 2.891B PruneOnly 检查点回答三个问题：补组合图文是否改善组合能力，验真是否优于同提示词首抽图，以及纯 Pexels 下同源 4B 速度蒸馏和真值 RF 的差别。主对照为 **C−B**，次要对照为 **B−A、C−A、V−A**。实验输出在 `ecflux_repo/outputs/composition_pilot_20261211/`。

| 组 | 数据 | 训练目标 |
|---|---|---|
| A | Pexels | 真值 RF，目标 `noise - x0` |
| B | 与 A 同槽位，20% 由教师首抽图替代 | 同 A |
| C | 与 B 同提示词、同候选池和同槽位，用首张核验通过图 | 同 A |
| V | 与 A 相同 | 在线 4B 速度场单项 |

所有组各跑训练种子 451/452、800 步 × global batch 64、micro batch 4、BF16、AdamW8bit、共同训练随机坐标和学习率配置。所有组关闭额外输入扰动以隔离监督差异。保留 V 作为本次同预算的目标对照，既有 2000 步 V4 结果另作历史记录。复用 Pexels 重建图像和已有训练接口，真值 RF 组直接离线于教师权重运行。每种子消费一次 51,200 槽位排列，B/C 在其中相同的 10,240 个位置采样合成图。A/B/C/V 的非替换槽位以及 B/C 的提示词在同训练种子下相配对。候选图数量远少于合成槽位，因此同一合成图会重复出现。

## 冻结协议

- 组合提示词训练 1000 / 独立确认 256，各自四类等额。按物体组合、人数/数量、关系反转及属性互换分组切分。256 确认与已知旧实验的结构化开发/确认以及经典 GenEval 结构签名无重合。另抽 200 个 Pexels 提示词测 HPSv2.1，与本轮训练像素索引隔离。
- 复现实验使用输出目录 `prompts/` 中的冻结 JSONL 和清单指纹。生成脚本在冻结后做了措辞修订，重新执行会改写 188 条训练提示词和 70 条确认提示词的文本，场景 ID、标签和分组一致。
- 训练侧每类抽 32 条，共 128，对 4B、9B 和可用的 Imago-4B 各生成四张，分辨率 512px、20 步、CFG 4.0。四个生成种子为 61911–61914。以等类别的通过率 pass@4 选教师，再以 pass@1 决胜，仍同分则按 4B、9B、Imago-4B 的顺序。选择完成后仅用胜出教师构造 1000 提示词的完整候选池。Imago-4B 固定为 Hugging Face revision `52573421460bcf8b59f0f9ae2002ae368874ba1f` 的 Transformer，复用本地 4B 的文本编码器、VAE 与调度器。
- UniDet 框判定目标出现、计数和空间顺序，BLIP-VQA 核对颜色。保留每类至少 40 条通过的提示词，按覆盖最低类别等量抽取，B 与 C 都从这些通过覆盖条件的提示词采样。报告筛掉的提示词、首抽通过率、四张内通过率、实际发生图片替换的槽位比例。组合代理受到检测漏检、颜色 VQA 和确认使用同一自动评价器的限制，计数政策只约束目标标签。
- 每个学生用生成种子 29101/29102，各测同一批 256 组合与 200 Pexels 提示词。用成对逐提示词变化和两个训练种子方向判断；区间在每个训练种子的提示词层面计算。两训练种子的平均差作描述量。关注 C−B 是否两种子均不下降、均值至少提高 .01 且 HPSv2.1 两种子下降均在 .003 内，这三个值沿用既有短筛门控作为进一步研究信号。PruneOnly 和历史 Ours-Full 在同一评测口径下补测作参照。

## 资源与时间

- 2026-12-11 11:32 UTC 的真实 GPU3 探针启用同一 512px、batch 64、micro 4，测得 6 步每步约 16–17 秒，AdamW8bit、峰值分配显存约 26.8 GiB。既有两卡速度场 V4 日志约 12.1 秒每步，单卡计划按 22–26 秒估算。GPU3/4 两路并行，GPU1 保留。GPU4 多负责教师候选生成，GPU3 先跑独立于教师结果的对照。
- 含三候选教师试选、胜出教师 4000 图、8 次训练、16 次新模型评价与 4 次基线评价，预计约 24–30 小时墙钟。训练端截至 2026-12-13 13:00 UTC，评价端截至 2026-12-14 00:00 UTC，环境记录截止 2026-12-14 07:15:34 UTC。若 official GenEval 资产和时间充足，补充评价与本地代理分开汇报。
- 独立复核预先冻结经典 GenEval 四个主题各 16 条，共 64 条。两训练种子的 B 与 C 各对每条生成四张，使用 CPU 适配的上游 GenEval 评分器处理 1,024 张。评分器的物体检测与颜色分支已做实图冒烟。补评等待两条主实验结果和训练审计，通过后才在 GPU4 启动推理。抽样规则和原始编号见 `geneval/prompt_protocol.json`、`geneval/selected_indices.json`。

### 结果入口

`teacher_selection.json` 记录三教师训练侧评分与选择。`data/training_mix.json` 和 `data/paired_slots.jsonl` 记录实际合成槽位。`runs/<组>/seed_<种子>/` 保存配置、步点、最终模型、长日志与每张图的得分。`summary.md`、`summary.json`、`audit.json` 和中文 `RESULTS.md` 在两条主实验完成后生成。`monitor.log` 每十分钟记录状态，两个驱动的日志见 `lane_3.log` 和 `lane_4.log`。独立复核结果如完成则写入 `geneval/results.json`。

### 续接

确认目标卡上原训练进程已退出，使用 `.venv-task1/bin/python scripts/run_composition_pilot.py`，设置 `CUDA_VISIBLE_DEVICES` 与 `--lane`（3 或 4），传入 `--repo-root`、`--out`、`--train-prompts`（`prompts/train.jsonl`）与 `--holdout`（`prompts/eval_256.jsonl`）。重启时沿用已保存的训练配置与完整续训快照。迁往新环境时尽量复原目录，或在复制后显式重映射冻结索引中的绝对路径并记录新的文件哈希。每条 GPU 驱动写入 `lane_<编号>_complete.json` 后可重新运行以下 CPU 汇总步骤。

```bash
python scripts/summarize_composition_pilot.py --root "$out" --train-seeds 451 452 \
    --gen-seeds 29101 29102 --composition-prompts "$out/prompts/eval_256.jsonl" --out "$out"
python scripts/verify_composition_pilot.py --root "$out"
python scripts/report_composition_pilot.py --root "$out"
```
