# EC-FLUX 归档与续接报告 · 2026-12-10

环境截止 **2026-12-14 07:15:34 UTC**（北京时间 15:15:34）。本文以保留历史正式模型、能恢复新速度场基线、能重跑并审计新实验为归档目标。当前只完成盘点和文档，远端尚未写入。

## 1. 归档清单

### GitHub · TDSXn9hai/ecflux

通过 `git ls-remote --heads` 核实远端仅有 `main`，提交 `07dea4264b660b5f841b94aad162fc9ef27e64b2`。本地 `ecflux_repo` 的 `main` 与它同提交。`ecflux_distill_worktree` 的 `task/distill-loss-calibration` 也从该提交起步，新实现仍为未提交改动。建议先完整提交实验分支并保留基线提交，再评审合并。

| 优先级 | 来源（相对旧工作区根） | 归档内容 |
|---|---|---|
| 必须 | `ecflux_distill_worktree/` | `ecflux/distill/` 的 losses、trainer、梯度诊断、随机计划、对齐拟合与选层；本工作树新增的 `scripts/*.py`、`tests/test_*.py` 和 `docs/*.md`。以 `git status --short --untracked-files=all` 审核逐文件清单 |
| 必须 | `.planning/2026-12-03-distill-loss-calibration/` | `FINAL_REPORT.md`、实验与重评协议、`ablation_manifest_verified.json`，以及安装评价资产、结果核验与恢复相关的脚本 |
| 必须 | `.planning/2026-12-07-teacher-hidden-alignment/` | `FINAL_REPORT.md`、`DESIGN_AND_PLAN.md`、`RUN.md`、`verify_*.py`、`package_teacher_align.py` |
| 必须 | `.planning/2026-12-03-pexels-training-data/` | `RESULTS.md`、`RUN.md`、`selection_protocol.md`、`implementation_plan.md`、`dataset_manifest.json`、`verify_export.py` |
| 必须 | `ecflux_repo/outputs/task1_20261204/` 与 `ecflux_repo/outputs/teacher_align_20261207/` | 下节列出的结果、协议清单和审计摘要，连同训练 YAML、恢复包 `RECOVERY.md` 和模型收据，放入 `docs/` 下按实验分目录，避开默认忽略 `outputs/` 的规则。原始清单如含绝对路径，保留原版与哈希，并用单独的路径映射供新环境使用 |
| 补齐历史证据 | `ecflux_repo/outputs/stage*/RESULTS.md` | 用 `git ls-files` 比对，补收远端缺失的阶段报告，优先 stage0、stage2_v2、stage3_blockrec、stage4_merge、stage5_apra、stage6_distill_abl；`PROGRESS.md` 和 `outputs/bench/` 基准摘要已在 main |
| 单独保存 | `ecflux_repo/data/val_meta.jsonl`、`data/val_prompts.txt` | 两个本地文件各改了 1000 条，内容由 Git 的 Pexels 版变为 COCO 版。归档到具名 COCO 验证集路径并核对对应参考图；默认入口继续使用现有版本，避免历史数值口径漂移 |

`.task1-eval-hf/`、虚拟环境、缓存、私有压缩包、模型权重及整棵 `data/`、`outputs/` 都在 GitHub 上传范围之外。提交前逐项检查配置和日志中的机器路径、内部地址与凭据。报告提及的两轮归档脚本还依赖旧工作区目录结构，迁移后照相对路径还原，或显式调整路径与重新记录生成物哈希。

### Hugging Face · TDSXn9hai/ecflux

通过 Hub API 核实公开仓库 revision `f3ad597c57d82c63a6191eb90f728692d96961f1` 已有 `stage5_main_long`（历史 Ours-Full，20000 步）和 `stage5_main_pruned`（历史 PruneOnly）。两者均含 `prune_spec.json` 和权重分片清单，前者还含投影器分片。可用仓库 `tools/hf_shards/` 或 Hub `_shards/` 下载合并，并校验 manifest 的 `source_sha256`。历史模型无需重传。本次查询核查了远端文件清单，未逐分片重下载。

各组按两个生成种子平均后的组合代理 C 排序，HPS 用于同分决胜。两组 HPS 最高均为 seed 273，此次以组合能力为选择目标。V4H4 额外保存训练过的投影器。模型依赖 4B 骨架、文本编码器和 VAE。精确续训另需目标 run 的 `training/resume/`。

- **V4 seed 274**，HPS 0.259169、C 0.546875，Hub 目录 `teacher_align_v4_step2000_seed274/`。
  - `model.safetensors` · 5782715512 字节 · SHA256 `ab57fe31e19a16f4ad7058da8351ed5ab8e98d3e1bd496ce69ee2c94239c3cbe`
  - `prune_spec.json` · 3194081 字节 · SHA256 `a7bff24dc446667ef51ab0d9db6b2a67948421a0c86b35f66b94963a395a996a`

- **V4H4 seed 275**，HPS 0.259242、C 0.554688，Hub 目录 `teacher_align_v4h4_step2000_seed275/`。
  - `model.safetensors` · 5782715512 字节 · SHA256 `40019b3fba3ccdc0f9be6f6c1fa991edc99c8253d086b4f9e9711c54071fe616`
  - `projectors.pt` · 113248572 字节 · SHA256 `5b576768a6ad9d21151f0ab9e435f84cf2ea60bae9a7954cfa1715b82cca19b8`
  - `prune_spec.json` · 3194097 字节 · SHA256 `53c9875640dda692bc0b5e201f9912ca29330ce0804d2907b4be95a8ef4fe1d1`

基础 4B/9B、编码器、VAE、评价权重从上游按版本恢复。上传前核对新增衍生权重与基础模型许可，现有 Hub 模型卡标记为 `flux-non-commercial-license`。所有步点、其余实验种子、负结果组、模型 tar、别的 HF 仓库已有的模型均可省去。若后续只用历史 Ours-Full 做路由和部署，Hub 新增权重可为零。

### 独立证据与数据备份

本地 tar 仍在临时盘。两轮 `outputs/<experiment>/recovery/` 内的证据包合计 **31.68 GB**，包含代码快照、配置、评价图、日志与样本索引。GitHub 最低限度保留报告、配置、结果 JSON 与收据；如需逐图审计，将 `task1_evidence.tar`（8.92 GB）、`teacher_align_evidence.tar`（22.76 GB）及其 `*_evidence_receipt.json` 转存到持久对象存储。全量模型包共 **266.78 GB**，仅在确需全部检查点评价时另转。两种包均缺优化器续训状态；基础权重及 Pexels 大宗输入另恢复。按 `RECOVERY.md` 校验全包和逐成员 SHA，解到新空目录。若外部存储容量允许，优先保留最终约 47 GiB 的 `data/pexels_aes/` 导出，能跳过 128 分片下载、百万图评分及导出；容量有限时保留数据 manifest、数据选集索引和重建脚本。

## 2. 研究进度与结果

### 历史压缩、长蒸馏与正式基准

4B Base 3.88B 参数，先删除 Single 6/8/10/13，再做五轮动态 APRA，学生 2.891B（约 74.6%）。块剪枝是主要质量代价来源；同参数量先删块再细剪比反顺序高约 0.010 HPS。历史 16 组消融和最终路线使用不同 D_val；最终动态 APRA 与一次性固定率差异尚未分辨。9B 教师的历史长蒸馏为 20000 步 × batch 64，D_val 200 的 HPS 下降从 0.0421 缩至 0.0240，约 12000 步后趋于饱和。历史 4000 步消融提示速度场作用最大，旧隐藏项权重过强，旧注意力项随弱权重几乎无有效贡献。

| 模型 | GenEval 512 ↑ | COCO-10k FID ↓ | CLIP ↑ | HPSv2 ↑ | HPSv3 ↑ | A800 延迟 / 峰值显存 |
|---|---:|---:|---:|---:|---:|---|
| 9B 教师 | 0.800 | 17.81 | 27.19 | 0.2864 | 9.99 | 2.54s / 17.2GB |
| 4B Base | 0.774 | 23.42 | 26.94 | 0.2846 | 9.87 | 1.25s / 7.4GB |
| PruneOnly | 0.607 | 30.90 | 25.86 | 0.2260 | 4.70 | 0.96s / 5.6GB |
| Ours-Full | 0.620 | 22.07 | 26.76 | 0.2419 | 7.59 | 0.95s / 5.6GB |

512px、20 步、CFG 4、seed 42。Ours-Full 相比 PruneOnly 恢复 FID 和偏好指标，GenEval 只提高 0.013，组合能力仍是主要缺口。A800 效率相对 4B 约节省 24% 延迟和显存。

### Pexels 重建与任务 1

`i1-datasets/i1-pexels-512-resolution-1m-tfrecord` 固定 revision `6e85331f2120898b6c0a37ba0b7745855622a3f6`，128 分片、100 万候选，CLIP ViT-L/14 与 LAION 美学 MLP 排名取 15 万、最短 caption，导出 149000 训练、1000 校准。分数范围 5.5987–7.0220，排除重复 146、heldout 344、invalid 0。15 万图 512 RGB、像素 SHA、唯一性和划分并集独立验收通过。旧完整名单缺失，重建数据为新版本。校准集分 400 开发与 600 确认。

损失实验完成 576 条初始诊断、6 代表全学生梯度、7 配方 × 训练种子 42/43 × 800 步（global batch 64）、72 条训练后诊断、12 次确认评价（V/Legacy/F × 两训练种子 × 两生成种子）。候选量级用完整梯度比设定，λ_hid 为 0.05147/0.10295，λ_attn 为 2.24892/4.49785。校正计数代理将父类别重复检测改为 `target_only_v2`，统一重评 14 组，保留旧数据。

| 独立确认 | HPS ↑ | 组合代理 C ↑ |
|---|---:|---:|
| V 速度场单项 | 0.251904 | 0.375000 |
| Legacy 旧三级配方 | 0.225053 | 0.150391 |
| F 校准三级联合 | 0.247606 | 0.326172 |

F 相比 V 的平均差为 HPS −0.004298、C −0.048828，两个训练种子均退化。初始梯度比随训练与 ramp 改变，padding 探针未支持把 padding 视为误差主因。校准联合优于 Legacy，但未过门控，未启动该任务的 4000 步正式矩阵、GT-RF 基线或 20000 步长训。

### 4B / 9B 教师与隐藏对齐

从旧训练实际未采样数据冻结 512 拟合、128 特征验证、600 确认、单独 128 组合确认，剩余 147760 训练。开发阶段 7 组 × 两训练种子 173/174 × 800 步。下表括号为 HPS / C。

| 开发对照 | HPS / C |
|---|---|
| V4、V4H4 | 0.256989 / 0.421875、0.256898 / 0.433594 |
| V9、V9H9 | 0.254358 / 0.449219、0.245841 / 0.382813 |
| P 旧层映射 + 岭回归预拟合 | 0.254984 / 0.414063 |
| M CKA 选层 + 预拟合 | 0.255047 / 0.394531 |
| F 冻结 M 的投影器 | 0.254884 / 0.375000 |

CKA 在 fit-only 上把 9B 层位从 `double:5/double:7/single:13` 改为 `double:4/double:5/single:12`，第二 Double 层相似度 0.813→0.931，未带来质量改善；P/M 同时重校准了 λ，差异无法单归因于初始化。进入确认的 V4、V4H4、V9 各用 273/274/275 三个训练种子跑 2000 步、global batch 64，生成种子 2001/2002。

| 独立确认 | HPS ↑ | C ↑ | 相对 V4 的 ΔHPS / ΔC |
|---|---:|---:|---|
| V4 | 0.259137 | 0.529948 | — |
| V4H4 | 0.259734 | 0.529948 | +0.000597 / 0.000000 |
| V9 | 0.255998 | 0.519531 | −0.003138 / −0.010417 |

V9 的逐种子 HPS 差约 −0.00355、−0.00327、−0.00260，三次均降低，其中两次低于 −0.003 非劣线；两个候选都未过预注册门控。当前学生下 4B 教师适合作为速度场训练基线，同源隐藏监督只观察到小幅 HPS 点估计增益，异构隐藏干预未救回组合代理。两轮 C 都是 detector/VQA 操作性代理，`target_only_v2` 不验证其他物体是否存在；新结果未做官方 GenEval/FID、人工组合标注或正式显著性检验。历史基准与新确认的样本、预算和指标不同，不能据此用 V4 替换历史 Ours-Full。

## 3. 验证与续接

- 历史记录包括 Pexels 重建回归 9 项与 15 万图验收，任务 1 收尾 75 项单测，以及教师对齐 137 项单测、独立冻结划分审计、stage1 和确认 9 run 的文件、哈希、步数与聚合核验。本次使用 `.venv-task1/bin/python -m pytest -q` 复测通过 143 项与 4 个 subtests，两个工作树的 `git diff --check` 通过。已知旧 `smoke_scripts.py` 的 tiny 管线缺 tokenizer；当前盘点未重新生成图像或训练。
- 任务 1 证据入口（`ecflux_repo/outputs/task1_20261204/`）为 `reassessment_v2_verified/summary.json`、`posttrain_summary_v2.json`、`confirmation_summary_v2.json`。教师对齐入口（`ecflux_repo/outputs/teacher_align_20261207/`）为 `data_manifest.json`、`stage1_audit.json`、`development_summary.json`、`confirmation/manifest.json`、`confirmation/results.json`、`layer_selection_M_v2/summary.json`，另保留 `calibration_*/`、`prefit_*/` 的摘要/manifest、各 run 配置和冻结 `data/` 下的索引。教师确认每个生成种子有 728 个评分输入。核验脚本的末尾提示误写为 400 条，实际断言与聚合代码使用全部 600 条 Pexels 计算 H，C 用 128 条组合样本。
- 新环境先 checkout 归档分支。按 `install.sh`、依赖锁定文件、两轮 `RUN.md`/协议搭建主环境与 detector/VQA 评价环境；固定 4B/9B、HPSv2.1、检测器、颜色 VQA 及 CLIP 来源，再按清单恢复模型和数据。使用 `verify_export.py` 检查数据，使用 `verify_stage1.py`、`verify_confirmation.py` 对已归档运行做只读核验。迁移驱动前检查脚本中旧 UTC 截止值、GPU 编号、绝对路径以及输出目录拒绝覆盖的约束，显式设置新环境参数。首次恢复可先用固定 512px、20 步、CFG 4 对历史模型与 V4 各作一次生成冒烟。
- 后续科研优先完成路由与端云协同。`ecflux/router/`、`scripts/train_router.py`、`scripts/collab_infer.py` 已有，现阶段仅完成 CPU 小随机模型冒烟。由 T2I-CompBench train prompts 用 Ours-Full 和 9B 生成路由标签，val 只用于评估全端、全云、随机、路由、路由+级联。组合能力方向可单独测试组合式训练数据并用新独立样本与官方 GenEval 复评。APRA 公平比较、约 2.5B 目标、RTX 4090 延迟/显存仍待验证；避免再次用已消费的确认集做配方选择。
- 离场前以环境外校验为准。确认 GitHub 分支可从新 clone 获取，Hub 新模型能下载且 SHA 匹配，持久存储能读出证据包与收据。

## 来源入口

- [GitHub](https://github.com/TDSXn9hai/ecflux) · [Hugging Face](https://huggingface.co/TDSXn9hai/ecflux) · [早期剪枝模型](https://huggingface.co/TDSXn9hai/exflux)
- 本地原始报告为 `ecflux_repo/PROGRESS.md`、`ecflux_repo/outputs/bench/RESULTS.md`、`.planning/2026-12-03-pexels-training-data/RESULTS.md` 和两轮实验目录的 `FINAL_REPORT.md`、`progress.md`。
