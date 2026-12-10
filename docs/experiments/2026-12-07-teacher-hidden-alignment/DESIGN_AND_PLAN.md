# 4B/9B教师与隐藏层对齐实验 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans. 2026-12-07用户认可设计并授权直接启动；主代理拥有实现与价值/期限门控权。不得另行重复请求启动批准。

**Goal:** 区分教师管线效果、异构投影启动、层映射和投影器共同漂移，验证隐藏监督能否增加生成质量。

**Architecture:** 复用已验收的PruneOnly、显式随机训练计划、HPS和target_only_v2评价。第一阶段4组双训练seed，从同一初始学生训练；后续固定9B速度教师，逐项替换投影/映射/冻结策略，最后有价值才做新种子确认。旧实验和旧归档保持不变，新增独立输出。

**Tech Stack:** PyTorch2.8/BF16、diffusers0.37、AdamW8bit、双卡torchrun、既有隔离detector/VQA环境。

**Spec:** 本文设计部分，来自用户认可的上一条完整方案；实施细节为主代理裁定，不冒称用户逐项指定。

## Global Constraints

- GPU仅1、3、4、5；seed173用1/3，seed174用4/5。不得终止其他卡进程。
- 环境截止2026-12-14T07:15:34Z，训练最迟2026-12-12T19:15:34Z；预留36h评价/整理/恢复。训练软停止提前600秒。
- 第一阶段800步/global64/micro1，seed173/174；BF16、AdamW8bit、lr1e-5、warmup100、ramp100→500、robust原设置，attention关闭。除实验变量外相同。
- 原main用户data/val_*及artifacts不动；在已有task/distill-loss-calibration worktree新增独立入口，默认核心行为不改；不commit/merge/push/外部发布。
- 任何校准只用训练来源特征数据及开发集；旧600确认已经看过，不能冒称本轮独立确认。
- 长训练20000步不授权；第三阶段最多2000步且需质量/期限门控。未过门保留负结果，不连续调参求正。

## Design: 三个问题分开

学生剪自4B，hidden3072，原depth5double/20single。4B教师hidden3072、文本嵌入7680；9B hidden4096、嵌入12288，depth8/24。学生监督层d3/d4/s11均原编号；4B映射同编号，9B旧相对深度映射d5/d7/s13。block_map负责原始层号→当前位置，没有已证实的索引bug。

### 阶段1：教师与隐藏监督四组

| 组 | 速度教师 | 隐藏教师 | 映射/投影 |
|---|---|---|---|
| V4 | 4B | 无 | 无隐藏监督 |
| V4H4 | 4B | 4B | 原层同编号、3072单位初始化联合训练 |
| V9 | 9B | 无 | 无隐藏监督 |
| V9H9 | 9B | 9B | 旧相对深度、3072→4096随机初始化联合训练 |

主比较：V9−V4；(V4H4−V4)与(V9H9−V9)。不能把同源继承/identity对random优势当纯规模效应。4B复用学生文本嵌入，9B独立teacher_prompt_embeds且缺键报错（入口/批次核验，无静默fallback证据）。

λ_hid按每教师相同6真实代表t=.5/noise0/robustoff的完整学生raw vel/hid梯度比中位×0.1设定，λ固定后训练；不是按loss标量。两种初始化种子均测， pooled12样本同规则；4B隐藏梯度近零或不能定义比值则不盲目放大，记录并先核查。梯度强度协议一致不等于λ值相同。

### 阶段2：固定V9速度教师拆分隐藏机制

依赖阶段1结果与期限，不先跑复杂全矩阵：

- H9原基线：旧map、随机初始化联合训练。
- P：旧map、岭回归/短程预拟合初始化、联合训练；与基线比较投影启动。
- M：CKA候选筛选＋特征验证误差＋单调同类型映射，同样预拟合及联合训练；与P比较层映射。
- F：与M同map/预拟合初始化，投影器冻结；与M比较共同漂移。

每项两seed800步；复用阶段1同seedV9/H9基线，不重复训练。保持三层、token平均、原余弦损失、梯度校准规则、ramp、学生lr相同；每项投影后仍用原cosine，不同时改归一化/attention/robust。

预拟合冻结师生，只在512fit图上拟合每层W，128feature-val选择正则；按图分割，不能把同图token随机拆fit/val。拟合成本单列。CKA是表示结构相似度，不证明通道语义；Double→Double、Single→Single、保持单调顺序。映射训练前锁定，不看生成确认结果反复换层。

若H4有益、H9有害，且显存/时间允许，条件性补V9+H4桥接：9B速度、4B隐藏。需要两个教师，先probe，不强占其他GPU。

### 阶段3：条件性新种子确认

有候选双seed过门后比较无隐藏基线与赢家，三全新训练seed273/274/275、同2000步/global64；若主张映射改进有效，还需P对照。正式seed从PruneOnly重始，不续800。预算不足削减整个比较或停止，不少训某组冒同预算。

门槛：每seed C增量≥0、HPS差≥-0.003、平均C增量≥0.01；不宣称统计显著。生成seed2001用于开发；确认2001/2002不增加训练seed数量。确认集在配方锁定后才评价，不调权重。

## Data and output裁定

输出：`ecflux_repo/outputs/teacher_align_20261207`；旧`task1_20261204`只读。

源为已验收Pexels149k训练列表。用旧StochasticPlan(seed42/43,800×64)重建旧训练实际已见索引并集，从未被旧训练采样的图像按image SHA稳定排序，取512fit+128featureval+600新confirm。所有新训练组排除这1240图及其重复caption；数量按实际排除记录，不假装仍149k。

旧Pexels400开发/旧组合128选择可继续作为开发集，明确已用来选过参数。新的600confirm不是旧校准600，及新组合128提示在运行前冻结；新提示与旧256及训练caption规范化排重，仍四类各32。所有模型用相同划分，哈希/交集/真实图像身份与缺失检查后启动。

## Review Focus

1. 4B/9B实际宽度及映射必须从config/真实hook断言，不能采信代理误读。
2. 9B teacher embedding缺失不得回退学生7680；4B用prompt_embeds不能重复使用9B embedding。
3. source拆分、旧样本已见判定、所有新组排除fit/val/confirm、规范化caption交集和新确认独立性。
4. λ校准为完整学生梯度，投影器梯度另记；近零/非finite比率拒绝；不同teacher/sharedRF可重现。
5. 输出归属/源码/模型/配置指纹、单实例锁、训练deadline与子进程组回收，变更不得混接已有结果。

## Implementation tasks

### Task 1: 数据与批准设计留档

**Files:** 本文；`scripts/prepare_teacher_alignment.py`；`tests/test_teacher_alignment.py`。
**Interfaces:** `partition_records(rows, seen, fit_count, val_count, confirm_count)`→train/fit/val/confirm；`build_configs(root, weights)`→4组×2seed配置。

- [ ] 写失败测试：小样本seen不能进heldout，fit/val/confirm/train图像和caption互斥，同输入确定性，不足候选报错。
- [ ] RED→实现→GREEN；实际重建旧两个随机计划，保留索引/源码SHA及split来源。
- [ ] 准备全八组配置，明确textkey和teacher层列表；模型本地存在/配置维度核验。

### Task 2: 两教师完整梯度校准

**Files:** `scripts/calibrate_teacher_alignment.py`；`tests/test_teacher_calibration.py`。
**Interfaces:** 复用SnapshotDistiller/full_gradient_norm，读取原prepared_verified六样本；4B teacher嵌入=prompt_embeds、9B=teacher_prompt_embeds；`choose_hidden_weight(records, target=.1)`→权重和校准来源。

- [ ] 测试sharednoise/真实维度、完整而非subset比值、两个初始化种子pooledmedian、zero/非finite拒绝。
- [ ] 两教师均按真实模型运行，freshprojector seed173/174，student从相同PruneOnly；不optimizer更新。
- [ ] 保存12记录/teacher及weights JSON/model/PT/脚本SHA，校准前4B λ不得沿用9B。

### Task 3: 第一阶段双lane训练与开发评价

**Files:** `scripts/teacher_alignment_driver.py`；`tests/test_teacher_driver.py`。
**Interfaces:** 复用task1_driver.run_command、task1_quality.py及train deterministic_plan。

- [ ] 测试4组8run矩阵、同budget/sharedseed、两textkey、明确teacherlayers、deadline reserve和模型来源。
- [ ] 新目录single flock，构造八组immutable config/protocol及输入/源码身份。
- [ ] 先实际加载并跑20步资源probe；800run前实时显存门控；probe只资源不质量。
- [ ] 队列seed173 GPU1/3、seed174 GPU4/5，顺序V4→V4H4→V9→V9H9；每组800训练+固定开发评价，实际loss/总梯度/optimizer/耗时日志。
- [ ] 保存stage1_summary，主代理验收后决定阶段2；驱动不擅自跑未经校准阶段2。

### Task 4: P/M/F机制实现与单变量验收

**Files:** 后续`ecflux/distill/alignment.py`、`scripts/fit_hidden_alignment.py`及对应tests；精确API在阶段1验收后补本计划。
- [ ] freeze师生预拟合、heldout正则选择、CKA单调匹配；只改变指定机制。
- [ ] 每种预拟合与映射模型/特征/seed/源码哈希绑定；梯度校准/初始化/冻结分别测试。
- [ ] 单变量双seed短筛、阶段2开发比较、必要才双教师桥接。

### Task 5: 确认、期限门控与交付

- [ ] 双seed过门且全部比较可在deadline结束才新三seed2000；无收益保留负结果。
- [ ] 配方锁定后新confirm评价，HPS及C子项/逐图配对、不用bootstrap冒训练重复。
- [ ] 0/200/800及必要2000完整norm诊断、投影器变化，raw/weighted/ramp拆分。
- [ ] 75旧tests回归+新tests、独立评审、报告/源hash/模型本地恢复，不外部上传；不自动merge。

## 时间预算（估计，不保证）

第一阶段训练约15h，第二阶段约11h，最小三seed2000确认训练约28h；外加实现、校准/拟合、评价、故障和恢复。4B及桥接吞吐需实测。2026-12-07T02:13:49Z核验四目标GPU完全空闲。每阶段后重新估剩余，不能挤占36h最终预留。

## 授权与当前状态

2026-12-07用户认可设计、要求MD留档并启动GPU1/3/4/5实验。此文先于训练落盘；阶段1待实际校准后启动，不用已运行旧模型冒新实验。
