# 蒸馏损失诊断与同预算消融

默认损失计算与二元返回API保持兼容；另有显式随机计划、初始化广播、截止安全收尾及诊断入口，均为opt-in。
2026-12-05已完成真实诊断、14次800步双训练种子短筛、72条训练后诊断及12次独立确认评价。校准三级联合仍低于vel-only，未过投入门槛，未启动4000/20000步训练。不是证明所有辅助损失无效；数据和评分资源已恢复，早期缺资源阻断不再适用。

## 入口

- `ecflux/distill/diagnostics.py`：同一参数集合的逐项raw/weighted梯度范数、原始方向余弦、加权总梯度余弦；有效/padding注意力质量与误差分解；token位置核验。
- `scripts/diagnose_distill.py`：独立只读CLI，不优化、不保存模型。输出文件必须不存在且父目录已存在。
- `scripts/prepare_distill_ablation.py`：资源预检与五目标×至少两训练seed清单，不启动训练，科研门控始终待验证。
- `DistillLoss.forward`和`Distiller.compute`：默认仍为`(loss, logs)`，仅`return_terms=True`返回第三个raw loss tensor字典并严格检查缺失监督。
- `scripts/task1_posttrain_diagnostic.py`：恢复真实模型/投影器，按optimizer199/799冻结权重，V零辅助项也记录raw图；严格核验teacher和prepared身份，不优化。
- `scripts/task1_composition.py`：默认legacy兼容；显式target_only_v2只计目标类别，不能验证“无其他物体”，不是官方GenEval。
- `scripts/task1_rescore.py`：保存检测统一重评、旧值复现、模型/图像/固定HPS选集/规则核验，拒覆盖原输出。

## 运行

任务训练环境为本worktree `.venv-task1/bin/python`；组合评价用隔离`.venv-task1-eval/bin/python`。仓库旧`.venv`不能直接import torch。实际环境不同于历史锁定版本，不能声称完全复现旧训练。

在本worktree执行小模型结构诊断：

```bash
OMP_NUM_THREADS=2 /opt/avatarforever-venv/bin/python scripts/diagnose_distill.py \
  --tiny --gradient-checkpointing --seed 42 --out /absolute/existing-parent/new-report.json
```

核验真实tokenizer但不加载模型：

```bash
/opt/avatarforever-venv/bin/python scripts/diagnose_distill.py --tokens-only \
  --student-pipeline /absolute/FLUX.2-klein-base-4B \
  --teacher-pipeline /absolute/FLUX.2-klein-base-9B \
  --prompt "three blue cubes and two yellow spheres" \
  --out /absolute/existing-parent/new-tokens.json
```

真实模型诊断使用`--student`与`--teacher-pipeline`，可提供`--batch-file`：

- 输入为单样本或batched `latents`、`prompt_embeds`、`teacher_prompt_embeds`。
- 只有同时提供`txt_mask`、`teacher_txt_mask`才统计padding；不伪造真实mask。
- 未提供batch时使用合成latent/嵌入，仅验证通路；报告明确标记。
- 默认元素预算只适合tiny；真实异构模型至少需一个完整学生weight和一个完整隐藏投影器。按具名张量采样并报告覆盖率，不能解释为全模型范数。
- 非tiny模式冻结未选参数降低图与显存开销；不会优化任何参数。
- 若学生checkpoint含`projectors.pt`则严格恢复；无此文件时显式报告fresh初始化目标。
- 本地加载使用FP32，需运行前检查空闲显存；不可照搬历史BF16训练的显存数字。

## 科研验收与当前结果

实际4B/9B词表和chat模板一致，多个中英文、计数、位置及长文本探针ID/mask一致；没有tokenizer错位证据。该结果不证明师生层表示语义等价。

真实2.89B学生与9B教师已在受控显存内跑通三项非零梯度；输入为合成数据、采样集合仅部分Double权重，不能据此选λ或证明训练收益。

已使用固定Pexels149k训练/1k校准和独立组合提示做同预算筛选；确认集没有调权重。确认均值V HPS/C=0.251904/0.375000，Legacy=0.225053/0.150391，F=0.247606/0.326172，F两训练seed均退化。生成seed不能替代训练seed，C是detector/VQA代理；未跑GT-RF、三新seed4000步矩阵、最终官方GenEval/FID或4090部署。

预检会验证图片、safetensors头/索引、tokenizer和已知held-out元数据。元数据按basename保守排除，可能误拒同名图片；它不是完整内容级去重证明。未验证的格式或划分不得当作资源/科研验收通过。

终版科学报告：外层`.planning/2026-12-03-distill-loss-calibration/FINAL_REPORT.md`；历史执行证据见`RESULTS.md`。本地恢复收据在`ecflux_repo/outputs/task1_20261204/recovery/`，本地包不等于环境外备份。
