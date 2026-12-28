# EC-FLUX 路由实验复现

本轮对应 `2026-12-21-router-experiment.md` 和开题报告 V3.3 §4.4。正式输出在 `outputs/router_20261225/`。`data_v3/` 是最终清单，`data/` 和 `data_v2/` 留作审计。下方示例另用 `outputs/router_reproduction/`，从仓库根目录执行。

## 实验协议

端侧使用 `stage5_main_long` 和 4B Base 配套组件，云端使用 9B Base 全管线。两端都按单请求、同整数种子生成，分辨率 512×512，20 步，CFG 4.0，BF16，文本长度 512。生成器冻结。每条提示词的四个种子依序为 701、702、703、704。

官方八类 val 逐行保留，共 2,400 条。按清单记录的标准化和近重复规则对全部官方源分组。开发集每类 70 条，全体 392 条训练、84 条选模、84 条校准。`data_v3/isolation_audit.json` 记录替换及交换。隔离核查限于这些可复现规则。时延预抽样使用独立种子 20261225，每类 12 条，每条四个生成种子。

每图按所属类别计算 T2I-CompBench 分数。复杂类用对应官方来源的子类名单决定分项，按 `question_id` 对齐，以实际种子数代替原聚合脚本固定的每提示词 10 张。每条训练目标取四个同种子云减端分数的均值，严格大于零为正。HPSv2.1 和 CLIP ViT-L/14 单列，HPS 还用于级联门槛。历史试跑只复用与当前提示词、模型、种子和配置一致且通过 SHA-256 校验的图片，全部重新评分。

两层 MLP 分别使用 BCE 与均方误差，输入为文本嵌入加结构、纯嵌入或纯结构。训练种子 42、43、44。BCE 按 dev AUROC 选模，回归按 dev MSE。主模型预先指定为 `bce/emb+struct/seed_42`，结构规则另列。直接路由取不拆散并列分数的最大可用预算阈值。主模型级联在校准集枚举阈值、带宽和 HPS 分位点，最大化预算内的类别宏平均。级联按直接转云加端侧生成后转云计数。

主检验为名义 30% 下直接和级联各自相对相同实际云调用数 K 的随机策略，另列 10%、20%、50%。随机基线按请求无放回采样 20 次。主区间采用固定随机回放的均值为对照，以近重复组为单位按组所涉及的类别集合分层，有放回配对重采样 10,000 次，组内四种子和端云关系同时保留。每次先按类求均值，再对八类等权平均。区间为双侧百分位 95% 区间，跨零时证据不足。独立的随机期望复算用于衡量有限次随机抽样的波动。

## 环境与启动

本机使用八张 A800 80 GB，`.venv` 用于生成、训练、辅助评分和实测，`.venv-eval` 运行官方评价器与绘图。预置目录包括 `data/benchmarks/T2I-CompBench/`、`weights/`、`.wheels/` 及 `outputs/stage5_apra/main_long/final`。模型凭据在 `weights/router-models-receipt.json`，评分权重清单在 `weights/MODEL_SHA256SUMS`。本轮以本地文件离线运行。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
RUN=outputs/router_reproduction
PROMPTS="$RUN/data_v3/prompts.jsonl"
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m unittest discover -s tests -p 'test*router*.py' -q
.venv/bin/python scripts/prepare_router_data.py --out "$RUN/data_v3"
.venv/bin/python scripts/prepare_router_data.py --out "$RUN/data_v3" \
  --frozen "$RUN/data_v3/sampling_table.json" --check
.venv/bin/python scripts/run_router_experiment.py cache --out "$RUN" --gpus 7
.venv/bin/python scripts/router_generate_batch.py --out "$RUN" --prompts "$PROMPTS" \
  --split development --edge 0 1 --cloud 2 3 4 5 6
.venv/bin/python scripts/run_router_experiment.py pipeline --out "$RUN"
```

本轮开发集生成加用了 `--reuse-pilot outputs/router_pairs_20261221`。完整重跑可省略该参数。`configs/router_20261225.yaml` 记录本轮截止时间，复现时按新实验的时限调整 `experiment.end`，首个生成分片运行后保持配置不变。脚本断点续跑前会再次核对已完成任务。已冻结的模型和阈值重用时会校验摘要。

`pipeline` 在开发图就绪后用 GPU 0 至 5 生成测试图，GPU 6、7 进行开发集评分、训练校准及双卡实测。测试评分使用 GPU 0、1。`logs/` 和 `commands.jsonl` 记录命令、时间与退出状态。另开终端可运行采样器，`gpu.csv` 每 5 秒记录全机数据，`progress.md` 每 30 秒更新，`reports/` 留存北京时间 19:00 快照。

```bash
.venv/bin/python scripts/router_progress.py --out "$RUN" --until 2026-12-28T14:00:00+08:00
```

本轮还在单独进程启动了下列可选命令。它等时延实测结束后复用释放的 GPU 6、7，对已集齐 1,200 张图片的类别提前评分。全量评分时重新验证这些结果，缺项独立补跑。

```bash
.venv/bin/python scripts/run_router_experiment.py ready --out "$RUN" --gpus 6 7
```

## 重算与验收

拥有冻结预测和完整的测试逐图分数时，以下步骤均可在 CPU 上独立复算。只运行对应阶段即可，运行实测审计还需 `live/`。部分诊断支持 `--partial`。

```bash
.venv/bin/python scripts/run_router_experiment.py labels --split test --out "$RUN"
.venv/bin/python scripts/run_router_experiment.py compare --out "$RUN"
.venv-eval/bin/python scripts/check_router_random.py --out "$RUN"
.venv/bin/python scripts/router_oracle.py --out "$RUN"
.venv/bin/python scripts/audit_router_live.py --out "$RUN"
.venv/bin/python scripts/router_examples.py --out "$RUN" --split development
.venv/bin/python scripts/router_examples.py --out "$RUN" --split test
.venv/bin/python scripts/router_run_manifest.py --out "$RUN"
```

| 范围 | 相对运行目录的路径 |
|---|---|
| 清单、来源与近重复分组 | `data_v3/{prompts.jsonl,split_manifest.json,sampling_table.json,isolation_audit.json}` |
| 逐图索引与实测资源 | `{development,test}/pairs/{edge,cloud}/shard-*/index.jsonl`、`{development,test}/audit_*.json` |
| 官方原始评分与均值复核 | `{development,test}/bench/{edge,cloud}/类别/{raw,summary.json,per_image.jsonl}` |
| 辅助分、原始收益与请求 | `{development,test}/aux/`、`{development,test}/labels/{labels,requests}.jsonl` |
| 模型、选模、预测 | `models/manifest.json`、`models/predictions.jsonl`、`models/目标/特征/seed_*/router.pt` |
| 阈值与锁定信息 | `replay/{thresholds,frozen}.json` |
| 逐请求决策与随机抽样 | `replay/routes.jsonl.gz`、`replay/random_masks.jsonl`、`replay/policies.jsonl` |
| 质量与分类 | `results/summary.md`、`results/{methods,by_category,comparisons,random_runs}.csv`、`classification/` |
| 精确随机期望和事后上界 | `results/random_check.json`、`results/oracle.md` |
| 实测日志、时延分解与差异 | `live/{routes.jsonl,summary.json}`、`live_audit/{latency.csv,latency.md,differences.json}` |
| 固定样例 | `examples/` |
| 统一运行清单和资源账单 | `run_manifest.json`、`resources.csv`、`resources.md` |

实测为两张 A800 本地串行模拟，预热三轮，计时排除加载、预热、磁盘写入。每请求记录端侧编码、MLP、端侧生成、HPS、云端生成、云端 CUDA event 时间。事件时间与云端生成重叠，不能相加。阶段均值与分位数只计成功且发生相应阶段的请求，调用计费包含失败尝试。随机策略对齐时延子集中各路由实际云调用次数。真实通信、网络排队、4090 部署、其他分辨率和 FID 不在本轮计量范围。

事后上界已知测试集两端真实得分，严格固定每项实际 K。请求上界按每请求对宏均值的增益排序，直接路由另列按整条提示词的四种子平均增益排序的整提示词上界。两者只用于诊断，均不能部署或用于选择模型及阈值。

## 公开归档

- 代码、测试、实验报告和轻量结果表由 GitHub 仓库保存。
- 18 个路由模型、`pooled_emb.pt`、固定清单、冻结回放和归一化逐图分数存放在
  <https://huggingface.co/TDSXn9hai/ecflux> 的 `router_20261225/`；大文件使用
  `ecflux-base64-shards-v1` 分片，目录说明见
  [HF router README](https://huggingface.co/TDSXn9hai/ecflux/blob/main/router_20261225/README.md)。
- 26,644 张候选 PNG 不随公开发布，可按本文件协议和仓库脚本重新生成。
