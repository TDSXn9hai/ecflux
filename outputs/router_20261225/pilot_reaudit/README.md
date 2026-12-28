# 旧 pilot 的 CPU 复核

从仓库根目录重跑，脚本仅写入本目录。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B outputs/router_20261225/pilot_reaudit/reaudit.py
```

旧清单选取 `data/router_20261221/prompts.jsonl` 中 `pilot=true` 的 80 条 train 提示词，八类各 10 条。每条使用种子 701、702，端云各 160 张。`scripts/build_router_labels.py` 严格模式按 `(prompt_id, seed, model_id)` 和图片 SHA256 关联旧图、评分和 `outputs/router_20261225/aux_pilot`。CLIP 与 HPS 仅用于辅助分析。标签取两种子同种子云减端分差的平均值，大于 0 为正，7 条平局归负。

## 正样本

| 范围 | 旧存档 z-score | 旧聚合改原始分差 | train 分组与原始分差 |
|---|---:|---:|---:|
| 旧 pilot 80 条 | 27 | 50 | 50 |
| 其中复杂类 10 条 | 3 | 8 | 8 |
| 最终训练清单保留的旧 75 条 | 27 | 48 | 48 |

旧存档 `outputs/router_labels_pilot_20261221/all` 的零阈值对应原始分差均值 0.06731917。改用原始零阈值后 23 条由负变正。修正复杂类聚合改变了 36 张图的分数，未额外翻转标签。

## 原始分项

逐图核对 320 张图片的哈希、原始映射、分数和历史记录。两端各 11 份原始汇总全部通过，最大均值绝对误差约 1.11×10⁻¹⁶。检查包括 BLIP 八轮乘积、二维检测映射、计数总分及分母。其余七类沿用历史逐图分数。

| 复杂类每端 20 张 | edge 均值 | cloud 均值 |
|---|---:|---:|
| BLIP 属性 | 0.453505 | 0.607220 |
| UniDet 二维空间 | 0 | 0 |
| CLIP 动作 | 0.285693 | 0.296643 |
| 历史三项平均 | 0.246399 | 0.301288 |
| 官方 train 名单重聚合 | 0.317599 | 0.393099 |

按 `question_id` 对齐三路，使用官方脚本的临时副本按每条 2 张复算，再独立逐图核对。每端 6 张取属性与空间均值，12 张取属性与动作均值，2 张取三项平均。两端各 18 张改变。

## 最终保留范围

按 `outputs/router_20261225/data_v3/prompts.jsonl` 和正式生成协议核对，75 条仍在 train，覆盖每端 150 张，共 300 张。按清单及模型指纹、生成配置确定可复用范围，实际生成进度另计。这里的两种子标签只用于旧试跑复核，正式标签另需 703、704。

| 类别 | 保留提示词 | 两端旧图 | 剔除的旧 ID |
|---|---:|---:|---|
| color、texture、non_spatial、numeracy | 各 10 | 共 160 | 无 |
| shape | 9 | 36 | `shape-train-0380` |
| spatial | 9 | 36 | `spatial-train-0224` |
| 3d_spatial | 9 | 36 | `3d_spatial-train-0638` |
| complex | 8 | 32 | `complex-train-0039`、`complex-train-0467` |

`labels/labels.jsonl` 保存 80 条修正标签，`labels/requests.jsonl` 保存 160 条带辅助项的请求。`comparison.jsonl` 逐条列出三种分差、标签与保留状态。`bench/` 保存逐图分数，`raw_checks.json` 记录复核及来源，`summary.json` 提供分类统计、输入指纹和严格模式命令。
