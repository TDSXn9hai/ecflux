# EC-FLUX 组合数据与蒸馏归档

[首轮结项](pilot/RESULTS.md) · [首轮协议](pilot/PROTOCOL.md) · [第二轮状态](ocat/RESULTS.md) · [第二轮协议](ocat/PROTOCOL.md)

首轮完成 8 次训练、16 套学生评分、4 套历史基线评分与 64 条 GenEval 子集复核。混入 20% 的 9B 首抽图相对纯 Pexels 提升组合正确率 9.28 个百分点，验真图提升 8.69 个百分点。验真相对首抽的主指标平均变化为 −0.59 个百分点，未达到预设门槛。第二轮 OCAT 据此跳过，保存协议、独立评测提示词、候选对清单和门槛回执。

## 已存证据

- `pilot/runs/` 与 `pilot/baselines/` 保存配置、回执和逐提示词原始评分。`pilot/geneval/` 保存抽样行号、生成索引和原始逐图评分。`pilot/teachers/` 保存候选图 ID、生成种子、原始检测及通过结果。体积较大的 JSON 和 JSONL 用 gzip 保持逐文件可解压。
- `pilot/prompts/` 保存实际运行输入，以这些字节为准。`pilot/data/` 保存配对槽位、候选图哈希、留出提示词及带源分片和偏移量的 Pexels 索引。第二轮的留出索引和候选对在 `ocat/` 下。
- `PROVENANCE.json` 保存原始文件哈希和归档文本内容哈希。`@PILOT@`、`@OCAT@`、`@CODE@`、`@REPO@` 是原环境路径的替代符。逐条评分的 ID、seed、布尔判定和数值与原件一致。原报告的校验值对应原始文件，其中依赖绝对路径的指纹会随路径映射变化。`MODEL_SOURCES.json` 保存模型来源和字节指纹。

## 从头重跑第一轮

在仓库根目录执行。训练环境使用 Python 3.10、Torch 2.8.0、Diffusers 0.37.0，及 bitsandbytes 0.48.2。此处使用独立训练环境的历史版本。实际版本见 `pilot/reproduction/runtime_versions.json`。准备本地 4B/9B Base 管线于 `weights/FLUX.2-klein-base-4B`、`weights/FLUX.2-klein-base-9B`，版本见 `MODEL_SOURCES.json`。拉取 9B 需要模型访问权限。将 HF 归档中的 `stage5_main_pruned` 合并到 `weights/hf_models/ecflux/stage5_main_pruned/`，同一版本的 `prune_spec.json` 也须放在该目录。重跑训练不需要历史 Ours-Full 或 Imago 权重。

```bash
python3.10 -m venv .venv-composition-train
source .venv-composition-train/bin/activate
# Select the PyTorch wheel index matching the new host's CUDA driver.
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install diffusers==0.37.0 transformers==4.51.0 accelerate==1.12.0 \
  safetensors==0.7.0 bitsandbytes==0.48.2 huggingface_hub==0.36.2 \
  numpy==2.2.6 Pillow==10.4.0 PyYAML==6.0.3
```

```bash
hf_revision=83a04438c4f907810f8e7c41f4fd451a93d7d5ac
student_root=weights/hf_models/ecflux
student=stage5_main_pruned
python tools/hf_shards/download_shards.py --repo-id TDSXn9hai/ecflux \
  --revision "$hf_revision" --output-root "$student_root" \
  --artifact "$student/model.safetensors"
python tools/hf_shards/merge_shards.py \
  --manifest "$student_root/$student/model.safetensors.shards/manifest.json" \
  --output "$student_root/$student/model.safetensors"
curl -fL "https://huggingface.co/TDSXn9hai/ecflux/resolve/$hf_revision/$student/prune_spec.json" \
  -o "$student_root/$student/prune_spec.json"
```

使用 `hf download <repo> --revision <revision> --local-dir <目录>` 下载两个 Base 管线。可逐文件用 `MODEL_SOURCES.json` 核对 SHA-256。9B 需先在模型页面获取访问权限，并在新环境使用有权下载的 Hugging Face 账户。

从 `i1-datasets/i1-pexels-512-resolution-1m-tfrecord` 的 `6e85331f2120898b6c0a37ba0b7745855622a3f6` 版本取原 TFRecord。完整分片指纹见 [Pexels 数据清单](../2026-12-03-pexels-training-data/dataset_manifest.json)。恢复脚本直接按存档偏移量抽取样本、核对 PNG 哈希、恢复原来的最短 caption 和训练顺序，无需重跑百万图美学排序。

```bash
repo="$PWD"
archive="$repo/docs/experiments/2026-12-11-composition"
out="$repo/outputs/composition_replay"
raw="$repo/data/raw/pexels_pinned"
hf download i1-datasets/i1-pexels-512-resolution-1m-tfrecord --repo-type dataset \
  --revision 6e85331f2120898b6c0a37ba0b7745855622a3f6 \
  --include 'dataset-train.tfrecord-*' --local-dir "$raw"
python scripts/restore_composition_pilot.py --out "$out" --pexels-shards "$raw"

# Replace CUDA_VISIBLE_DEVICES with the physical card assigned for this run.
CUDA_VISIBLE_DEVICES=0 python scripts/composition_pilot_candidates.py --generate-only \
  --pipeline "$repo/weights/FLUX.2-klein-base-9B" --transformer "$repo/weights/FLUX.2-klein-base-9B" \
  --prompts "$archive/pilot/prompts/train.jsonl" --out "$out/teachers/full/9B" --draws 4
python scripts/restore_composition_pilot.py --out "$out" \
  --synthetic-images "$out/teachers/full/9B/images"

# Replace this example with a future UTC cutoff in the new environment.
DEADLINE=2030-01-01T00:00:00Z
for seed in 451 452; do
  for group in A B C V; do
    CUDA_VISIBLE_DEVICES=0 python scripts/train_composition_pilot.py --repo-root "$repo" \
      --out "$out" --seed "$seed" --group "$group" --deadline "$DEADLINE"
  done
done
```

恢复 B/C 时按存档选择的候选 ID 替换数据槽位，因此重跑训练无需重做教师试选和验真决策。重生图像受推理环境影响，生成文件和重训权重可能与原实验有字节差异。若已有原始训练合成图，可额外用 `--check-original-synthetic-bytes` 验证 862 张去重图像。当前归档只包含图索引、提示词与哈希。

重测主指标可复用 `scripts/task1_quality.py`。从 `pilot/runs/*/*/evaluation/` 的协议文件恢复评测参数及资产指纹，使用恢复后的 `data/hps_holdout.jsonl` 与 `prompts/eval_256.jsonl`，各跑生成种子 29101、29102，计数政策 `target_only_v2`。GenEval CPU 评分器和安装说明在 `geneval-assets/`，其上游源码和评测权重按说明恢复。CPU 评分器须从归档复制到 `$out/geneval-assets/run_cpu.py`，以便按相对路径定位 `data/benchmarks/geneval/`。第二轮代码保留在 `scripts/*composition_ocat*.py` 与 `ecflux/distill/ocat.py`；当前首轮回执的门槛判定为跳过。
