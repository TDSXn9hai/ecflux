#!/usr/bin/env bash
# 阶段4 块合并 vs 删块：在未剪枝 4B 上先降深度（都减 4 个 Single Block），恢复 2000 步，
# 再按 stage2_v2 full 第 5 轮的剪枝率一次性做头 / 神经元剪枝并恢复 10000 步（总恢复步数与 full 相同，12000 步），
# 最后用与阶段3 相同的预算蒸馏（4000 步 × batch 16）。输出 outputs/stage4_merge/<name>/。
#   merge5_9   ：NanoFLUX 式合并，Single 5–9 参数取平均成 1 块
#   delete6_9  ：删连续的 Single 6–9（高相似区段）
#   delete_full：删 full 选中的 Single 6/8/10/13（只改变时机：细粒度剪枝之前）
#   bash scripts/run_stage4.sh data       # pexels_aes 切分：1000 条 D_val（val_prompts + 参考图）+ 149000 条训练集
#   bash scripts/run_stage4.sh baselines  # 新 D_val 上重测原始 4B / 9B / stage2_v2 三个剪枝模型的 HPS200（与旧 D_val 数值不可比）
#   bash scripts/run_stage4.sh prune      # 每卡一个队列（GPUS 默认 1 3），变体 i 分到 GPUS[i % 卡数]
#   bash scripts/run_stage4.sh distill    # 蒸馏；all = prune -> distill -> eval
#   bash scripts/run_stage4.sh eval       # 逐 checkpoint HPS200 / 轨迹速度场 MSE（scripts/eval_stage3.py）
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_MODULE_LOADING=LAZY
export HF_HOME=$PWD/weights/hf_home TORCH_HOME=$PWD/weights/torch_home HF_HUB_OFFLINE=1
PY=${PY:-.venv/bin/python}
OUT=${OUT:-outputs/stage4_merge}
NAMES=(merge5_9 delete6_9 delete_full)
DEPTH=("block.merge=[5,6,7,8,9]" "block.remove_first=[6,7,8,9]" "block.remove_first=[6,8,10,13]")
GPUS=(${GPUS:-1 3})
WHAT=${1:-prune}
mkdir -p $OUT

# stage2_v2/full 第 5 轮（细粒度阶段最后一轮）的剪枝率
GROUPS_FULL='[{name: G1, double: [0, 1], single: [], init: 0.077565}, {name: G2, double: [2, 3], single: [], init: 0.310258},
{name: G3, double: [4], single: [], init: 0.310258}, {name: G4, double: [], single: [0, 1, 2, 3, 4, 5, 6, 7], init: 0.155129},
{name: G5, double: [], single: [8, 9, 10, 11, 12, 13, 14, 15], init: 0.077565}, {name: G6, double: [], single: [16, 17, 18, 19], init: 0.155129}]'

if [[ $WHAT == data ]]; then
  [[ -f data/pexels_aes/index_train.jsonl ]] && { echo "skip data split"; exit 0; }
  $PY - <<'PYEOF'
import json, os, random, shutil
rows = [json.loads(l) for l in open("data/pexels_aes/index.jsonl", encoding="utf-8")]
idx = list(range(len(rows)))
random.Random(42).shuffle(idx)
val, train = sorted(idx[:1000]), sorted(idx[1000:])
os.makedirs("data/val_reference_images", exist_ok=True)
with open("data/val_meta.jsonl", "w", encoding="utf-8") as w:
    for i, r in enumerate(val):
        shutil.copy(os.path.join("data/pexels_aes", rows[r]["image"]), f"data/val_reference_images/{i:04d}.png")
        w.write(json.dumps({"idx": i, "file": f"{i:04d}.png", **rows[r]}, ensure_ascii=False) + "\n")
open("data/val_prompts.txt", "w", encoding="utf-8").write("\n".join(rows[r]["caption"] for r in val) + "\n")
with open("data/pexels_aes/index_train.jsonl", "w", encoding="utf-8") as w:
    for r in train:
        w.write(json.dumps(rows[r], ensure_ascii=False) + "\n")
print("val", len(val), "train", len(train))
PYEOF
fi

if [[ $WHAT == baselines ]]; then
  CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY scripts/eval_stage3.py --root $OUT --baselines --src outputs/stage2_v2 \
    --names full no_block fixed_ratio > $OUT/eval_baselines.log 2>&1
fi

prune_one() {  # <i> <gpu>
  local name=${NAMES[$1]}
  [[ -f $OUT/$name/pruned/prune_spec.json ]] && { echo "skip prune $name"; return; }
  mkdir -p $OUT/$name
  # apra.rollback=false：apra 关闭时 low/high 仍按旧 FID 阈值判定，开着 rollback 会把这唯一一轮撤销
  CUDA_VISIBLE_DEVICES=$2 $PY scripts/prune.py --config configs/prune.yaml --out $OUT/$name \
    --set "${DEPTH[$1]}" prune.prune_blocks=false apra.enabled=false apra.rollback=false apra.gates=null \
    eval.drift_ref=null recover.merge_steps=2000 recover.steps=10000 "groups=$GROUPS_FULL" > $OUT/$name/prune.log 2>&1
}

distill_one() {
  local name=${NAMES[$1]}
  [[ -f $OUT/$name/final/prune_spec.json ]] && { echo "skip distill $name"; return; }
  CUDA_VISIBLE_DEVICES=$2 $PY scripts/distill.py --config configs/distill.yaml --out $OUT/$name \
    --set student=$OUT/$name/pruned train.max_steps=4000 train.global_batch_size=16 \
    train.save_every=1000 distill.ramp_start=500 distill.ramp_end=2500 > $OUT/$name/distill.log 2>&1
}

eval_one() {
  CUDA_VISIBLE_DEVICES=$2 $PY scripts/eval_stage3.py --root $OUT --src $OUT --names ${NAMES[$1]} \
    > $OUT/eval_${NAMES[$1]}.log 2>&1
}

# 每张卡一个队列，变体按顺序轮流分给 GPUS，卡内顺序执行；all = prune -> distill -> eval
# ONLY="a b"：只跑这些变体（如 ONLY=delete_full GPUS=4 bash scripts/run_stage4.sh all）
if [[ $WHAT == prune || $WHAT == distill || $WHAT == eval || $WHAT == all ]]; then
  steps=($WHAT); [[ $WHAT == all ]] && steps=(prune distill eval)
  IDX=()
  for i in "${!NAMES[@]}"; do
    [[ -z ${ONLY:-} || " $ONLY " == *" ${NAMES[$i]} "* ]] && IDX+=($i)
  done
  for j in "${!GPUS[@]}"; do
    ( for k in "${!IDX[@]}"; do
        (( k % ${#GPUS[@]} == j )) || continue
        i=${IDX[$k]}
        for s in "${steps[@]}"; do
          echo "[$(date +%F' '%T)] $s ${NAMES[$i]} on GPU${GPUS[$j]}"
          ${s}_one $i ${GPUS[$j]} || { echo "FAILED $s ${NAMES[$i]}"; break; }
        done
      done ) &
  done
  wait
fi
