#!/usr/bin/env bash
# 阶段5 主线正式版：先删 Single 6/8/10/13（stage4 delete_full），再用动态 APRA（双闸门 + 漂移校正，configs/prune.yaml 原设置）
# 做细粒度剪枝，之后与阶段3/4 同预算蒸馏。漂移参照在新 D_val 上重训（旧 drift_ref 不在本机，且 D_val 已重建）。
# 输出 outputs/stage5_apra/{drift_ref, main, main_rep}/。main_rep 只换恢复训练种子，估计 APRA 的运行间波动。
#   bash scripts/run_stage5.sh all      # GPU1 训漂移参照；GPU3 / GPU4 同时跑 main / main_rep（APRA 每轮自动等待参照 ckpt）
#   bash scripts/run_stage5.sh eval     # 逐 checkpoint HPS200 / 轨迹速度场 MSE（scripts/eval_stage3.py）
#   bash scripts/run_stage5.sh long     # main 按开题设定长蒸馏：20000 步 × 64（configs/distill.yaml 默认值），
#                                       # LONG_GPUS（默认 1,3,4）torchrun 数据并行，中断后自动从 main_long/resume 续训；结束后逐 ckpt 评测
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_MODULE_LOADING=LAZY
export HF_HOME=$PWD/weights/hf_home TORCH_HOME=$PWD/weights/torch_home HF_HUB_OFFLINE=1
PY=${PY:-.venv/bin/python}
OUT=${OUT:-outputs/stage5_apra}
DRIFT_GPU=${DRIFT_GPU:-1}
NAMES=(main main_rep)
EXTRA=("" "recover.seed=43")
GPUS=(${GPUS:-3 4})
WHAT=${1:-all}
mkdir -p $OUT/drift_ref

drift() {
  [[ -f $OUT/drift_ref/ckpt_6/metrics.json ]] && { echo "skip drift_ref"; return; }
  # 6 个 ckpt × 2000 步：删块后恢复 1 段 + APRA 最多 5 轮
  CUDA_VISIBLE_DEVICES=$DRIFT_GPU $PY scripts/drift_ref.py --config configs/prune.yaml --out $OUT/drift_ref --chunks 6 \
    > $OUT/drift_ref/run.log 2>&1
}

prune_one() {  # <i> <gpu>
  local name=${NAMES[$1]}
  [[ -f $OUT/$name/pruned/prune_spec.json ]] && { echo "skip prune $name"; return; }
  mkdir -p $OUT/$name
  CUDA_VISIBLE_DEVICES=$2 $PY scripts/prune.py --config configs/prune.yaml --out $OUT/$name \
    --set "block.remove_first=[6,8,10,13]" prune.prune_blocks=false recover.merge_steps=2000 \
    eval.drift_ref=$OUT/drift_ref ${EXTRA[$1]} > $OUT/$name/prune.log 2>&1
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

if [[ $WHAT == long ]]; then
  L=$OUT/main_long; LONG_GPUS=${LONG_GPUS:-1,3,4}
  n=$(echo $LONG_GPUS | tr ',' '\n' | wc -l)
  mkdir -p $L
  for attempt in 1 2 3; do   # 进程异常退出时从 resume/ 续训，最多重试 3 次
    [[ -f $L/final/prune_spec.json ]] && break
    echo "[$(date +%F' '%T)] distill main_long attempt $attempt on GPU $LONG_GPUS"
    CUDA_VISIBLE_DEVICES=$LONG_GPUS .venv/bin/torchrun --nproc_per_node $n --master_port 29612 scripts/distill.py \
      --config configs/distill.yaml --out $L --set student=$OUT/main/pruned >> $L/distill.log 2>&1 \
      || echo "attempt $attempt exited with error"
  done
  [[ -f $L/final/prune_spec.json ]] || { echo "FAILED distill main_long"; exit 1; }
  echo "[$(date +%F' '%T)] eval main_long on GPU ${LONG_GPUS%%,*}"
  CUDA_VISIBLE_DEVICES=${LONG_GPUS%%,*} $PY scripts/eval_stage3.py --root $OUT --src $OUT/main/pruned --names main_long \
    --final_step 20000 > $OUT/eval_main_long.log 2>&1
  exit
fi

if [[ $WHAT == all ]]; then
  ( drift || echo "FAILED drift_ref" ) &
  steps=(prune distill eval)
elif [[ $WHAT == drift ]]; then
  drift; exit
else
  steps=($WHAT)
fi
for i in "${!NAMES[@]}"; do
  g=${GPUS[$((i % ${#GPUS[@]}))]}
  ( for s in "${steps[@]}"; do
      echo "[$(date +%F' '%T)] $s ${NAMES[$i]} on GPU$g"
      ${s}_one $i $g || { echo "FAILED $s ${NAMES[$i]}"; break; }
    done ) &
done
wait
