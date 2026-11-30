#!/usr/bin/env bash
# 阶段6 蒸馏消融（开题 4.3 的必做项）：学生 = outputs/stage5_apra/main/pruned（2.891B，最终压缩率），
# 统一代理预算 4000 步 × batch 64（lr 余弦退火到 0，hid/attn 在 500→2500 步线性加入），其余同 configs/distill.yaml。
# 输出 outputs/stage6_distill_abl/<name>/。
#   bash scripts/run_stage6.sh train   # 依次训练，每个实验占 GPUS 全部卡（torchrun 数据并行），已完成的跳过
#   bash scripts/run_stage6.sh eval    # 逐 checkpoint HPS200 / 轨迹速度场 MSE（scripts/eval_stage3.py）
#   bash scripts/run_stage6.sh all     # train 后 eval
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_MODULE_LOADING=LAZY
export HF_HOME=$PWD/weights/hf_home TORCH_HOME=$PWD/weights/torch_home HF_HUB_OFFLINE=1
PY=${PY:-.venv/bin/python}
OUT=${OUT:-outputs/stage6_distill_abl}
STUDENT=outputs/stage5_apra/main/pruned
GPUS=${GPUS:-1,3,4}
NG=$(echo $GPUS | tr ',' '\n' | wc -l)
COMMON="train.max_steps=4000 train.global_batch_size=64 train.save_every=2000 distill.ramp_start=500 distill.ramp_end=2500"
NAMES=(full no_vel no_hid no_attn attn_k1 attn_k3 attn_k5)
declare -A EXTRA=(
  [full]=""
  [no_vel]="distill.use_vel=false distill.lambda_gt=1.0"   # 去掉速度场对齐，改用真值 Rectified Flow 损失
  [no_hid]="distill.use_hid=false"
  [no_attn]="distill.use_attn=false"
  [attn_k1]="distill.attn_k=1"
  [attn_k3]="distill.attn_k=3"
  [attn_k5]="distill.attn_k=5"
)
WHAT=${1:-all}
ONLY=${ONLY:-}
mkdir -p $OUT

if [[ $WHAT == train || $WHAT == all ]]; then
  for name in "${NAMES[@]}"; do
    [[ -n $ONLY && " $ONLY " != *" $name "* ]] && continue
    d=$OUT/$name
    [[ -f $d/final/prune_spec.json ]] && { echo "skip $name"; continue; }
    mkdir -p $d
    for attempt in 1 2 3; do   # 异常退出时从 <d>/resume 续训
      echo "[$(date +%F' '%T)] train $name attempt $attempt on GPU $GPUS"
      CUDA_VISIBLE_DEVICES=$GPUS .venv/bin/torchrun --nproc_per_node $NG --master_port 29613 scripts/distill.py \
        --config configs/distill.yaml --out $d --set student=$STUDENT $COMMON ${EXTRA[$name]} >> $d/distill.log 2>&1 && break
      echo "attempt $attempt of $name exited with error"
    done
    [[ -f $d/final/prune_spec.json ]] || echo "FAILED train $name"
  done
fi

if [[ $WHAT == eval || $WHAT == all ]]; then
  G=${GPUS%%,*}
  for name in "${NAMES[@]}"; do
    [[ -n $ONLY && " $ONLY " != *" $name "* ]] && continue
    [[ -f $OUT/$name/final/prune_spec.json ]] || continue
    echo "[$(date +%F' '%T)] eval $name on GPU $G"
    CUDA_VISIBLE_DEVICES=$G $PY scripts/eval_stage3.py --root $OUT --src $STUDENT --names $name --final_step 4000 \
      > $OUT/eval_$name.log 2>&1 || echo "FAILED eval $name"
  done
fi
