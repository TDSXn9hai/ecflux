#!/usr/bin/env bash
# 表2 / 表3 基准评测：9B 教师、原始 4B、Ours-PruneOnly（stage5 main/pruned）、Ours-Full（stage5 main_long/final）。
# 生成用主环境 .venv；GenEval / T2I-CompBench 官方评测用 .venv-eval（torch 2.1 + mmcv-full 1.7 + mmdet 2.x + detectron2）。
# 设置：512px 为主表（与训练、D_val 一致），GenEval 另测 1024px；seed 42，20 步，CFG 4.0。
#   GenEval 553 条 × 4 张；T2I-CompBench val 8 类 × ~300 条 × 4 张；COCO-30k 前 10k 条（FID-10k / CLIP）；HPSv2 benchmark 4 类 × 800 条；
#   HPSv3 benchmark（HPDv3）12 类 × 250 条（每类按 seed 42 从 1000 条中抽取，下标见 data/benchmarks/hpsv3/<类>.idx.json；打分用 .venv-hpsv3 + weights/hpsv3，scripts/score_hpsv3.py）。
#   bash scripts/run_bench.sh data   # COCO-30k parquet -> data/coco30k.txt + data/coco30k_images，取前 10k 为 data/coco10k*
#   bash scripts/run_bench.sh gen    # 每卡一个 worker 从任务表领取生成任务（mkdir 占位），已完成的跳过
#   bash scripts/run_bench.sh eval   # 各基准官方评测 + CLIP / HPSv2 / FID + 效率
#   bash scripts/run_bench.sh sum    # 汇总为 outputs/bench/summary.{json,md}
#   bash scripts/run_bench.sh all    # gen -> eval -> sum
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
export CUDA_MODULE_LOADING=LAZY HF_HOME=$ROOT/weights/hf_home TORCH_HOME=$ROOT/weights/torch_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY=$ROOT/.venv/bin/python
EPY=$ROOT/.venv-eval/bin/python
HPY=$ROOT/.venv-hpsv3/bin/python
OUT=${OUT:-outputs/bench}
GPUS=(${GPUS:-1 3 4})
B=$ROOT/data/benchmarks
T2I=$B/T2I-CompBench
P4=weights/FLUX.2-klein-base-4B
declare -A PIPE=([teacher9b]=weights/FLUX.2-klein-base-9B [base4b]=$P4 [prune_only]=$P4 [full]=$P4)
declare -A DIT=([teacher9b]= [base4b]= [prune_only]=outputs/stage5_apra/main/pruned [full]=outputs/stage5_apra/main_long/final)
MODELS=(teacher9b full prune_only base4b)
T2I_CATS=(color shape texture spatial non_spatial complex numeracy 3d_spatial)
HPS_STYLES=(anime concept-art paintings photo)
HPS3_CATS=(Characters Arts Design Architecture Animals Natural_Scenery Transportation Products Others Plants Food Science)
COMMON="--steps 20 --guidance_scale 4.0 --seed 42"
WHAT=${1:-all}
mkdir -p $OUT/.claims

if [[ $WHAT == data ]]; then
  $PY - <<'PYEOF'
import glob, json, os
import pyarrow.parquet as pq
if not os.path.exists("data/coco30k.txt"):
    os.makedirs("data/coco30k_images", exist_ok=True)
    caps, i = [], 0
    with open("data/coco30k_meta.jsonl", "w") as w:
        for f in sorted(glob.glob("data/raw/coco-30-val-2014/data/*.parquet")):
            for d in pq.read_table(f).to_pylist():
                name = f"{i:05d}.jpg"
                open(f"data/coco30k_images/{name}", "wb").write(d["image"]["bytes"])
                cap = " ".join(d["caption"].split())
                caps.append(cap)
                w.write(json.dumps({"idx": i, "file": name, "coco_file": d["image"].get("path"), "caption": cap}) + "\n")
                i += 1
    open("data/coco30k.txt", "w").write("\n".join(caps) + "\n")
caps = open("data/coco30k.txt").read().splitlines()
open("data/coco10k.txt", "w").write("\n".join(caps[:10000]) + "\n")
os.makedirs("data/coco10k_images", exist_ok=True)
for i in range(10000):
    dst = f"data/coco10k_images/{i:05d}.jpg"
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(f"data/coco30k_images/{i:05d}.jpg"), dst)
print("coco30k", len(caps), "coco10k", 10000)
PYEOF
  exit
fi

# 生成任务：<task>|<generate.py 参数>
gen_tasks() {
  echo "geneval512|--format geneval --prompts $B/geneval/prompts/evaluation_metadata.jsonl --n_per_prompt 4 --height 512 --width 512 --batch_size 4"
  echo "geneval1024|--format geneval --prompts $B/geneval/prompts/evaluation_metadata.jsonl --n_per_prompt 4 --height 1024 --width 1024 --batch_size 2"
  for c in "${T2I_CATS[@]}"; do
    echo "t2i_$c|--format t2icompbench --prompts $T2I/examples/dataset/${c}_val.txt --n_per_prompt 4 --height 512 --width 512 --batch_size 4"
  done
  echo "coco10k|--prompts data/coco10k.txt --height 512 --width 512 --batch_size 4"
  for s in "${HPS_STYLES[@]}"; do
    echo "hps_$s|--prompts $B/hpsv2/$s.txt --height 512 --width 512 --batch_size 4"
  done
  for c in "${HPS3_CATS[@]}"; do
    echo "hpsv3_$c|--prompts $B/hpsv3/$c.txt --height 512 --width 512 --batch_size 4"
  done
}

claim() { mkdir "$OUT/.claims/$1" 2>/dev/null; }

if [[ $WHAT == gen || $WHAT == all ]]; then
  # 9B 最慢，排在前面；各卡按顺序领取 (模型, 任务)
  JOBS=()
  for m in "${MODELS[@]}"; do while IFS= read -r t; do JOBS+=("$m|$t"); done < <(gen_tasks); done
  for g in "${GPUS[@]}"; do
    ( for job in "${JOBS[@]}"; do
        IFS='|' read -r m task args <<< "$job"
        d=$OUT/$m/$task
        [[ -f $d/.done ]] && continue
        claim "gen_${m}_$task" || continue
        mkdir -p $d
        targ=(); [[ -n ${DIT[$m]} ]] && targ=(--transformer ${DIT[$m]})
        echo "[$(date +%F' '%T)] gen $m $task on GPU$g"
        if CUDA_VISIBLE_DEVICES=$g $PY scripts/generate.py --pipeline ${PIPE[$m]} "${targ[@]}" $args $COMMON \
             --out $d > $d/gen.log 2>&1; then touch $d/.done
        else echo "FAILED gen $m $task (see $d/gen.log)"; rmdir "$OUT/.claims/gen_${m}_$task"; fi
      done ) &
  done
  wait
fi

# 单个 (模型, 评测) 任务
eval_one() {  # <model> <task> <gpu>
  local m=$1 task=$2 g=$3 d=$ROOT/$OUT/$1/$2 r
  case $task in
    geneval*)
      ( cd $B/geneval && CUDA_VISIBLE_DEVICES=$g $EPY evaluation/evaluate_images.py $d --outfile $d/results.jsonl \
          --model-path $ROOT/weights/benchmark_eval && $EPY evaluation/summary_scores.py $d/results.jsonl > $d/summary.txt ) ;;
    t2i_color|t2i_shape|t2i_texture)
      ( cd $T2I/BLIPvqa_eval && CUDA_VISIBLE_DEVICES=$g $EPY BLIP_vqa.py --out_dir=$d/ ) ;;
    t2i_spatial)
      ( cd $T2I/UniDet_eval && CUDA_VISIBLE_DEVICES=$g $EPY 2D_spatial_eval.py --outpath $d/ ) ;;
    t2i_3d_spatial)
      ( cd $T2I/UniDet_eval && CUDA_VISIBLE_DEVICES=$g $EPY 3D_spatial_eval.py --outpath $d ) ;;   # 不能带末尾 /，否则深度图路径对不上
    t2i_numeracy)
      ( cd $T2I/UniDet_eval && CUDA_VISIBLE_DEVICES=$g $EPY numeracy_eval.py --outpath $d/ ) ;;
    t2i_non_spatial)
      ( cd $T2I/CLIPScore_eval && CUDA_VISIBLE_DEVICES=$g $EPY CLIP_similarity.py --outpath $d/ ) ;;
    t2i_complex)
      ( cd $T2I/BLIPvqa_eval && CUDA_VISIBLE_DEVICES=$g $EPY BLIP_vqa.py --out_dir=$d/ ) &&
      ( cd $T2I/UniDet_eval && CUDA_VISIBLE_DEVICES=$g $EPY 2D_spatial_eval.py --outpath $d/ --complex True ) &&
      ( cd $T2I/CLIPScore_eval && CUDA_VISIBLE_DEVICES=$g $EPY CLIP_similarity.py --outpath $d/ --complex True ) &&
      ( cd $T2I/3_in_1_eval && T2I_NUM_PER_PROMPT=4 $EPY 3_in_1.py --outpath $d/ --data_path $T2I/examples/dataset ) ;;
    coco10k)
      CUDA_VISIBLE_DEVICES=$g $PY scripts/evaluate.py --images $d --ref_dir data/coco10k_images --metrics fid clip \
        --out $d/eval ;;
    hps_*)
      CUDA_VISIBLE_DEVICES=$g $PY scripts/evaluate.py --images $d --metrics hps --out $d/eval ;;
    hpsv3_*)
      CUDA_VISIBLE_DEVICES=$g $HPY scripts/score_hpsv3.py --images $d --out $d/eval ;;
    eff512|eff1024)
      r=${task#eff}
      CUDA_VISIBLE_DEVICES=$g $PY scripts/evaluate.py --transformer ${DIT[$m]:-${PIPE[$m]}} --metrics efficiency \
        --resolution $r --steps 20 --out $d ;;
  esac
}

if [[ $WHAT == eval || $WHAT == all ]]; then
  ETASKS=(geneval512 geneval1024 "${T2I_CATS[@]/#/t2i_}" coco10k "${HPS_STYLES[@]/#/hps_}" "${HPS3_CATS[@]/#/hpsv3_}" eff512 eff1024)
  for g in "${GPUS[@]}"; do
    ( for m in "${MODELS[@]}"; do for task in "${ETASKS[@]}"; do
        d=$OUT/$m/$task
        [[ -f $d/.eval_done ]] && continue
        [[ $task == eff* ]] || [[ -f $d/.done ]] || continue
        claim "eval_${m}_$task" || continue
        mkdir -p $d
        echo "[$(date +%F' '%T)] eval $m $task on GPU$g"
        if eval_one $m $task $g > $d/eval.log 2>&1; then touch $d/.eval_done
        else echo "FAILED eval $m $task (see $d/eval.log)"; rmdir "$OUT/.claims/eval_${m}_$task"; fi
      done; done ) &
  done
  wait
fi

if [[ $WHAT == sum || $WHAT == all ]]; then
  $PY scripts/summarize_bench.py --root $OUT
fi
