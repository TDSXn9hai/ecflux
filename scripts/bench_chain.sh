#!/usr/bin/env bash
# 等蒸馏消融（scripts/run_stage6.sh）完成、GPU1/3/4 让出后，依次：HPSv3 冒烟测试 -> 生成 -> 等 HPSv3 权重就绪 -> 评测 -> 汇总。
cd "$(dirname "$0")/.."
while ! grep -q ALLDONE outputs/stage6_distill_abl/run_all.log 2>/dev/null; do sleep 600; done
echo "[$(date +%F' '%T)] ablations done"
hpsv3_ready() { [[ -f weights/hpsv3/HPSv3/HPSv3.safetensors && -f weights/hpsv3/Qwen2-VL-7B-Instruct/model-00005-of-00005.safetensors ]] \
  && ! pgrep -f "download_hf.py modelscope model (MizzenAI/HPSv3|Qwen/Qwen2-VL)" > /dev/null; }
if hpsv3_ready; then   # 冒烟测试：12 张已有样例图
  S=outputs/bench/_hpsv3_smoke; mkdir -p $S
  .venv/bin/python - <<'PYEOF'
import json, os
d = "outputs/stage5_apra/main_long/samples/step_20000"
prompts = open("data/val_prompts.txt").read().splitlines()
with open("outputs/bench/_hpsv3_smoke/index.jsonl", "w") as f:
    for n in sorted(os.listdir(d)):
        i = int(n[:5]); f.write(json.dumps({"idx": i, "prompt": prompts[i], "path": os.path.join(d, n)}) + "\n")
PYEOF
  CUDA_VISIBLE_DEVICES=1 .venv-hpsv3/bin/python scripts/score_hpsv3.py --images $S --out $S/eval > $S/run.log 2>&1 \
    && echo "hpsv3 smoke ok: $(cat $S/eval/summary.json | tr -d '\n ')" || echo "hpsv3 smoke FAILED (see $S/run.log)"
fi
GPUS="1 3 4" bash scripts/run_bench.sh gen
while ! hpsv3_ready; do sleep 300; done
GPUS="1 3 4" bash scripts/run_bench.sh eval
bash scripts/run_bench.sh sum
echo BENCHDONE
