#!/usr/bin/env bash
# 阶段4/5 进度监控：每 INTERVAL 秒把各变体所处阶段、步数、最近 loss、已有评测结果和 GPU 占用写入
# $OUT/progress.txt（覆盖），同时追加到 progress.log；全部变体评测完或出现 FAILED 时退出。
#   bash scripts/monitor_stage4.sh
#   OUT=outputs/stage5_apra NAMES="main main_rep" GPU_ROWS="2p;4p;5p" bash scripts/monitor_stage4.sh   # 阶段5（含 drift_ref）
#   DONE_STEP=20000：final 对应的步数（长蒸馏）
cd "$(dirname "$0")/.."
OUT=${OUT:-outputs/stage4_merge}
INTERVAL=${INTERVAL:-1800}
NAMES=(${NAMES:-merge5_9 delete6_9 delete_full})
GPU_ROWS=${GPU_ROWS:-2p;4p;5p}   # nvidia-smi 输出行（GPU 编号 + 1）
LOG_EVERY=50   # configs/prune.yaml recover.log_every

report() {
  echo "===== $(date +%F' '%T)"
  if [[ -d $OUT/drift_ref ]]; then
    k=$(ls -d $OUT/drift_ref/ckpt_*/metrics.json 2>/dev/null | wc -l)
    echo "drift_ref: $k/6 ckpt, $(grep -oE "drift_c[0-9]/loss=[0-9.]+" $OUT/drift_ref/run.log 2>/dev/null | tail -1)"
  fi
  for n in "${NAMES[@]}"; do
    d=$OUT/$n
    if [[ -f $d/metrics.json ]] && grep -q "\"${DONE_STEP:-4000}\"" $d/metrics.json; then st="done"
    elif [[ -f $d/distill.log ]]; then
      last=$(grep -o "step=[0-9]* .*" $d/distill.log | tail -1 | cut -c1-110)
      st="distill ${last:-starting}"
    elif [[ -f $d/prune.log ]]; then
      m=$(grep -c "merge/loss" $d/prune.log); r=$(grep -cE "recover_r[0-9]+/loss" $d/prune.log)
      loss=$(grep -oE "(merge|recover_r[0-9]+)/loss=[0-9.]+" $d/prune.log | tail -1)
      rounds=$(grep -E "\[APRA\] round [0-9]+:|rolled back" $d/prune.log | sed -E 's/.*\[APRA\] //' | cut -c1-90 | tail -2 | tr '\n' ' ')
      st="prune depth-recover $((m * LOG_EVERY))/2000, finegrained-recover $((r * LOG_EVERY)) steps, $loss ${rounds}"
      [[ $(tail -1 $d/prune.log) == *"[drift] waiting"* ]] && st="$st (waiting for drift_ref)"
      [[ -f $d/pruned/prune_spec.json ]] && st="pruned (waiting for distill)"
    else st="queued"; fi
    echo "$n: $st"
    [[ -f $d/history.json ]] && python3 -c "
import json; h = json.load(open('$d/history.json'))
print('  prune: params %.3fB, aux_final %s' % (h['params_final'] / 1e9,
      {k: round(v, 4) for k, v in h.get('aux_final', {}).items() if k in ('hps', 'hps_abs', 'traj_velocity_mse')}))"
    [[ -f $d/metrics.json ]] && python3 -c "
import json; m = json.load(open('$d/metrics.json'))
print('  eval: ' + ', '.join('step %s hps_drop %.4f traj %.1f' % (s, v['hps_drop'], v['traj']) for s, v in sorted(m.items(), key=lambda x: int(x[0]))))"
  done
  [[ -f $OUT/_base4b/metrics.json ]] && echo "base 4B HPS200: $(python3 -c "import json; print(round(json.load(open('$OUT/_base4b/metrics.json'))['hps_abs'], 4))")"
  grep -h "^FAILED" $OUT/run_*.log 2>/dev/null
  for n in "${NAMES[@]}"; do
    for f in $OUT/$n/prune.log $OUT/$n/distill.log $OUT/eval_$n.log; do
      [[ -f $f ]] && grep -q "Traceback" $f && echo "ERROR in $f: $(grep -E 'Error' $f | tail -1 | cut -c1-200)"
    done
  done
  f=$OUT/drift_ref/run.log
  [[ -f $f ]] && grep -q "Traceback" $f && echo "ERROR in $f: $(grep -E 'Error' $f | tail -1 | cut -c1-200)"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n "$GPU_ROWS"
}

while true; do
  r=$(report)
  echo "$r" > $OUT/progress.txt
  echo "$r" >> $OUT/progress.log
  echo "$r" | grep -q "FAILED\|ERROR in" && exit 1
  [[ $(echo "$r" | grep -c ": done$") -eq ${#NAMES[@]} ]] && exit 0
  sleep $INTERVAL
done
