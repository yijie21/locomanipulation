#!/usr/bin/env bash
# notebook: selfmodel_unified_abl_20261130 -- F3S taken apart, one change at a time on top of F1, on the development
# episodes 30-49 of BendPick (tree outputs/simple_dev2_vastgpu_20261128) and TabletopGrasp (tree
# outputs/simple_dev_vastgpu_20261127), ScaleBFM, perception column, from the working tree (no test episodes).
#   abl_dev.sh     every timing x {A, U} x both tasks, one job (task, arm, up to three episodes) per slot
# Timings (each on top of F1 = --settle-v 0.02, the current main table's):
#   F1  as it is                                   C   + --close-s 0.3 --close-hold-s 0.2 (the faster close)
#   L   + --lift-speed 0.2 (the faster lift)       P   + --pre-s 0 (no hold before a reach's command)
#   H   + --short-hold pregrasp=0.2 (a fixed 0.2 s after the pregrasp instead of the settle)
#   S   all four (= F3S, the test's)
# A: the direct command. U: the unified rule as the test ran it (R_D with model D, --record-ref, --avoid with the task's
# development routes, --joint; TabletopGrasp: 11 of the 20 episodes routed, 9 straight; BendPick: none routed).
# Rows: $RUN/rows/<arm>_<task>.jsonl (arm = <A|U>_<timing>); progress $RUN/run.log. SLOTS: parallel jobs (default 8, GPU 1).
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
cd $W || exit 2
RUN=${ABL_RUN:-$W/outputs/selfmodel_unified_f3_20261130/abl}
SD=$W/outputs/selfmodel_simpledata_vastgpu_20261127
MODEL=$SD/train/models_D_s0/E3_ensemble_f1 TEMPLATE=$SD/data3/data/all.npz
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
E=scripts/experiments/simple_eval_20261112
declare -A TREE=([BendPickMP]=$W/outputs/simple_dev2_vastgpu_20261128 [TabletopGraspMP]=$W/outputs/simple_dev_vastgpu_20261127)
export REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src
export OMP_NUM_THREADS=1 MUJOCO_GL=egl SIMPLE_ROOT=$W/third_party/SIMPLE SIMPLE_LEVELS=0,1,2,3,4
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
export LML_G1_BACKEND=${LML_G1_BACKEND:-/workspace/third_party_downloads/g1_backend_25d262a}
SETS="--bench-set controller=scalebfm --bench-set sensor=rgbd"
F1="--settle-v 0.02"
declare -A TIM=(
  [F1]="$F1"
  [C]="$F1 --close-s 0.3 --close-hold-s 0.2"
  [L]="$F1 --lift-speed 0.2"
  [P]="$F1 --pre-s 0"
  [H]="$F1 --short-hold pregrasp=0.2"
  [S]="$F1 --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2 --pre-s 0 --short-hold pregrasp=0.2"
)
declare -A UID_=([F1]=20 [C]=21 [L]=22 [P]=23 [H]=24 [S]=25)
TIMINGS=${ABL_TIMINGS:-"S H P C L F1"}
TASKS=${ABL_TASKS:-"TabletopGraspMP BendPickMP"}
N=${SLOTS:-8}
mkdir -p $RUN/rows $RUN/rows_job $RUN/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $RUN/run.log; }
for T in $TASKS; do [ -d ${TREE[$T]}/uni_check/P/U/via ] || { log "FAIL: no ${TREE[$T]}/uni_check/P/U/via"; exit 2; }; done
cp $E/simple_bench.py $0 $RUN/logs/
log "start $(git log -1 --format=%h) + uncommitted (simple_bench.py copy in logs/, md5 $(md5sum < $E/simple_bench.py | cut -c1-8))"
job() {  # job <task> <A|U> <timing> <episodes, comma list>
  local T=$1 k=$2 tm=$3 eps=$4 opt
  opt=${TIM[$tm]}
  if [ $k = U ]; then
    opt="--correct $MODEL --correct-template $TEMPLATE --correct-out $RUN/corr_U_${tm}_$T --correct-arm-id ${UID_[$tm]}
      --correct-rule R --record-ref --avoid ${TREE[$T]}/uni_check/P/U/via --joint $opt"
  fi
  # shellcheck disable=SC2086
  SIMPLE_EVAL_OUT=${TREE[$T]} nice -n 10 $PY $E/simple_bench.py $T --method direct $SETS --trace --episodes $eps $opt \
    --out $RUN/rows_job/${k}_${tm}_${T}__${eps//,/_}.jsonl >> $RUN/logs/${k}_${tm}_$T.log 2>&1
  log "${k}_$tm $T $eps: exit $?"
}
for k in U A; do
  for tm in $TIMINGS; do
    for T in $TASKS; do
      for c in 30,31,32 33,34,35 36,37,38 39,40,41 42,43,44 45,46,47 48,49; do
        while [ "$(jobs -rp | wc -l)" -ge "$N" ]; do wait -n; done
        job $T $k $tm $c &
      done
    done
  done
done
wait
for k in U A; do
  for tm in $TIMINGS; do
    for T in $TASKS; do
      python3 -c "
import json, sys
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
rows.sort(key=lambda r: (int(r['level']), int(r['index'])))
open(sys.argv[1], 'w').writelines(json.dumps(r) + '\n' for r in rows)" $RUN/rows/${k}_${tm}_$T.jsonl $RUN/rows_job/${k}_${tm}_${T}__*.jsonl
      log "${k}_$tm $T: $(wc -l < $RUN/rows/${k}_${tm}_$T.jsonl) rows"
    done
  done
done
log "DONE"
