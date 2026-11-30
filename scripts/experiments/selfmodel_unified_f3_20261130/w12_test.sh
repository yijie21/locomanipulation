#!/usr/bin/env bash
# notebook: selfmodel_unified_w12_test_20261130 -- the W12 timing on SIMPLE's four pick tasks' test episodes (the same 120
# as selfmodel_unified_20261127, _f1_20261128 and _f3s_test_20261130), ScaleBFM, perception column (RGB-D), vastgpu GPU 1, from the frozen copy
# $O/asrun/repo (checked against $O/asrun/CODE_MD5 before each step).
#   w12_test.sh <step>    AF1, UF1, AW12, UW12, or all (those four in that order)
# AF1 / UF1   the current main table's timing F1 (--settle-v 0.02), again from this copy: they must equal the 2026-11-28 rows
#             (outputs/selfmodel_unified_20261127/run/rows/AF1_*, UF1_*) episode by episode
# AW12 / UW12 W12 = F1 + --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2 --pre-s 0 --settle-win-steps 12 (the settle kept,
#             its observation window 12 policy steps = 0.24 s instead of 25)
# U arms      the unified rule as the test ran it: R_D with model D (--correct-rule R), --record-ref, the routes of
#             selfmodel_unified_20261127's run (P/U/via: TabletopGrasp's blocked episodes; --joint), else the straight R_D
# Slots: SLOTS (default "1 1 1 1 1 1 1 1", eight processes on GPU 1), one (arm, task, three episodes) job after another;
# nice 10, one thread. Progress: $RUN/run.log.
set -uo pipefail
STEP=$1
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/selfmodel_unified_w12_test_20261130
R=$O/asrun/repo RUN=$O/run
VIA=$W/outputs/selfmodel_unified_20261127/run/P/U/via
SD=$W/outputs/selfmodel_simpledata_vastgpu_20261127
MODEL=$SD/train/models_D_s0/E3_ensemble_f1 TEMPLATE=$SD/data3/data/all.npz
S=$W/third_party/SIMPLE
EVAL_OUT=$W/outputs/simple_eval_20261112 LEVELS=0,1,2
TASKS="XMovePickTeleop XMoveBendPickTeleop BendPickMP TabletopGraspMP"
ALL=$(seq -s, 0 29)
read -ra SL <<< "${SLOTS:-1 1 1 1 1 1 1 1}"
cd $R || exit 2
PY=$R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
E=scripts/experiments/simple_eval_20261112
export REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src
export OMP_NUM_THREADS=1 MUJOCO_GL=egl SIMPLE_ROOT=$S SIMPLE_EVAL_OUT=$EVAL_OUT SIMPLE_LEVELS=$LEVELS NUMPY_MADVISE_HUGEPAGE=0
export LML_G1_BACKEND=${LML_G1_BACKEND:-/workspace/third_party_downloads/g1_backend_25d262a}
SETS="--bench-set controller=scalebfm --bench-set sensor=rgbd"
mkdir -p $RUN/rows $RUN/rows_job $RUN/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $RUN/run.log; }
(cd $R && md5sum -c --quiet ../CODE_MD5) || { log "FAIL $STEP: the frozen copy differs from its CODE_MD5"; exit 2; }
[ -d $VIA ] || { log "FAIL $STEP: no $VIA"; exit 2; }
CORR="--correct $MODEL --correct-template $TEMPLATE"
F1="--settle-v 0.02"
W12="$F1 --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2 --pre-s 0 --settle-win-steps 12"
UOPT="--correct-rule R --record-ref --avoid $VIA --joint"
declare -A ARM_ID=([UF1]=10 [UW12]=13)
job() {  # job <arm> <task> <episodes> <gpu> [simple_bench options...]
  local arm=$1 T=$2 eps=$3 g=$4; shift 4
  local co=()
  [ -n "${ARM_ID[$arm]:-}" ] && co=($CORR --correct-out $RUN/corr_$arm --correct-arm-id ${ARM_ID[$arm]})
  MUJOCO_EGL_DEVICE_ID=$g CUDA_VISIBLE_DEVICES=$g nice -n 10 $PY $E/simple_bench.py $T --method direct $SETS --trace \
    --episodes $eps "${co[@]}" "$@" --out $RUN/rows_job/${arm}_${T}__$(echo $eps | tr ',' '_' | cut -c1-40).jsonl >> $RUN/logs/${arm}_$T.log 2>&1
  log "$arm $T $eps (GPU $g): exit $?"
}
spread() {  # lines "<arm> <task> <episodes> [options...]" on stdin, round robin over the slots
  local lines=() i
  mapfile -t lines
  for i in "${!SL[@]}"; do
    ( for ((k = i; k < ${#lines[@]}; k += ${#SL[@]})); do
        set -- ${lines[$k]}; job $1 $2 $3 ${SL[$i]} "${@:4}"
      done ) &
  done
  wait
}
merge() {  # merge <arm>: the job files into <arm>_<task>.jsonl, sorted by episode
  for T in $TASKS; do
    ls $RUN/rows_job/${1}_${T}__*.jsonl > /dev/null 2>&1 || continue
    python3 -c "
import json, sys
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
rows.sort(key=lambda r: (int(r['level']), int(r['index'])))
open(sys.argv[1], 'w').writelines(json.dumps(r) + '\n' for r in rows)" $RUN/rows/${1}_$T.jsonl $RUN/rows_job/${1}_${T}__*.jsonl
  done
  log "$1: $(cat $RUN/rows/${1}_*.jsonl 2>/dev/null | wc -l) rows"
}
chunks() {  # chunks <task> <episodes, comma list>: lines "<task> <three episodes>" (one job each)
  python3 -c "import sys; v = sys.argv[2].split(','); [print(sys.argv[1], ','.join(v[i:i + 3])) for i in range(0, len(v), 3)]" "$1" "$2"
}
run_arm() {  # run_arm <arm> [options...] over all four tasks, every episode
  local arm=$1; shift
  for T in $TASKS; do chunks $T $ALL | sed "s|^|$arm |; s|$| $*|"; done | spread
  merge $arm
}
log "start $STEP"
if [ $STEP = AF1 ] || [ $STEP = all ]; then run_arm AF1 $F1; fi
if [ $STEP = UF1 ] || [ $STEP = all ]; then run_arm UF1 $UOPT $F1; fi
if [ $STEP = AW12 ] || [ $STEP = all ]; then run_arm AW12 $W12; fi
if [ $STEP = UW12 ] || [ $STEP = all ]; then run_arm UW12 $UOPT $W12; fi
log "DONE $STEP"
