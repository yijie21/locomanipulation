#!/usr/bin/env bash
# notebook: skip runner of selfmodel_rotcorr_20261201's SIMPLE part (the launch line carries the notebook id)
# SONIC on SIMPLE, F1 timing (--settle-v 0.05, selfmodel_unified_sonic_20261128's registered pair), three arms in one run:
#   AF1   the direct command
#   UF1   the self model as registered: R_D (--correct-rule R, palm) + the cuRobo route on the blocked episodes (--avoid --joint)
#   UQF1  UF1 with --correct-rot: the wrist attitude inverted with the position
# The routes are the ones selfmodel_unified_sonic_20261128 planned (its run/P/U/via; the development tree's uns_check/P/U/via),
# read only. Job / spread / merge / chunks are uns_run.sh's.
#   rc_simple.sh test   SIMPLE's four tasks, levels 0-2, episodes 0-29, from the frozen copy $O/asrun/repo (CODE_MD5 checked)
#   rc_simple.sh dev    XMovePick 30-39 and BendPick 30-49 of the development tree simple_dev2_vastgpu_20261128, working tree
# Slots: SLOTS (default ten processes on GPU 1). Progress: $RUN/run.log.
set -uo pipefail
MODE=$1
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/selfmodel_rotcorr_20261201
OLD=$W/outputs/selfmodel_unified_sonic_20261128
SD=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128
MODEL=$SD/train/models_D_s0/E3_ensemble_f1 TEMPLATE=$SD/data3/data/all.npz
S=$W/third_party/SIMPLE
FAST1=$(cat $OLD/FAST1)
case $MODE in
  test) R=$O/asrun/repo RUN=$O/simple_test EVAL_OUT=$W/outputs/simple_eval_20261112 LEVELS=0,1,2 VIA=$OLD/run/P/U/via
        TASKS="XMovePickTeleop XMoveBendPickTeleop BendPickMP TabletopGraspMP"
        (cd $R && md5sum -c --quiet ../CODE_MD5) || { echo "the frozen copy differs from its CODE_MD5"; exit 2; };;
  dev)  R=$W RUN=$O/simple_dev EVAL_OUT=$W/outputs/simple_dev2_vastgpu_20261128 LEVELS=0,1,2,3,4 VIA=$W/outputs/simple_dev2_vastgpu_20261128/uns_check/P/U/via
        TASKS="XMovePickTeleop BendPickMP";;
  *) echo "mode test or dev"; exit 2;;
esac
eps_of() {  # the task's episodes
  case "$MODE:$1" in
    dev:XMovePickTeleop) seq -s, 30 39;; dev:*) seq -s, 30 49;; *) seq -s, 0 29;;
  esac
}
read -ra SL <<< "${SLOTS:-1 1 1 1 1 1 1 1 1 1}"
cd $R || exit 2
PY=$R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
E=scripts/experiments/simple_eval_20261112
export REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src OMP_NUM_THREADS=1
export MUJOCO_GL=egl SIMPLE_ROOT=$S SIMPLE_EVAL_OUT=$EVAL_OUT SIMPLE_LEVELS=$LEVELS
export LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
export REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 REACHWM_WALKED0=1 NUMPY_MADVISE_HUGEPAGE=0
SETS="--bench-set controller=sonic --bench-set sensor=rgbd"
mkdir -p $RUN/rows $RUN/rows_job $RUN/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $RUN/run.log; }
CORR="--correct $MODEL --correct-template $TEMPLATE"
declare -A ARM_ID=([UF1]=10 [UQF1]=11)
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
log "start $MODE: $(cd $W && git log -1 --format=%h) + uncommitted; routes $VIA"
U="--correct-rule R --record-ref --avoid $VIA --joint"
for T in $TASKS; do
  e=$(eps_of $T)
  chunks $T $e | sed "s|^|AF1 |; s|$| $FAST1|"
  chunks $T $e | sed "s|^|UF1 |; s|$| $U $FAST1|"
  chunks $T $e | sed "s|^|UQF1 |; s|$| $U $FAST1 --correct-rot|"
done | spread
for arm in AF1 UF1 UQF1; do merge $arm; done
log "DONE $MODE"
