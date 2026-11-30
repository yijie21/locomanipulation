#!/usr/bin/env bash
# notebook: selfmodel_sonic_settlefirst_20261130 -- SONIC on SIMPLE's development episodes (TabletopGrasp 30-49 in
# outputs/simple_dev_vastgpu_20261127; BendPick 30-49 and XMovePick 30-39 in outputs/simple_dev2_vastgpu_20261128), from the
# working tree (no test episodes): the current SONIC timing F1 (--settle-v 0.05) with and without --settle-first 0.05
# (before the episode's first reach, wait as SONIC's data did before every command: 5 cm/s for 0.5 s, at most 6 s).
#   sf_dev.sh      arms UF1S UF1 AF1S AF1 on every episode (one job = task, arm, up to three episodes), then scmp_range.py
#                  on the U arms' records (D_S's in-range share and error at the label)
# U arms: the unified rule as SONIC's test ran it (R_D with D_S, --record-ref, --avoid with the tree's uns_check routes, --joint).
# AF1 / UF1 must reproduce the 2026-11-30 uns_check rows. Rows: $RUN/rows/<arm>_<task>.jsonl; progress $RUN/run.log.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
cd $W || exit 2
RUN=${SF_RUN:-$W/outputs/selfmodel_sonic_settlefirst_20261130/dev}
SD=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128
MODEL=$SD/train/models_D_s0/E3_ensemble_f1 TEMPLATE=$SD/data3/data/all.npz
DS=$SD/data3/data/all.npz,$SD/data3b/data/all.npz,$SD/train/data/mid_data3.npz,$SD/train/data/mid_data3b.npz
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
E=scripts/experiments/simple_eval_20261112
T1=$W/outputs/simple_dev_vastgpu_20261127 T2=$W/outputs/simple_dev2_vastgpu_20261128
declare -A TREE=([TabletopGraspMP]=$T1 [BendPickMP]=$T2 [XMovePickTeleop]=$T2)
declare -A CHUNKS=([TabletopGraspMP]="30,31,32 33,34,35 36,37,38 39,40,41 42,43,44 45,46,47 48,49"
                   [BendPickMP]="30,31,32 33,34,35 36,37,38 39,40,41 42,43,44 45,46,47 48,49"
                   [XMovePickTeleop]="30,31,32 33,34,35 36,37,38 39")
export REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src
export OMP_NUM_THREADS=1 MUJOCO_GL=egl SIMPLE_ROOT=$W/third_party/SIMPLE SIMPLE_LEVELS=0,1,2,3,4
export REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 REACHWM_WALKED0=1 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
export LML_G1_BACKEND=${LML_G1_BACKEND:-/workspace/third_party_downloads/g1_backend_25d262a}
SETS="--bench-set controller=sonic --bench-set sensor=rgbd"
F1="--settle-v 0.05"
SF="--settle-first 0.05 --settle-first-max-s 6"
declare -A UID_=([UF1]=10 [UF1S]=14)
ARMS=${SF_ARMS:-"UF1S UF1 AF1S AF1"}
N=${SLOTS:-10}
mkdir -p $RUN/rows $RUN/rows_job $RUN/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $RUN/run.log; }
cp $E/simple_bench.py scripts/experiments/selfmodel_unified_20261127/uni_settle.py $0 $RUN/logs/
log "start $(git log -1 --format=%h) + uncommitted (copies in logs/, simple_bench.py md5 $(md5sum < $E/simple_bench.py | cut -c1-8))"
job() {  # job <task> <arm> <episodes>
  local T=$1 arm=$2 eps=$3 opt="$F1"
  case $arm in *S) opt="$opt $SF";; esac
  case $arm in U*) opt="--correct $MODEL --correct-template $TEMPLATE --correct-out $RUN/corr_$arm --correct-arm-id ${UID_[$arm]}
    --correct-rule R --record-ref --avoid ${TREE[$T]}/uns_check/P/U/via --joint $opt";; esac
  # shellcheck disable=SC2086
  SIMPLE_EVAL_OUT=${TREE[$T]} nice -n 10 $PY $E/simple_bench.py $T --method direct $SETS --trace --episodes $eps $opt \
    --out $RUN/rows_job/${arm}_${T}__${eps//,/_}.jsonl >> $RUN/logs/${arm}_$T.log 2>&1
  log "$arm $T $eps: exit $?"
}
for arm in $ARMS; do
  for T in TabletopGraspMP BendPickMP XMovePickTeleop; do
    for c in ${CHUNKS[$T]}; do
      while [ "$(jobs -rp | wc -l)" -ge "$N" ]; do wait -n; done
      job $T $arm $c &
    done
  done
done
wait
for arm in $ARMS; do
  for T in TabletopGraspMP BendPickMP XMovePickTeleop; do
    python3 -c "
import json, sys
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
rows.sort(key=lambda r: (int(r['level']), int(r['index'])))
open(sys.argv[1], 'w').writelines(json.dumps(r) + '\n' for r in rows)" $RUN/rows/${arm}_$T.jsonl $RUN/rows_job/${arm}_${T}__*.jsonl
    log "$arm $T: $(wc -l < $RUN/rows/${arm}_$T.jsonl) rows"
  done
done
nice -n 10 $PY scripts/experiments/selfmodel_simplecmp_20261126/scmp_range.py --train $DS --models $SD/train/models_D_s0 \
  --out $RUN/range.json UF1=$RUN/corr_UF1 UF1S=$RUN/corr_UF1S > $RUN/range.log 2>&1
log "range exit $?"
log "DONE"
