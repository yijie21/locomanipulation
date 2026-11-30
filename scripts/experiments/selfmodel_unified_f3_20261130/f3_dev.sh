#!/usr/bin/env bash
# notebook: selfmodel_unified_f3_20261130 -- the F3 timing on BendPick's development episodes 30-49 (SIMPLE's unused
# hard-old / hard, the development tree outputs/simple_dev2_vastgpu_20261128), ScaleBFM, perception column, from the
# working tree (a development check: no frozen copy, no test episodes).
#   f3_dev.sh      the arms UF3 UF1 AF3 AF1 AF2C on every episode, one job (arm, up to three episodes) per slot
# F1   --settle-v 0.02 (the timing adopted on 2026-11-28, selfmodel_unified_f1_20261128)
# F2   F1 + --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2 (round 1's fast timing)
# F3   F2 + --pre-s 0 (no hold before a reach's command) --no-settle pregrasp (the entry follows the pregrasp's reference
#      end at once; the settle before the close stays)
# U*   the unified rule as the test ran it: R_D (--correct-rule R, model D), --record-ref, --avoid with the development
#      check's U routes (none for BendPick: every episode the straight R_D), --joint
# AF2C F2 on the direct arm: must reproduce the 2026-11-28 development AF rows (uni_check/rows/AF_BendPickMP.jsonl)
# Rows: $RUN/rows/<arm>_BendPickMP.jsonl; progress $RUN/run.log. SLOTS: parallel jobs (default 8, all on GPU 1).
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
cd $W || exit 2
DEVT=$W/outputs/simple_dev2_vastgpu_20261128
RUN=${F3_RUN:-$W/outputs/selfmodel_unified_f3_20261130/dev}
SD=$W/outputs/selfmodel_simpledata_vastgpu_20261127
MODEL=$SD/train/models_D_s0/E3_ensemble_f1 TEMPLATE=$SD/data3/data/all.npz
VIA=$DEVT/uni_check/P/U/via
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
E=scripts/experiments/simple_eval_20261112
T=BendPickMP
export REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src
export OMP_NUM_THREADS=1 MUJOCO_GL=egl SIMPLE_ROOT=$W/third_party/SIMPLE SIMPLE_EVAL_OUT=$DEVT SIMPLE_LEVELS=0,1,2,3,4
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
export LML_G1_BACKEND=${LML_G1_BACKEND:-/workspace/third_party_downloads/g1_backend_25d262a}
SETS="--bench-set controller=scalebfm --bench-set sensor=rgbd"
F1="--settle-v 0.02"
F2="--settle-v 0.02 --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2"
F3="$F2 --pre-s 0 --no-settle pregrasp"
U="--correct $MODEL --correct-template $TEMPLATE --correct-rule R --record-ref --avoid $VIA --joint"
declare -A OPT=(
  [UF3]="$U --correct-out $RUN/corr_UF3 --correct-arm-id 11 $F3"
  [UF1]="$U --correct-out $RUN/corr_UF1 --correct-arm-id 10 $F1"
  [AF3]="$F3" [AF1]="$F1" [AF2C]="$F2"
)
ARMS=${F3_ARMS:-"UF3 UF1 AF3 AF1 AF2C"}
N=${SLOTS:-8}
mkdir -p $RUN/rows $RUN/rows_job $RUN/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $RUN/run.log; }
[ -d $VIA ] || { log "FAIL: no $VIA"; exit 2; }
cp $E/simple_bench.py $0 $RUN/logs/
log "start $(git log -1 --format=%h) + uncommitted (simple_bench.py copy in logs/, md5 $(md5sum < $E/simple_bench.py | cut -c1-8))"
job() {  # job <arm> <episodes, comma list>
  local arm=$1 eps=$2
  # shellcheck disable=SC2086
  nice -n 10 $PY $E/simple_bench.py $T --method direct $SETS --trace --episodes $eps ${OPT[$arm]} \
    --out $RUN/rows_job/${arm}__${eps//,/_}.jsonl >> $RUN/logs/${arm}.log 2>&1
  log "$arm $eps: exit $?"
}
for arm in $ARMS; do
  for c in 30,31,32 33,34,35 36,37,38 39,40,41 42,43,44 45,46,47 48,49; do
    while [ "$(jobs -rp | wc -l)" -ge "$N" ]; do wait -n; done
    job $arm $c &
  done
done
wait
for arm in $ARMS; do
  python3 -c "
import json, sys
rows = [json.loads(l) for f in sys.argv[2:] for l in open(f)]
rows.sort(key=lambda r: (int(r['level']), int(r['index'])))
open(sys.argv[1], 'w').writelines(json.dumps(r) + '\n' for r in rows)" $RUN/rows/${arm}_$T.jsonl $RUN/rows_job/${arm}__*.jsonl
  log "$arm: $(wc -l < $RUN/rows/${arm}_$T.jsonl) rows"
done
log "DONE"
