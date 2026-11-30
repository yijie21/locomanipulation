#!/usr/bin/env bash
# notebook: selfmodel_sonic_noisefloor_20261130 -- how much SONIC's (and, for reference, ScaleBFM's) first reach lands
# apart when the same command is sent again from the same settled start, with only a tiny difference: on SIMPLE's development
# episodes BendPick 30-39 and XMovePick 30-39 (tree outputs/simple_dev2_vastgpu_20261128), the direct command, from the
# working tree (no test episodes). Every episode: walk, settle (the controller's data rule: SONIC 5 cm/s, ScaleBFM 2 cm/s,
# at most 6 s), the first reach, its settle, stop (--stop-after-first).
#   J  ten runs, the first reach's goal moved by a random offset in a 1 mm ball (--first-jitter-mm 1 --first-jitter-seed 0..9)
#   D  ten runs, held 0, 0.02, ..., 0.18 s longer at rest before the command (--first-delay-s): the micro-state differs
# Rows: $RUN/rows/<ctl>_<J|D><k>_<task>.jsonl; progress $RUN/run.log. SLOTS: default 10, GPU 1.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
cd $W || exit 2
RUN=${NF_RUN:-$W/outputs/selfmodel_sonic_noisefloor_20261130/dev}
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
E=scripts/experiments/simple_eval_20261112
TREE=$W/outputs/simple_dev2_vastgpu_20261128
export REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src
export OMP_NUM_THREADS=1 MUJOCO_GL=egl SIMPLE_ROOT=$W/third_party/SIMPLE SIMPLE_LEVELS=0,1,2,3,4 SIMPLE_EVAL_OUT=$TREE
export NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
export LML_G1_BACKEND=${LML_G1_BACKEND:-/workspace/third_party_downloads/g1_backend_25d262a}
N=${SLOTS:-10}
mkdir -p $RUN/rows $RUN/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $RUN/run.log; }
cp $E/simple_bench.py scripts/experiments/selfmodel_unified_20261127/uni_settle.py $0 $RUN/logs/
log "start $(git log -1 --format=%h) + uncommitted (copies in logs/, simple_bench.py md5 $(md5sum < $E/simple_bench.py | cut -c1-8))"
job() {  # job <ctl> <J|D> <k> <task>
  local ctl=$1 p=$2 k=$3 T=$4 v x env=()
  if [ $ctl = sonic ]; then v=0.05; env=(REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1); else v=0.02; fi
  if [ $p = J ]; then x="--first-jitter-mm 1 --first-jitter-seed $k"; else x="--first-delay-s $(python3 -c "print(round($k * 0.02, 2))")"; fi
  # shellcheck disable=SC2086
  env "${env[@]}" nice -n 10 $PY $E/simple_bench.py $T --method direct --bench-set controller=$ctl --bench-set sensor=rgbd --trace \
    --episodes $(seq -s, 30 39) --settle-v $v --settle-first $v --settle-first-max-s 6 --stop-after-first $x \
    --out $RUN/rows/${ctl}_${p}${k}_$T.jsonl >> $RUN/logs/${ctl}_${p}${k}_$T.log 2>&1
  log "$ctl $p$k $T: exit $?"
}
for ctl in sonic scalebfm; do
  for p in J D; do
    for k in 0 1 2 3 4 5 6 7 8 9; do
      for T in BendPickMP XMovePickTeleop; do
        while [ "$(jobs -rp | wc -l)" -ge "$N" ]; do wait -n; done
        job $ctl $p $k $T &
      done
    done
  done
done
wait
log "DONE"
