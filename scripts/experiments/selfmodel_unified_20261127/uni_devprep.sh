#!/usr/bin/env bash
# notebook: skip selfmodel_unified_20261127's development inputs for one more task (2026-11-28): the same recipe the
# TabletopGrasp development episodes were built with on 2026-11-27, on the task's episodes SIMPLE's evaluation leaves unused.
#   uni_devprep.sh <task> <level-3 source> <level-4 source> <first> <last>
#   e.g. uni_devprep.sh BendPickMP hard-old hard 30 49;  uni_devprep.sh XMovePickTeleop hard hard 30 39
# (XMovePick has one unused level: it is linked as both 3 and 4 so that the episode lister finds every level, and only
#  positions 30-39 are used.) Development tree: outputs/simple_dev_vastgpu_20261127 (target clouds, GraspGen-X grasps,
# table edge, whole-frame clouds, then bench_via.sh's A and planner prep into bench/scalebfm). Logs: <tree>/logs/<task>_*.log.
# DEV_TREE: another development tree (2026-11-28: BendPick and XMovePick in outputs/simple_dev2_vastgpu_20261128).
set -uo pipefail
T=$1 L3=$2 L4=$3 FIRST=$4 LAST=$5
W=/workspace/code/locomanipulation-selfwm; cd $W
E=scripts/experiments/simple_eval_20261112; PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
G=/workspace/code/locomanipulation/third_party/GraspGenX; Dv=${DEV_TREE:-$W/outputs/simple_dev_vastgpu_20261127}
SRC=$(ls -d $W/outputs/simple_eval_20261112/x/$T/*/ | head -1); SRC=${SRC%/}; X=$Dv/x/$T/$(basename $SRC)
mkdir -p $X $Dv/logs
# the objects' textured looks the replica draws (episodes.build reads <tree>/visual): without them the head camera sees grey
# pieces, and SAM 3 cannot find a named target (2026-11-28: BendPick, XMovePick all "no target seen")
ln -sfn $W/outputs/simple_eval_20261112/visual $Dv/visual
for l in 0 1 2; do ln -sfn $SRC/dr-level-$l $X/dr-level-$l; done
ln -sfn $SRC/dr-level-$L3 $X/dr-level-3; ln -sfn $SRC/dr-level-$L4 $X/dr-level-4
export SIMPLE_EVAL_OUT=$Dv SIMPLE_LEVELS=0,1,2,3,4 PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
export LML_G1_BACKEND=${LML_G1_BACKEND:-/workspace/third_party_downloads/g1_backend_25d262a}
ONLY=$(seq $FIRST $LAST | tr '\n' ' ')
say() { echo "[$(date -u +%FT%TZ)] $T: $*"; }
BFM_ROOT=true nice -n 10 $PY $E/blind.py look $T --only $ONLY > $Dv/logs/${T}_look.log 2>&1
say "look exit $? $(ls $Dv/cloud_blind/${T}_* 2>/dev/null | grep -vc grasp_) clouds"
N=$(ls $Dv/cloud_blind/${T}_* 2>/dev/null | grep -vc grasp_)
[ "$N" -gt 0 ] || { say "STOP: no target cloud (see ${T}_look.log)"; exit 3; }
nice -n 10 $G/.venv/bin/python $E/grasps_graspgen.py $Dv/cloud_blind --assets-dir $G/ext/gripper_descriptions/gripper_descriptions/assets \
  > $Dv/logs/${T}_grasps.log 2>&1
say "grasps exit $? $(ls $Dv/cloud_blind/grasp_${T}_* 2>/dev/null | wc -l) files"
BFM_ROOT=true nice -n 10 $PY $E/blind.py run $T --only $ONLY --out $Dv/blind_f1_$T.json > $Dv/logs/${T}_blind_run.log 2>&1
say "table edge exit $?"
BFM_ROOT=odo nice -n 10 $PY $E/look_frame.py $T --only $ONLY > $Dv/logs/${T}_look_frame.log 2>&1
say "look_frame exit $? $(ls $Dv/look_dump_blind/${T}_* 2>/dev/null | wc -l) dumps"
B=$Dv/bench/scalebfm
for s in A plan; do
  SIMPLE_EVAL_OUT=$Dv SIMPLE_LEVELS=0,1,2,3,4 BENCH_REPO=$W BENCH_GPU=1 BENCH_TASKS=$T BENCH_SET="sensor=rgbd" BENCH_PLAN_PAR=2 \
    bash $E/bench_via.sh $B scalebfm none $s $FIRST $LAST
  say "bench_via $s exit $?"
done
tail -8 $B/pipeline.log
say "via files $(ls $B/via/via_${T}_* 2>/dev/null | wc -l)"
