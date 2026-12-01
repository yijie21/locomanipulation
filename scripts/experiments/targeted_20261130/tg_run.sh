#!/usr/bin/env bash
# notebook: skip targeted_20261130 development bring-up (no conclusions)
#   tg_run.sh <task> <arm A|RD> <episodes e.g. 0-29|0,1> [tag]   (env TG_SPLIT=dev default; TG_LANES not used: one process a call)
# ScaleBFM, perfect look, direct (A) or --correct rule R with model D2 (RD, correct-arm-id 2). Rows -> outputs/targeted_20261130/dev/<tag>/<task>_<arm>.jsonl
# (the correction's record in dev/<tag>/corr_RD). GPU 1 only, nice 10, one thread. Dev only: TG_SPLIT=test is refused here.
set -uo pipefail
TASK=$1 ARM=$2 EPS=$3 TAG=${4:-main}
W=/workspace/code/locomanipulation-selfwm; cd $W || exit 2
[ "${TG_SPLIT:-dev}" = dev ] || { echo "refusing: the test split is never run before its pre-registration"; exit 2; }
O=$W/outputs/targeted_20261130/dev/$TAG; mkdir -p $O/logs
export TG_SPLIT=dev NUMPY_MADVISE_HUGEPAGE=0 REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl \
  MUJOCO_EGL_DEVICE_ID=1 CUDA_VISIBLE_DEVICES=1 SIMPLE_ROOT=$W/third_party/SIMPLE LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
[ "$TASK" = PianoPress ] && TG_EXTRA=${TG_EXTRA---stand 0.25 --side-off -0.05}  # round 2: the piano's stance (centred on the key, closer); other tasks unchanged
[ "$TASK" = ShelfPick ] && export TG_SHELF_HAND_TOP=${TG_SHELF_HAND_TOP-0.05}  # round 3: grasps whose hand fits under the cell opening
CORR=""
if [ "$ARM" = RD ] || [ "$ARM" = RDT ]; then
  export REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1
  CORR="--correct $W/outputs/selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1 --correct-template $W/outputs/selfmodel_simpledata_vastgpu_20261127/data3/data/all.npz --correct-rule R --correct-out $O/corr_$ARM --correct-arm-id $([ $ARM = RD ] && echo 2 || echo 3)"
  [ "$ARM" = RDT ] && CORR="$CORR --correct-point tip"
fi
nice -n 10 $PY scripts/experiments/simple_eval_20261112/simple_bench.py $TASK --method ${TG_METHOD:-direct} --bench-set controller=scalebfm --bench-set sensor=rgbd \
  --episodes $EPS ${TG_EXTRA:-} $CORR --out $O/${TASK}_${ARM}.jsonl >> $O/logs/${TASK}_${ARM}.log 2>&1
