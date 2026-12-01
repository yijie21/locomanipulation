#!/usr/bin/env bash
# notebook: skip targeted_stance_20261130 SONIC Dex1 runs starting at the stance (TG_START_AT_STANCE=1 TG_START_JITTER=0.06,8 pinned; dev check / frozen-copy test run)
# SONIC copy of tg_test_dex1.sh (2026-11-30): --bench-set controller=sonic (nets on the CPU), model D_S with REACHWM_WALKED0=1, arm servo added (true-palm servo reference).
#   tg_test_dex1.sh <frozen repo dir> <split dev|test> <task PianoPress|ButtonPress|ShelfPick> <arm A|RD|RDT|servo> <episodes 0-29|0,5> <out dir>
# One simulation process. Runs simple_bench.py from the given repo copy (cd there); every knob is set here, nothing inherited from the caller (env -i).
# Rows -> <out>/<task>_<arm>.jsonl ; correction records (RD, RDT) -> <out>/corr_<task>_<arm> ; scene files -> <out>/bench.
# Arms: A direct; RD the palm correction (rule R, model D2, arm id 2); RDT the tool-point correction (--correct-point tip: the closed tips / the jaw centre, id 3).
set -uo pipefail
R=$1 SPLIT=$2 TASK=$3 ARM=$4 EPS=$5 OUT=$6
EPDIR=/workspace/code/locomanipulation-selfwm/outputs/targeted_20261130/episodes   # the episode files (absolute; md5s in the pre-registration)
MODELS=/workspace/code/locomanipulation-selfwm/outputs
D2=$MODELS/selfmodel_simplesonicdata_vastgpu_20261128/train/models_D_s0/E3_ensemble_f1   # D_S
TEMPLATE=$MODELS/selfmodel_simplesonicdata_vastgpu_20261128/data3/data/all.npz
case $SPLIT in dev|test) ;; *) echo "split must be dev or test"; exit 2;; esac
case "$TASK:$SPLIT" in
  PianoPress:dev) EP=$EPDIR/dev_PianoPress.jsonl;;      PianoPress:test) EP=$EPDIR/test_PianoPress.jsonl;;
  ButtonPress:dev) EP=$EPDIR/dev_ButtonPress.jsonl;;    ButtonPress:test) EP=$EPDIR/test_ButtonPress_dex1.jsonl;;
  ShelfPick:dev) EP=$EPDIR/dev_ShelfDex1.jsonl;;        ShelfPick:test) EP=$EPDIR/test_ShelfDex1.jsonl;;
  *) echo "bad task"; exit 2;;
esac
case $ARM in A|RD|RDT|servo) ;; *) echo "bad arm"; exit 2;; esac
cd "$R" || exit 2
mkdir -p "$OUT/logs"
EXTRA=""
case $TASK in PianoPress) EXTRA="--stand 0.28 --side-off -0.05";; esac   # the piano's stance, 2026-11-30: 0.28 for the start-at-stance runs (0.25 was tuned on walk-in runs, where ScaleBFM stopped ~3 cm short); buttons and shelf: simple_bench's defaults (0.30, -0.20)
CORR=""; ENVC=""
METHOD=direct; [ "$ARM" = servo ] && METHOD=servo
if [ "$ARM" = RD ] || [ "$ARM" = RDT ]; then
  ENVC="REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1"
  CORR="--correct $D2 --correct-template $TEMPLATE --correct-rule R --correct-out $OUT/corr_${TASK}_${ARM} --correct-arm-id $([ $ARM = RD ] && echo 2 || echo 3)"
  [ "$ARM" = RDT ] && CORR="$CORR --correct-point tip"
fi
# knobs: TG_HAND dex1 (closed Dex1; tg_scene.robot_spec); TG_DEX1_DOWN the piano's hand axis below horizontal (buttons: horizontal, unused); TG_DEEP the press depth in
# travels below the surface (1.5 = the design); TG_HOLD_S the hold at the deepest point (s); TG_SHELF_HAND_TOP unset (the Dex1 shelf grasp is analytic: not read);
# the Dex3-only posture knobs are pinned at their defaults (no effect with dex1).
env -i PATH="$PATH" HOME="$HOME" \
  TG_SPLIT=$SPLIT TG_EPFILE=$EP TG_BENCH_OUT=$OUT/bench TG_HAND=dex1 TG_START_AT_STANCE=1 TG_START_JITTER=0.06,8 TG_DEX1_DOWN=45 TG_DEEP=1.5 TG_HOLD_S=1.0 TG_TWIST_DEG=25 TG_ROLL_DEG=-5 TG_PITCH_DEG=0 \
  NUMPY_MADVISE_HUGEPAGE=0 REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 REACHWM_WALKED0=1 PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 CUDA_VISIBLE_DEVICES=1 \
  SIMPLE_ROOT=$R/third_party/SIMPLE LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a $ENVC \
  nice -n 10 $R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python scripts/experiments/simple_eval_20261112/simple_bench.py $TASK --method $METHOD \
  --bench-set controller=sonic --bench-set sensor=rgbd --episodes $EPS $EXTRA $CORR --film "$OUT/film" --out "$OUT/${TASK}_${ARM}.jsonl" >> "$OUT/logs/${TASK}_${ARM}.log" 2>&1
