#!/usr/bin/env bash
# notebook: skip one targeted-scene run (the experiments that call it: selfmodel_rotcorr_20261201, targeted_matchstart_20261201)
# sp_one.sh (ScaleBFM) and sp_one_sonic.sh (SONIC) of targeted_stancepick_20261130 in one script, plus two switches:
#   tg_one.sh <repo dir> <split dev|test> <controller scalebfm|sonic> <task PianoPress|ButtonPress|ShelfPick> <arm A|RDT|RDTQ>
#             <episodes> <out dir> <stand> <side_off> <start: jitter | walk | <rows.jsonl>>
#             [<first-command rows.jsonl>]   (optional, targeted_latefirst_20261201: TG_FIRST_CMD_FROM; needs a rows start)
#             [mass]   (optional 12th, dex1_mass_20261201: TG_DEX1_MASS_MATCH=1, the Dex1 hands at the Dex3's mass; give "" as the 11th)
#             [<switches>]   (optional 13th, piano_edge_lift_20261202 / piano_route_20261202: space-separated NAME=value switches of
#                             simple_bench.py, only names starting with TG_ or SB_FRONT_, e.g. "TG_PRE_CMD_DZ=0.012" or
#                             "TG_PRESS_FRONT=1 SB_FRONT_OUT=0.05"; give "" as the 11th and 12th)
# start: jitter    TG_START_AT_STANCE=1 TG_START_JITTER=0.06,8 (targeted_stance / targeted_stancepick's setting)
#        walk      no start switch: the robot walks to the stance (targeted_dex1_20261130's walk-in setting)
#        <rows>    TG_START_AT_STANCE=1 TG_START_POSE_FROM=<rows>: each episode starts at the true pelvis pose where that
#                  run's walk ended (targeted_matchstart_20261201)
# Arms: A direct; RDT the tool-point correction (rule R, --correct-point tip, arm id 3); RDTQ = RDT with --correct-rot
# (selfmodel_rotcorr_20261201: the wrist attitude inverted too, arm id 5).
# RDTX = RDT with the model recollected on the Dex1 body: ScaleBFM D2x (selfmodel_dex1data_20261201, D2's recipe, arm id 6);
#        SONIC D_Sx (selfmodel_sonicdex1data_20261201, D_S's recipe, arm id 7).
# One simulation process. Runs simple_bench.py from the given repo copy (cd there); every knob is set here, nothing inherited
# from the caller (env -i). Rows -> <out>/<task>_<arm>.jsonl ; correction records -> <out>/corr_<task>_<arm> ; scene files -> <out>/bench.
set -uo pipefail
R=$1 SPLIT=$2 CTRL=$3 TASK=$4 ARM=$5 EPS=$6 OUT=$7 STAND=$8 SIDE=$9 START=${10} FIRST=${11:-} MASS=${12:-} XSW=${13:-}
EPDIR=/workspace/code/locomanipulation-selfwm/outputs/targeted_20261130/episodes   # the episode files (md5s in targeted_dex1_20261130)
MODELS=/workspace/code/locomanipulation-selfwm/outputs
case $CTRL in
  scalebfm) MODEL=$MODELS/selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1   # D2
            TEMPLATE=$MODELS/selfmodel_simpledata_vastgpu_20261127/data3/data/all.npz
            ENVS="";;
  sonic)    MODEL=$MODELS/selfmodel_simplesonicdata_vastgpu_20261128/train/models_D_s0/E3_ensemble_f1   # D_S
            TEMPLATE=$MODELS/selfmodel_simplesonicdata_vastgpu_20261128/data3/data/all.npz
            ENVS="REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 REACHWM_WALKED0=1";;
  *) echo "bad controller"; exit 2;;
esac
case $SPLIT in dev|test) ;; *) echo "split must be dev or test"; exit 2;; esac
case "$TASK:$SPLIT" in
  PianoPress:dev) EP=$EPDIR/dev_PianoPress.jsonl;;      PianoPress:test) EP=$EPDIR/test_PianoPress.jsonl;;
  ButtonPress:dev) EP=$EPDIR/dev_ButtonPress.jsonl;;    ButtonPress:test) EP=$EPDIR/test_ButtonPress_dex1.jsonl;;
  ShelfPick:dev) EP=$EPDIR/dev_ShelfDex1.jsonl;;        ShelfPick:test) EP=$EPDIR/test_ShelfDex1.jsonl;;
  *) echo "bad task"; exit 2;;
esac
case $START in
  jitter) STARTS="TG_START_AT_STANCE=1 TG_START_JITTER=0.06,8";;
  walk) STARTS="";;
  *) [ -s "$START" ] || { echo "start rows $START missing"; exit 2; }; STARTS="TG_START_AT_STANCE=1 TG_START_POSE_FROM=$START";;
esac
if [ -n "$FIRST" ]; then   # the first command waits for the frame that run's first command went out at
  [ -s "$FIRST" ] || { echo "first-command rows $FIRST missing"; exit 2; }
  case $START in jitter|walk) echo "first-command rows need a rows start"; exit 2;; esac
  STARTS="$STARTS TG_FIRST_CMD_FROM=$FIRST"
fi
case $MASS in "") ;; mass) STARTS="$STARTS TG_DEX1_MASS_MATCH=1";; *) echo "12th argument: mass or nothing"; exit 2;; esac
for x in $XSW; do case $x in TG_*=*|SB_FRONT_*=*) STARTS="$STARTS $x";; *) echo "13th argument: TG_NAME=value or SB_FRONT_NAME=value switches"; exit 2;; esac; done
cd "$R" || exit 2
mkdir -p "$OUT/logs"
EXTRA="--stand $STAND --side-off $SIDE"
CORR=""; ENVC=""
case $ARM in
  A) ;;
  RDT|RDTQ|RDTX)
    ENVC="REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1"
    CORR="--correct $MODEL --correct-template $TEMPLATE --correct-rule R --correct-out $OUT/corr_${TASK}_${ARM} --correct-point tip"
    case $ARM in
      RDT) CORR="$CORR --correct-arm-id 3";;
      RDTQ) CORR="$CORR --correct-arm-id 5 --correct-rot";;
      RDTX) if [ $CTRL = scalebfm ]; then
              X=$MODELS/selfmodel_dex1data_20261201 XM=models_D2x_s0 XD=b1/data3 XI=6
            else
              X=$MODELS/selfmodel_sonicdex1data_20261201 XM=models_DSx_s0 XD=data3 XI=7
            fi
            CORR="--correct $X/train/$XM/E3_ensemble_f1 --correct-template $X/$XD/data/all.npz --correct-rule R"
            CORR="$CORR --correct-out $OUT/corr_${TASK}_${ARM} --correct-point tip --correct-arm-id $XI";;
    esac;;
  *) echo "bad arm"; exit 2;;
esac
# knobs as targeted_stancepick's sp_one.sh: TG_HAND dex1 (closed Dex1), TG_DEX1_DOWN the piano's hand axis below horizontal,
# TG_DEEP the press depth in travels, TG_HOLD_S the hold at the deepest point; the Dex3-only posture knobs pinned at their defaults.
env -i PATH="$PATH" HOME="$HOME" \
  TG_SPLIT=$SPLIT TG_EPFILE=$EP TG_BENCH_OUT=$OUT/bench TG_HAND=dex1 $STARTS TG_DEX1_DOWN=45 TG_DEEP=1.5 TG_HOLD_S=1.0 TG_TWIST_DEG=25 TG_ROLL_DEG=-5 TG_PITCH_DEG=0 \
  NUMPY_MADVISE_HUGEPAGE=0 REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 $ENVS PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 CUDA_VISIBLE_DEVICES=1 \
  SIMPLE_ROOT=$R/third_party/SIMPLE LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a $ENVC \
  nice -n 10 $R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python scripts/experiments/simple_eval_20261112/simple_bench.py $TASK --method direct \
  --bench-set controller=$CTRL --bench-set sensor=rgbd --episodes $EPS $EXTRA $CORR --out "$OUT/${TASK}_${ARM}.jsonl" >> "$OUT/logs/${TASK}_${ARM}.log" 2>&1
