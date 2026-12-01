#!/usr/bin/env bash
# notebook: skip selfbench route port, development smoke (no conclusions)
# selfbench_route_20261128: the unified reach (block check + cuRobo detour) on SelfBench's 60 DEVELOPMENT episodes, ScaleBFM,
# perfect look (cloud_truth), model D2, J_D shift NOT used (plain planned route, entry by R_D).
#   sb_route.sh <step>      steps in order:
#   rd      RD2r: the RD2 arm again with --record-ref (front + pregrasp references) and --film (the state at the front's start)
#   obst    step 1: the first look's depth -> obstacle voxels            -> $RD/step1
#   prep    step 2a: the state at the front's start + the pregrasp goal  -> $RD/step2
#   block   the block check on RD2r's references (front, then pregrasp)  -> $RD/block.jsonl, $RD/blocked.txt
#   plan    step 2b: cuRobo at 3 cm activation, the failures again at 2 cm -> $RD/step2/plan_*.npz, $RD/try_act02, $RD/plan_rows*.jsonl
#   via     step 2c: via2.py (1 cm)                                       -> $RD/via
#   u       the U arm: all 60 episodes, --avoid $RD/via --joint (a routed episode: no front reach, the joint route, entry by R_D)
#   eval    the table (sb_route_eval.py)
# env: SUF (suffix of the plan/via/u outputs, e.g. _w) and PLAN_FLAGS (e.g. --free-waist: the variant with the waist planned too); PLAN_PAR (planner processes at a time, default 1), LANES (bench processes, default 1). GPU 1, nice 10. Log: $RD/route.log
set -uo pipefail
STEP=$1
W=/workspace/code/locomanipulation-selfwm
RD=$W/outputs/selfbench_20261127/route_dev
BD=$W/outputs/selfbench_20261127/bench_dev
R=$W/scripts/experiments/selfbench_route_20261128 C=$W/scripts/experiments/curobo_avoid_20261120 U=$W/scripts/experiments/selfmodel_unified_20261127
S=$W/third_party/SIMPLE SP=$S/.venv/bin/python PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
export NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=1 LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
cd $W; mkdir -p $RD
log() { echo "[$(date -u +%FT%TZ)] $*" >> $RD/route.log; }
CORR="--correct $W/outputs/selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1 --correct-template $W/outputs/selfmodel_simpledata_vastgpu_20261127/data3/data/all.npz --correct-rule R --correct-arm-id 2"
bench() {  # bench <tag> [options]: sb_dev.sh on route_dev (its own scene/, rows/, logs/; cloud_truth is a link)
  local tag=$1; shift
  REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 SB_BENCH_OUT=$RD SB_FIRST=${SB_FIRST:-0} SB_LAST=${SB_LAST:-59} \
    bash $W/scripts/experiments/selfbench_20261127/sb_dev.sh $tag ${LANES:-1} --method direct $CORR --correct-out $RD/corr_$tag "$@"
}
[ $STEP = rd ] && { bench RD2r --record-ref --film $RD/films_RD2r; log "rd done"; }
if [ $STEP = obst ]; then
  nice -n 10 $PY -I $R/sb_obstacles.py $BD/look_isaac $RD/cloud_truth $RD/rows/RD2r.jsonl $RD/step1 > $RD/step1_rows.jsonl; log "obst: $(ls $RD/step1 | wc -l) files"
fi
if [ $STEP = prep ]; then
  PYTHONPATH=src nice -n 10 $PY -I $R/sb_prep_route.py $RD/films_RD2r $RD/rows/RD2r.jsonl $RD/scene $RD/step2 > $RD/prep.log 2>&1; log "prep: $(ls $RD/step2 | wc -l) files"
fi
if [ $STEP = block ]; then
  (cd $S && nice -n 10 $SP -I $U/uni_block.py $S $RD/step1 $RD/step2 $RD/rows/RD2r.jsonl --task SelfBench --cloud-dir $RD/cloud_truth --stages front,pregrasp \
     > $RD/block.jsonl 2> $RD/block.log)
  python3 -c "
import json
for l in open('$RD/block.jsonl'):
    r = json.loads(l)
    if r.get('blocked'): print(r['name'])" > $RD/blocked.txt
  log "block: $(grep -c '\"blocked\": true' $RD/block.jsonl) blocked of $(wc -l < $RD/block.jsonl)"
fi
SUF=${SUF:-} PLAN_FLAGS=${PLAN_FLAGS:-}
plan1() {  # plan1 <step2 dir> <act> < names: one plan2.py per name, PLAN_PAR at a time
  xargs -r -P ${PLAN_PAR:-1} -I@ sh -c "cd $S && nice -n 10 $SP -I $C/plan2.py $S $RD/step1 $1 0 --task SelfBench --name @ --cloud-dir $RD/cloud_truth --act $2 --diag $PLAN_FLAGS 2>/dev/null | grep '^{'"
}
if [ $STEP = plan ]; then
  mkdir -p $RD/step2$SUF $RD/try_act02$SUF
  [ -z "$SUF" ] || ln -sf $RD/step2/prep_*.npz $RD/step2$SUF/
  plan1 $RD/step2$SUF 0.03 < $RD/blocked.txt > $RD/plan_rows$SUF.jsonl
  ln -sf $RD/step2/prep_*.npz $RD/try_act02$SUF/
  python3 -c "
import json
for l in open('$RD/plan_rows$SUF.jsonl'):
    r = json.loads(l)
    if 'skip' not in r and not r['ok']: print(r['name'])" > $RD/retry02$SUF.txt
  plan1 $RD/try_act02$SUF 0.02 < $RD/retry02$SUF.txt > $RD/plan_rows_act02$SUF.jsonl
  log "plan$SUF: $(grep -c '"ok": true' $RD/plan_rows$SUF.jsonl) planned at 3 cm, $(grep -c '"ok": true' $RD/plan_rows_act02$SUF.jsonl) more at 2 cm of $(wc -l < $RD/blocked.txt) blocked"
fi
if [ $STEP = via ]; then
  $PY -I $C/via2.py $RD/via$SUF 0.01 $RD/step2$SUF $RD/try_act02$SUF > $RD/via$SUF.log 2>&1; log "via$SUF: $(ls $RD/via$SUF | wc -l) files"
fi
[ $STEP = u ] && { bench U$SUF --avoid $RD/via$SUF --joint; log "u$SUF done"; }
[ $STEP = eval ] && python3 $R/sb_route_eval.py $RD
exit 0
