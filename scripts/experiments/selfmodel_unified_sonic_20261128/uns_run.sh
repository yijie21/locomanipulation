#!/usr/bin/env bash
# notebook: selfmodel_unified_sonic_20261128 -- selfmodel_unified_20261127's uni_run.sh for SONIC (2026-11-28): the same steps
# and helpers (selfmodel_unified_20261127/uni_*.py), --bench-set controller=sonic, the nets on the CPU (REACH_SONIC_NETS=allcpu,
# one thread), model D_S (selfmodel_simplesonicdata_vastgpu_20261128, in place) with its walked input set to 0
# (REACHWM_WALKED0=1), the planner's prep run MAIN = bench_unified_sonic_20261128/sonic; fast timing $O/FAST1 only.
# Revision 1 (2026-11-30, registered before the test): blocked only when a sphere penetrates the voxels by more than
# 2.5 cm (uni_block.py --margin -0.025); the development check found SONIC's straight references grazing the table by
# 0-2.3 cm on the obstacle-free tasks (BendPick 14 / 20, XMovePick 7 / 10 blocked at 0).
# From the frozen code copy $O/asrun/repo (checked against $O/asrun/CODE_MD5 before every step):
#   uni_run.sh <step>     steps, in this order (all: every step in turn):
#   A    the straight reach, the bench as it is (must equal the planner's prep run MAIN's A, episode by episode)
#   AL   A with --correct-rule dryR: D's prediction of A's commands recorded; the rows must equal A's
#   RD   R_D (--correct-rule R) with --record-ref: the straight pregrasp's planned reference, for the check
#   block  uni_block.py on RD's references -> $RUN/block/<task>.jsonl; blocked and routed episodes -> $RUN/blocked.txt
#   JL   J (MAIN's routes, --joint) with dryR on the blocked and routed episodes: D's prediction of the route's end
#   route  simplecmp's scmp_route.py shifts / plan2.py at scales 1, 2/3, 1/3 / pick -> $RUN/P/JD/via; U's via dir holds
#        JD's via files of the blocked episodes only ($RUN/P/U/via)
#   U    the unified rule: --correct-rule R --record-ref --avoid $RUN/P/U/via --joint (a blocked episode: JD's route, entry by R_D;
#        any other: no via file, so the straight R_D)
#   AF, UF   A and U with the fast timing ($O/FAST: --settle-v and the close/lift switches chosen on the development episodes)
# DEV=1: the same steps on TabletopGrasp's development episodes 30-49 from the working tree, into <dev tree>/uni_check
# (DEV_TASKS, DEV_EPS "<task>=<first>-<last> ...", DEV_RUN: other tasks' development episodes, uni_devprep.sh, 2026-11-28)
# (the entry's check that the blocked episodes are about A's failures, and a dry run of the whole chain; no threshold changes).
# Slots: SLOTS (default "1 1 1 1 1 1 1 1 1 1", ten processes on GPU 1), one (arm, task, episodes) job after another;
# nice 10, one thread, both EGL variables. Planner: PLAN_PAR (default 2) on PLAN_GPU (default 1). Progress: $RUN/run.log.
set -uo pipefail
STEP=$1
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/selfmodel_unified_sonic_20261128
R=$O/asrun/repo RUN=$O/run
MAIN=$W/outputs/simple_eval_20261112/bench_unified_sonic_20261128/sonic
SD=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128
MODEL=$SD/train/models_D_s0/E3_ensemble_f1 TEMPLATE=$SD/data3/data/all.npz
S=$W/third_party/SIMPLE SP=$S/.venv/bin/python
EVAL_OUT=$W/outputs/simple_eval_20261112 LEVELS=0,1,2
TASKS="XMovePickTeleop XMoveBendPickTeleop BendPickMP TabletopGraspMP"
ALL=$(seq -s, 0 29)
if [ "${DEV:-0}" = 1 ]; then  # the development check (entry: before the frozen copy and any test run): TabletopGrasp's
  # development episodes 30-49 (SIMPLE's unused hard-old / hard, the development tree), from the working tree
  EVAL_OUT=${DEV_TREE:-$W/outputs/simple_dev_vastgpu_20261127} LEVELS=0,1,2,3,4
  R=$W RUN=${DEV_RUN:-$EVAL_OUT/uni_check} MAIN=$EVAL_OUT/bench/sonic
  TASKS=${DEV_TASKS:-TabletopGraspMP} ALL=$(seq -s, 30 49)
fi
eps_of() {  # the task's episodes: ALL, or DEV_EPS's "<task>=<first>-<last>" for it (DEV mode: XMovePick has 30-39 only)
  local r
  r=$(tr ' ' '\n' <<< "${DEV_EPS:-}" | awk -F= -v t=$1 '$1 == t {print $2}')
  if [ -n "$r" ]; then seq -s, ${r%-*} ${r#*-}; else echo $ALL; fi
}
read -ra SL <<< "${SLOTS:-1 1 1 1 1 1 1 1 1 1}"
PLAN_PAR=${PLAN_PAR:-2} PLAN_GPU=${PLAN_GPU:-1}
cd $R || exit 2
PY=$R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
E=scripts/experiments/simple_eval_20261112 C=scripts/experiments/curobo_avoid_20261120
X=scripts/experiments/selfmodel_simplecmp_20261126 U=scripts/experiments/selfmodel_unified_20261127
export REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src OMP_NUM_THREADS=1
export MUJOCO_GL=egl SIMPLE_ROOT=$S SIMPLE_EVAL_OUT=$EVAL_OUT SIMPLE_LEVELS=$LEVELS
export LML_G1_BACKEND=${LML_G1_BACKEND:-/workspace/third_party_downloads/g1_backend_25d262a}  # robot_fk.xml (as sdv_formal.sh)
export REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 REACHWM_WALKED0=1 NUMPY_MADVISE_HUGEPAGE=0
SETS="--bench-set controller=sonic --bench-set sensor=rgbd"
BED=$($PY -m locomani.bench.simple $SETS) || exit 2; eval "$BED"; CL=$SIMPLE_EVAL_OUT/$BED_CLOUD
mkdir -p $RUN/rows $RUN/rows_job $RUN/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $RUN/run.log; }
[ "${DEV:-0}" = 1 ] || (cd $R && md5sum -c --quiet ../CODE_MD5) || { log "FAIL $STEP: the frozen copy differs from its CODE_MD5"; exit 2; }
CORR="--correct $MODEL --correct-template $TEMPLATE"
FAST=$(cat $O/FAST 2>/dev/null) FAST1=$(cat $O/FAST1 2>/dev/null)
declare -A ARM_ID=([AL]=1 [RD]=2 [JL]=4 [U]=8 [UF]=9 [UF1]=10)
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
  for T in $TASKS; do chunks $T $(eps_of $T) | sed "s|^|$arm |; s|$| $*|"; done | spread
  merge $arm
}
if [ $STEP = A ] || [ $STEP = all ]; then run_arm A; fi
if [ $STEP = AL ] || [ $STEP = all ]; then run_arm AL --correct-rule dryR; fi
if [ $STEP = RD ] || [ $STEP = all ]; then run_arm RD --correct-rule R --record-ref; fi
if [ $STEP = block ] || [ $STEP = all ]; then
  mkdir -p $RUN/block
  for T in $TASKS; do
    (cd $S && CUDA_VISIBLE_DEVICES=$PLAN_GPU nice -n 10 $SP -I $R/$U/uni_block.py $S $MAIN/step1 $MAIN/step2 $RUN/rows/RD_$T.jsonl --margin -0.025 \
      --task $T --cloud-dir $CL > $RUN/block/$T.jsonl 2> $RUN/logs/block_$T.log) || { log "FAIL block $T"; exit 2; }
  done
  python3 - $RUN/block $MAIN/via > $RUN/blocked.txt <<'PY'
import glob, json, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.jsonl"))):
    for l in open(f):
        r = json.loads(l)
        if r.get("blocked") and os.path.exists(os.path.join(sys.argv[2], "via_%s.npz" % r["name"])):
            print(r["task"], r["ep"], r["name"])
PY
  log "block: $(cat $RUN/block/*.jsonl | grep -c '"blocked": true') blocked, $(wc -l < $RUN/blocked.txt) of them routed"
fi
if [ $STEP = JL ] || [ $STEP = all ]; then
  for T in $TASKS; do
    eps=$(awk -v t=$T '$1 == t {print $2}' $RUN/blocked.txt | paste -sd,)
    [ -n "$eps" ] && chunks $T $eps | sed "s|^|JL |; s|$| --correct-rule dryR --avoid $MAIN/via --joint|"
  done | spread
  merge JL
fi
if [ $STEP = route ] || [ $STEP = all ]; then
  P=$RUN/P; mkdir -p $P
  $PY -I $X/scmp_route.py shifts $P $RUN/corr_JL $MAIN > $P/logs_shifts.txt 2>&1 || { log "FAIL shifts"; exit 2; }
  log "route: $(wc -l < $P/shifts.jsonl) episodes with D's shift"
  plan() {  # plan <scale dir> < lines "arm task ep act"
    CUDA_VISIBLE_DEVICES=$PLAN_GPU xargs -r -P $PLAN_PAR -L1 sh -c "cd $S && nice -n 10 $SP -I $R/$C/plan2.py $S $P/\$0/step1 $P/\$0/$1 \$2 --task \$1 --cloud-dir $CL --act \$3 --ik-seed 1531 2>/dev/null | grep '^{' > $P/\$0/$1/plan_row_\$1_\$2.json"
  }
  failed() {  # failed <scale dir> <arms>: the arms' episodes with no plan there
    python3 - "$P" "$1" "$2" <<'PY'
import json, os, sys
P, d = sys.argv[1], sys.argv[2]
for l in open(os.path.join(P, "shifts.jsonl")):
    x = json.loads(l)
    for arm in sys.argv[3].split():
        f = os.path.join(P, arm, d, "plan_row_%s_%d.json" % (x["task"], x["ep"]))
        ok = os.path.exists(f) and os.path.getsize(f) > 0 and bool(json.loads(open(f).read().splitlines()[0]).get("ok"))
        if not ok:
            print(arm, x["task"], x["ep"], x["act"])
PY
  }
  python3 -c "
import json
for l in open('$P/shifts.jsonl'):
    x = json.loads(l); print('JD', x['task'], x['ep'], x['act'])" | plan step2
  failed step2 JD > $P/retry_s2of3.txt; plan step2_s2of3 < $P/retry_s2of3.txt
  failed step2_s2of3 JD | grep -Fxf $P/retry_s2of3.txt > $P/retry_s1of3.txt; plan step2_s1of3 < $P/retry_s1of3.txt
  $PY -I $X/scmp_route.py pick $P $MAIN > $P/logs_pick.txt 2>&1 || { log "FAIL pick"; exit 2; }
  mkdir -p $P/U/via
  awk '{print $3}' $RUN/blocked.txt | while read -r n; do cp $P/JD/via/via_$n.npz $P/U/via/; done
  log "route: $(grep -c '"planned": true' $P/pick.jsonl) JD planned of $(grep -c '"arm": "JD"' $P/pick.jsonl); U via files $(ls $P/U/via | wc -l)"
fi
if [ $STEP = U ] || [ $STEP = all ]; then run_arm U --correct-rule R --record-ref --avoid $RUN/P/U/via --joint; fi
# the fast timing with the settle rule only ($O/FAST1: D_S's data rule, 5 cm/s), same run dir and U's routes; part of `all`
if [ $STEP = AF1 ] || [ $STEP = all ]; then [ -n "$FAST1" ] || { log "FAIL AF1: no $O/FAST1"; exit 2; }; run_arm AF1 $FAST1; fi
if [ $STEP = UF1 ] || [ $STEP = all ]; then [ -n "$FAST1" ] || { log "FAIL UF1: no $O/FAST1"; exit 2; }; run_arm UF1 --correct-rule R --record-ref --avoid $RUN/P/U/via --joint $FAST1; fi
log "DONE $STEP"
