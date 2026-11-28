#!/usr/bin/env bash
# notebook: skip selfmodel_unified_20261127's development step -- the fast timing's choice on development episodes only
# (TabletopGrasp's unused "hard-old" and "hard" episodes, positions 30-49 of the development tree), before any test run:
#   uni_dev.sh            A (the timing as it is), AF1 (--settle-v 0.02), AF2 (AF1 and the close / lift switches)
# then the rule written in the entry beforehand: F2 if its 45 s successes are no more than 1 below F1's, else F1;
# the chosen options go to outputs/selfmodel_unified_20261127/FAST. Progress: <dev tree>/uni_dev/dev.log.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm; cd $W
E=scripts/experiments/simple_eval_20261112; PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
Dv=$W/outputs/simple_dev_vastgpu_20261127; D=$Dv/uni_dev; O=$W/outputs/selfmodel_unified_20261127
F1="--settle-v 0.02"
F2="--settle-v 0.02 --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2"
export SIMPLE_EVAL_OUT=$Dv SIMPLE_LEVELS=0,1,2,3,4 REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 PYTHONPATH=src OMP_NUM_THREADS=1
export MUJOCO_GL=egl SIMPLE_ROOT=$W/third_party/SIMPLE CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
SETS="--bench-set controller=scalebfm --bench-set sensor=rgbd"
mkdir -p $D/rows $D/logs $O
log() { echo "[$(date -u +%FT%TZ)] $*" >> $D/dev.log; }
cp $E/simple_bench.py scripts/experiments/selfmodel_unified_20261127/uni_settle.py $0 $D/logs/
log "start $(git log -1 --format=%h) + uncommitted (copies in logs/)"
run() {  # run <arm> <episodes> <options...>
  local arm=$1 eps=$2; shift 2
  nice -n 10 $PY $E/simple_bench.py TabletopGraspMP --method direct $SETS --trace --episodes $eps "$@" \
    --out $D/rows/${arm}__$eps.jsonl > $D/logs/${arm}_$eps.log 2>&1
  log "$arm $eps: exit $?"
}
for arm in A AF1 AF2; do
  case $arm in A) o="";; AF1) o=$F1;; AF2) o=$F2;; esac
  run $arm 30-39 $o & run $arm 40-49 $o &
  wait
  cat $D/rows/${arm}__*.jsonl > $D/rows/$arm.jsonl
done
python3 - $D/rows "$F1" "$F2" $O/FAST <<'PY' | tee -a $D/dev.log
import json, statistics, sys
d, f1, f2, fast = sys.argv[1:]
res = {}
for arm in ("A", "AF1", "AF2"):
    rows = [json.loads(l) for l in open(f"{d}/{arm}.jsonl")]
    ok45 = sum(bool(r.get("success_45")) for r in rows)
    off = sum(bool(r.get("success_official")) for r in rows)
    ts = [r["t_success"] for r in rows if r.get("success_45") and r.get("t_success") is not None]
    res[arm] = ok45
    print(f"{arm}: 45 s {ok45} / {len(rows)}, official {off} / {len(rows)}, success time median {statistics.median(ts) if ts else float('nan'):.2f} s")
pick = f2 if res["AF2"] >= res["AF1"] - 1 else f1
open(fast, "w").write(pick + "\n")
print(f"rule: AF2 {res['AF2']} vs AF1 {res['AF1']} -> FAST = {pick!r}")
PY
log "done"
