#!/usr/bin/env bash
# notebook: selfmodel_unified_sonic_20261128 test run, from the frozen copy (registered a2111727; revision 1 and freeze committed before)
#   1. the planner's prep run MAIN (bench_via.sh sonic: A, plan) on the test episodes (four tasks, levels 0-2, 0-29)
#   2. uns_run.sh all (A, AL, RD, block --margin -0.025, JL, route, U, AF1, UF1)
#   3. scmp_range.py (D_S's in-range share per arm, walked input 0 as in inference), uni_eval.py --fast 1
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm; O=$W/outputs/selfmodel_unified_sonic_20261128; R=$O/asrun/repo
M=$W/outputs/simple_eval_20261112/bench_unified_sonic_20261128/sonic; SD=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128
log() { echo "[$(date -u +%FT%TZ)] $*" >> $O/test.log; }
(cd $R && md5sum -c --quiet ../CODE_MD5) || { log "FAIL frozen copy"; exit 2; }
export NUMPY_MADVISE_HUGEPAGE=0 LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1
log "start"
for s in A plan; do
  BENCH_REPO=$R BENCH_GPU=1 BENCH_SET="sensor=rgbd" BENCH_PLAN_PAR=2 nice -n 10 bash $R/scripts/experiments/simple_eval_20261112/bench_via.sh $M sonic none $s 0 29
  log "MAIN $s exit $?"
done
SLOTS="1 1 1 1 1 1 1 1 1 1" bash $R/scripts/experiments/selfmodel_unified_sonic_20261128/uns_run.sh all; log "uns_run exit $?"
cd $R
DS=$SD/data3/data/all.npz,$SD/data3b/data/all.npz,$SD/train/data/mid_data3.npz,$SD/train/data/mid_data3b.npz
REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 REACHWM_WALKED0=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 nice -n 10 \
  $R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python scripts/experiments/selfmodel_simplecmp_20261126/scmp_range.py --train $DS \
  --models $SD/train/models_D_s0 --out $O/run/range.json RD=$O/run/corr_RD U=$O/run/corr_U UF1=$O/run/corr_UF1 > $O/run/range.log 2>&1; log "range exit $?"
python3 scripts/experiments/selfmodel_unified_20261127/uni_eval.py --run $O/run --main $M --range $O/run/range.json --fast 1 --json $O/run/eval.json > $O/run/eval.txt 2>&1; log "eval exit $?"
log "done"
