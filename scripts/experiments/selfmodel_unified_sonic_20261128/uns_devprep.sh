#!/usr/bin/env bash
# notebook: selfmodel_unified_sonic_20261128 development prep: bench_via.sh A, plan, J with SONIC on one development tree
# uns_devprep.sh <tree> "<task first last> ..."  (tasks in turn)
set -uo pipefail
Dv=$1; W=/workspace/code/locomanipulation-selfwm; cd $W; E=scripts/experiments/simple_eval_20261112
export LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a NUMPY_MADVISE_HUGEPAGE=0 REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1
B=$Dv/bench/sonic; mkdir -p $B
echo "$2" | tr ';' '\n' | while read -r T F L; do
  for s in A plan J; do
    SIMPLE_EVAL_OUT=$Dv SIMPLE_LEVELS=0,1,2,3,4 BENCH_REPO=$W BENCH_GPU=1 BENCH_TASKS=$T BENCH_SET="sensor=rgbd" BENCH_PLAN_PAR=1 \
      nice -n 10 bash $E/bench_via.sh $B sonic none $s $F $L
    echo "[$(date -u +%FT%TZ)] $T $s exit $? via $(ls $B/via/via_${T}_* 2>/dev/null | wc -l)" >> $B/devprep.log
  done
done
echo "[$(date -u +%FT%TZ)] DONE" >> $B/devprep.log
