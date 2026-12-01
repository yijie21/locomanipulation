#!/usr/bin/env bash
# notebook: skip selfbench_20261127's runs: the 60 dev episodes by default (settings are tuned there, never on test)
#   sb_dev.sh <tag> <lanes> [simple_bench options...]      e.g. sb_dev.sh A_c15 4 --method direct   (env SB_STAND_CLEAR etc.)
# -> <bench out>/rows/<tag>.jsonl (+ logs/<tag>_*.log), episodes in chunks of 3 over <lanes> processes
# Test (2026-11-28): SB_EPISODES=<test.jsonl> SB_BENCH_OUT=<bench_test> SB_LAST=119 SB_REPO=<frozen copy repo, checked against
# its ../CODE_MD5 before the run>
set -uo pipefail
TAG=$1 LANES=$2; shift 2
W=/workspace/code/locomanipulation-selfwm
R=${SB_REPO:-$W}; cd $R || exit 2
if [ -n "${SB_REPO:-}" ]; then (cd $R && md5sum -c --quiet ../CODE_MD5) || { echo "FAIL: $R differs from its CODE_MD5"; exit 2; }; fi
O=${SB_BENCH_OUT:-$W/outputs/selfbench_20261127/bench_dev}; mkdir -p $O/rows_job $O/rows $O/logs
export SB_BENCH_OUT=$O SB_EPISODES=${SB_EPISODES:-$W/outputs/selfbench_20261127/episodes/dev.jsonl}
export NUMPY_MADVISE_HUGEPAGE=0 REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl \
  MUJOCO_EGL_DEVICE_ID=1 CUDA_VISIBLE_DEVICES=1 SIMPLE_ROOT=$W/third_party/SIMPLE LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
PY=$R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
rm -f $O/rows_job/${TAG}__*.jsonl
R0=${SB_FIRST:-0} R1=${SB_LAST:-59}  # the episode positions (default all 60)
chunks=(); for i in $(seq $R0 3 $R1); do chunks+=("$(seq -s, $i $((i + 2 > R1 ? R1 : i + 2)))"); done
for l in $(seq 0 $((LANES - 1))); do
  ( for ((k = l; k < ${#chunks[@]}; k += LANES)); do
      e=${chunks[$k]}
      nice -n 10 $PY scripts/experiments/simple_eval_20261112/simple_bench.py SelfBench --bench-set controller=scalebfm \
        --bench-set sensor=rgbd --trace --episodes $e "$@" --out $O/rows_job/${TAG}__$(echo $e | tr , _).jsonl >> $O/logs/${TAG}_$l.log 2>&1
    done ) &
done
wait
cat $O/rows_job/${TAG}__*.jsonl > $O/rows/$TAG.jsonl
echo "$TAG: $(wc -l < $O/rows/$TAG.jsonl) rows"
