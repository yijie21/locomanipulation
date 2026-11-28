#!/usr/bin/env bash
# notebook: selfmodel_simplesonicdata_vastgpu_20261128
# SONIC (2026-11-28): after ssv_collect.sh finish, 11-26's ssd_train phases on vastgpu (mid files --backend sonic), from the
# ScaleBFM collection's frozen copy (CODE_MD5), GPU 1 only, no task-walk check (in-place data), no diagnostic fracs:
#   checks   data3 and data3b "CHECK PASSED" and "SIMPLE CHECK PASSED"; the task-walk twist criterion (>= 80 %)
#   mid      train3b's frozen t3b_mid.py (for the check) and sd_mid.py (k0 = 3), REACHWM_FDVEL off; sd_mid_check.py; sd_split_check.py
#   train    t3b_train.py E3_ensemble, D's spec (data3, data3b, the two mid files), seed 0, frac 1.0 and 0.3 (registered),
#            then frac 0.6 and 0.1 (diagnostic only, user 2026-11-27: the learning curve), REACHWM_GOAL_REF/APPROACH/QFIX/FDVEL=1
#   eval 1   sd_eval.py (every held-out split) -> train/eval1.{txt,json}
#   diag     sdv_diag.py (fit against the training resets, by reach, the learning curve) -> train/diag.{txt,json}
# Progress: train/run.log and train/STATUS; any failure stops the run ("FAIL ...").
set -uo pipefail
B1=/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata_vastgpu_20261127
B=/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simplesonicdata_vastgpu_20261128
A=$B1/asrun/repo OUT=$B/train G=1
cd $A || exit 2
export LOCO_REPO=$A SX_REPO=$A OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 PYTHONPATH=src
unset REACHWM_FDVEL REACHWM_X0_REF
PY=$A/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
T3B=$A/scripts/experiments/selfmodel_train3b_20261125 E=$A/scripts/experiments/selfmodel_simpledata_20261126
D3=$B/data3/data/all.npz D3B=$B/data3b/data/all.npz
mkdir -p $OUT/data $OUT/logs
phase() { echo "$1" > $OUT/STATUS; echo "$(date -u +%FT%TZ) $1" | tee -a $OUT/run.log; }
die() { phase "FAIL $1"; exit 1; }
gpu_free() {  # wait until GPU $G has >= 8 GB free
  local f
  while true; do
    f=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $G | awk -F, '{print $1 - $2}')
    [ "$f" -ge 8000 ] && break
    echo "$(date -u +%FT%TZ) GPU $G: $f MiB free, waiting" >> $OUT/run.log; sleep 120
  done
}
(cd $A && md5sum -c --quiet ../CODE_MD5) || die "asrun md5"
export NUMPY_MADVISE_HUGEPAGE=0
[ "$(md5sum < $T3B/t3b_train.py | cut -c1-8)" = c7ecf581 ] && [ "$(md5sum < $T3B/t3b_mid.py | cut -c1-8)" = 6a39671c ] || die "train3b md5"
phase "wait for the collection"
until [ -f $B/logs/finished ]; do sleep 60; done
for m in data3 data3b; do
  grep -q "^CHECK PASSED" $B/$m/check.txt && grep -q "^SIMPLE CHECK PASSED" $B/$m/check.txt || die "$m check: $(grep -c FAIL $B/$m/check.txt) FAIL lines"
  echo "$(date -u +%FT%TZ) $m: checks passed" | tee -a $OUT/run.log
done
phase "mid"
nice -n 10 $PY $T3B/t3b_mid.py --backend sonic --data3 $D3 --data3b $D3B --out $OUT/mid_t3b > $OUT/logs/mid_t3b.log 2>&1 || die "t3b_mid"
nice -n 10 $PY $E/sd_mid.py --backend sonic --data3 $D3 --data3b $D3B --out $OUT/data > $OUT/logs/mid.log 2>&1 || die "sd_mid"
grep -h "MID CHECKS" $OUT/logs/mid_t3b.log $OUT/logs/mid.log | tee -a $OUT/run.log
phase "mid check"
nice -n 10 $PY $E/sd_mid_check.py --old $OUT/mid_t3b --new $OUT/data --data3 $D3 --data3b $D3B > $OUT/logs/mid_check.log 2>&1 || die "mid check"
grep -v Warn $OUT/logs/mid_check.log | tail -3 | tee -a $OUT/run.log
MID=$OUT/data/mid_data3.npz,$OUT/data/mid_data3b.npz
phase "split check"
nice -n 10 $PY $E/sd_split_check.py --data3 $D3 --data3b $D3B --mid $MID > $OUT/logs/split_check.log 2>&1 || die "split check"
tail -n 1 $OUT/logs/split_check.log | tee -a $OUT/run.log
DS=$D3,$D3B,$MID
export REACHWM_FDVEL=1
train_pair() {  # train_pair <frac> <frac>: two trainings side by side on GPU $G
  local pids=() f
  for f in "$@"; do
    gpu_free
    CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $T3B/t3b_train.py E3_ensemble --seed 0 --frac $f --data $DS --out-root $OUT/models_D_s0 \
      > $OUT/logs/train_D_s0_f$f.log 2>&1 & pids+=($!)
    echo "$(date -u +%FT%TZ) train D seed 0 frac $f on GPU $G (FDVEL 1): pid $!" >> $OUT/run.log
    until grep -q " segments, splits" $OUT/logs/train_D_s0_f$f.log || ! kill -0 $! 2>/dev/null; do sleep 5; done
  done
  for p in "${pids[@]}"; do wait $p || die "training pid $p"; done
}
phase "train (registered: frac 1.0 and 0.3)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader >> $OUT/run.log
train_pair 1 0.3
grep -h "best val" $OUT/logs/train_*.log | tee -a $OUT/run.log
phase "eval 1"
gpu_free
CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $E/sd_eval.py --models $OUT/models_D_s0 --data3 $D3 --data3b $D3B --json $OUT/eval1.json \
  > $OUT/eval1.raw 2>&1 || die "eval 1"
grep -v Warn $OUT/eval1.raw > $OUT/eval1.txt
grep "SIMPLE val" $OUT/eval1.txt | tee -a $OUT/run.log
phase "done"
