#!/usr/bin/env bash
# notebook: selfmodel_simpledata2_vastgpu_20261128
# After sd2_collect.sh finish: the new batch's mid files and split check, D2 (train3b's E3_ensemble, seed 0, frac 1.0) on both
# batches, then D2 against D on each batch's held-out splits (sd_eval.py with D2 linked as f1 and D as f0.3: its
# "learning curve D / D_f0.3" is D2 / D). From the first batch's frozen copy; GPU 1. Log: train/run.log, train/STATUS.
set -uo pipefail
B1=/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata_vastgpu_20261127
B=/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata2_vastgpu_20261128
A=$B1/asrun/repo OUT=$B/train G=${G:-1}
cd $A || exit 2
export LOCO_REPO=$A SX_REPO=$A OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 \
  PYTHONPATH=src NUMPY_MADVISE_HUGEPAGE=0 LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
PY=$A/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
T3B=$A/scripts/experiments/selfmodel_train3b_20261125 E=$A/scripts/experiments/selfmodel_simpledata_20261126
mkdir -p $OUT/data $OUT/logs
phase() { echo "$1" > $OUT/STATUS; echo "$(date -u +%FT%TZ) $1" | tee -a $OUT/run.log; }
die() { phase "FAIL $1"; exit 1; }
(cd $A && md5sum -c --quiet ../CODE_MD5) || die "asrun md5"
[ "$(md5sum < $T3B/t3b_train.py | cut -c1-8)" = c7ecf581 ] || die "train3b md5"
phase "wait for the collection"
until [ -f $B/logs/finished ]; do sleep 60; done
for m in data3 data3b; do
  grep -q "^CHECK PASSED" $B/$m/check.txt && grep -q "^SIMPLE CHECK PASSED" $B/$m/check.txt || die "$m check"
done
N3=$B/data3/data/all.npz N3B=$B/data3b/data/all.npz O3=$B1/data3/data/all.npz O3B=$B1/data3b/data/all.npz
phase "mid"
nice -n 10 $PY $E/sd_mid.py --backend scalebfm --data3 $N3 --data3b $N3B --out $OUT/data > $OUT/logs/mid.log 2>&1 || die "sd_mid"
grep -h "MID CHECKS" $OUT/logs/mid.log | tee -a $OUT/run.log
NMID=$OUT/data/mid_data3.npz,$OUT/data/mid_data3b.npz OMID=$B1/train/data/mid_data3.npz,$B1/train/data/mid_data3b.npz
phase "split check"
nice -n 10 $PY $E/sd_split_check.py --data3 $N3 --data3b $N3B --mid $NMID > $OUT/logs/split_check.log 2>&1 || die "split check"
tail -n 1 $OUT/logs/split_check.log | tee -a $OUT/run.log
DS=$O3,$O3B,$OMID,$N3,$N3B,$NMID
export REACHWM_FDVEL=1  # the mid files and the split check run with it off (sd_mid asserts it), training and eval with it on
phase "train D2"
CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $T3B/t3b_train.py E3_ensemble --seed 0 --frac 1 --data $DS --out-root $OUT/models_D2_s0 \
  > $OUT/logs/train_D2.log 2>&1 || die "train D2"
grep -h "best val" $OUT/logs/train_D2.log | tee -a $OUT/run.log
mkdir -p $OUT/cmp && ln -sfn $OUT/models_D2_s0/E3_ensemble_f1 $OUT/cmp/E3_ensemble_f1 && ln -sfn $B1/train/models_D_s0/E3_ensemble_f1 $OUT/cmp/E3_ensemble_f0.3
for b in old new; do
  phase "eval on the $b batch (D2 as f1, D as f0.3)"
  if [ $b = old ]; then d3=$O3 d3b=$O3B; else d3=$N3 d3b=$N3B; fi
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $E/sd_eval.py --models $OUT/cmp --data3 $d3 --data3b $d3b --json $OUT/eval_$b.json \
    > $OUT/eval_$b.raw 2>&1 || die "eval $b"
  grep -v Warn $OUT/eval_$b.raw > $OUT/eval_$b.txt
  grep "SIMPLE val" $OUT/eval_$b.txt | tee -a $OUT/run.log
done
phase "done"
