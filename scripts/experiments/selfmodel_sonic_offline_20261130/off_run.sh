#!/usr/bin/env bash
# notebook: selfmodel_sonic_offline_20261130 -- two offline checks on the existing data (no simulation), GPU 1:
#   A   nn_noise.py on SONIC's D_S data and, for reference, ScaleBFM's D data (label disagreement of near-identical inputs
#       from different resets, extrapolated to zero distance)
#   B0  t3b_train.py E3_ensemble frac 1.0 seed 0 on D_S's data from the working tree (must give D_S's 3.384 cm again)
#   B1  t3b_train_hist.py: the same with x0's history rows replaced by the command row
#   B2  t3b_train.py frac 0.6 (a third learning-curve point beside D_S's 0.3 and 1.0)
# Outputs: $O/ (nn_*.json/log, models_*/, logs/); progress $O/run.log.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
cd $W || exit 2
O=${OFF_OUT:-$W/outputs/selfmodel_sonic_offline_20261130}
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
X=scripts/experiments/selfmodel_sonic_offline_20261130 T3B=scripts/experiments/selfmodel_train3b_20261125
S=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128 B=$W/outputs/selfmodel_simpledata_vastgpu_20261127
DS=$S/data3/data/all.npz,$S/data3b/data/all.npz,$S/train/data/mid_data3.npz,$S/train/data/mid_data3b.npz
DB=$B/data3/data/all.npz,$B/data3b/data/all.npz,$B/train/data/mid_data3.npz,$B/train/data/mid_data3b.npz
export LOCO_REPO=$W REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=1
mkdir -p $O/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $O/run.log; }
cp $X/*.py $0 $O/logs/
log "start $(git log -1 --format=%h) + uncommitted"
nice -n 10 $PY $X/nn_noise.py --name sonic --data $DS --out $O/nn_sonic.json > $O/nn_sonic.log 2>&1; log "A sonic exit $?"
nice -n 10 $PY $X/nn_noise.py --name scalebfm --data $DB --out $O/nn_scalebfm.json > $O/nn_scalebfm.log 2>&1; log "A scalebfm exit $?"
nice -n 10 $PY $T3B/t3b_train.py E3_ensemble --seed 0 --frac 1.0 --data $DS --out-root $O/models_B0 > $O/logs/B0.log 2>&1 &
nice -n 10 $PY $X/t3b_train_hist.py --seed 0 --frac 1.0 --data $DS --out-root $O/models_B1 > $O/logs/B1.log 2>&1 &
wait; log "B0 B1 done"
nice -n 10 $PY $T3B/t3b_train.py E3_ensemble --seed 0 --frac 0.6 --data $DS --out-root $O/models_B2 > $O/logs/B2.log 2>&1; log "B2 exit $?"
grep -h "best val median" $O/logs/B*.log >> $O/run.log
log "DONE"
