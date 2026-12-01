#!/usr/bin/env bash
# notebook: selfmodel_sonic_regdata_20261201 -- D_S's recipe (width 512, depth 4, seed 0, frac 1.0) on the same SONIC data,
# one change at a time (t3b_train_reg.py), two trainings at a time on GPU 1 (four at once ran out of memory on 11-30):
#   W1 weight decay 0.1   W2 weight decay 1.0   DO dropout 0.2   M0 no mid-trajectory segments in training   M4 a quarter of them
# Baseline: selfmodel_sonic_offline_20261130's B0 (3.384 cm). Outputs $O/models_*/, logs $O/logs/, progress $O/run.log.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
cd $W || exit 2
O=${REG_OUT:-$W/outputs/selfmodel_sonic_regdata_20261201}
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
X=scripts/experiments/selfmodel_sonic_offline_20261130
S=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128
DS=$S/data3/data/all.npz,$S/data3b/data/all.npz,$S/train/data/mid_data3.npz,$S/train/data/mid_data3b.npz
export LOCO_REPO=$W REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=1
mkdir -p $O/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $O/run.log; }
cp $X/t3b_train_reg.py $0 $O/logs/
log "start $(git log -1 --format=%h) + uncommitted"
r() { local n=$1; shift; nice -n 10 $PY $X/t3b_train_reg.py "$@" --seed 0 --frac 1.0 --data $DS --out-root $O/models_$n > $O/logs/$n.log 2>&1; log "$n exit $?"; }
r W1 --wd 0.1 & r W2 --wd 1.0 & wait
r DO --dropout 0.2 & r M0 --mid none & wait
r M4 --mid quarter
grep -h "best val median" $O/logs/*.log >> $O/run.log
log "DONE"
