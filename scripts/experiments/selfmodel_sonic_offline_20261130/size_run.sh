#!/usr/bin/env bash
# notebook: selfmodel_sonic_bigmodel_20261130 -- D_S's recipe on the same data with a bigger and / or regularized ensemble
# (t3b_train_size.py), four trainings side by side on GPU 1, seed 0, frac 1.0:
#   R1 width 512 depth 4 wd 1e-2   R2 width 1024 depth 4 wd 1e-2   R3 width 1024 depth 6 wd 1e-2   R4 width 1024 depth 4 wd 1e-5
# Baseline: selfmodel_sonic_offline_20261130's B0 (width 512 depth 4 wd 1e-5): 3.384 cm. Outputs $O/models_R*/, logs $O/logs/.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
cd $W || exit 2
O=${SIZE_OUT:-$W/outputs/selfmodel_sonic_bigmodel_20261130}
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
X=scripts/experiments/selfmodel_sonic_offline_20261130
S=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128
DS=$S/data3/data/all.npz,$S/data3b/data/all.npz,$S/train/data/mid_data3.npz,$S/train/data/mid_data3b.npz
export LOCO_REPO=$W REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 CUDA_VISIBLE_DEVICES=1
mkdir -p $O/logs
log() { echo "[$(date -u +%FT%TZ)] $*" >> $O/run.log; }
cp $X/t3b_train_size.py $0 $O/logs/
log "start $(git log -1 --format=%h) + uncommitted"
r() { nice -n 10 $PY $X/t3b_train_size.py --width $2 --depth $3 --wd $4 --seed 0 --frac 1.0 --data $DS --out-root $O/models_$1 > $O/logs/$1.log 2>&1; log "$1 exit $?"; }
r R1 512 4 1e-2 & r R2 1024 4 1e-2 & r R3 1024 6 1e-2 & r R4 1024 4 1e-5 &
wait
grep -h "best val median" $O/logs/R*.log >> $O/run.log
log "DONE"
