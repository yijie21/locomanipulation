#!/usr/bin/env bash
# notebook: skip targeted_20261130 SONIC Dex1 development bring-up (no conclusions)
#   tg_range_sonic.sh <task> : scmp_range.py with D_S's own training data on sonic_dev/<task>/corr_<task>_{RD,RDT} -> sonic_dev/<task>/range.json
W=/workspace/code/locomanipulation-selfwm; cd $W || exit 2; T=$1; D=outputs/targeted_20261130/${TG_SONIC_DIR:-sonic_dev}/$T
SD=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128
export REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 REACHWM_WALKED0=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
nice -n 10 $W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python scripts/experiments/selfmodel_simplecmp_20261126/scmp_range.py --train "$SD/data3/data/all.npz,$SD/data3b/data/all.npz,$SD/train/data/mid_data3.npz,$SD/train/data/mid_data3b.npz" \
  --models $SD/train/models_D_s0 --out $D/range.json RD=$D/corr_${T}_RD RDT=$D/corr_${T}_RDT 2>&1 | grep -v Warn | tee $D/range.txt
