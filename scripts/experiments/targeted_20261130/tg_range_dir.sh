#!/usr/bin/env bash
# notebook: skip targeted_20261130 development (no conclusions)
#   tg_range_dir.sh <scalebfm|sonic> <run dir of one task, with corr_<task>_RD / _RDT> <task> -> <dir>/range.json, range.txt  (D2 / D_S with their own training data)
W=/workspace/code/locomanipulation-selfwm; cd $W || exit 2; C=$1 D=$2 T=$3
if [ $C = sonic ]; then SD=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128; DS="$SD/data3/data/all.npz,$SD/data3b/data/all.npz,$SD/train/data/mid_data3.npz,$SD/train/data/mid_data3b.npz"; MD=$SD/train/models_D_s0; export REACHWM_WALKED0=1
else B1=$W/outputs/selfmodel_simpledata_vastgpu_20261127 B=$W/outputs/selfmodel_simpledata2_vastgpu_20261128
  DS=$B1/data3/data/all.npz,$B1/data3b/data/all.npz,$B1/train/data/mid_data3.npz,$B1/train/data/mid_data3b.npz,$B/data3/data/all.npz,$B/data3b/data/all.npz,$B/train/data/mid_data3.npz,$B/train/data/mid_data3b.npz; MD=$B/train/models_D2_s0; fi
export REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
nice -n 10 $W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python scripts/experiments/selfmodel_simplecmp_20261126/scmp_range.py --train "$DS" --models $MD --out $D/range.json RD=$D/corr_${T}_RD RDT=$D/corr_${T}_RDT 2>&1 | grep -v Warn | tee $D/range.txt
