#!/usr/bin/env bash
# notebook: skip targeted_20261130 development bring-up (no conclusions)
#   tg_range.sh <tag>: scmp_range.py on the dev RD records of dev/<tag>/corr_RD with D2's own training data -> dev/<tag>/range.json, range.txt
# then tg_range_summary.py prints the in-range share per task (and per level).
W=/workspace/code/locomanipulation-selfwm; cd $W || exit 2; TAG=${1:-main}
B1=$W/outputs/selfmodel_simpledata_vastgpu_20261127 B=$W/outputs/selfmodel_simpledata2_vastgpu_20261128
O3=$B1/data3/data/all.npz O3B=$B1/data3b/data/all.npz OMID=$B1/train/data/mid_data3.npz,$B1/train/data/mid_data3b.npz
N3=$B/data3/data/all.npz N3B=$B/data3b/data/all.npz NMID=$B/train/data/mid_data3.npz,$B/train/data/mid_data3b.npz
DS=$O3,$O3B,$OMID,$N3,$N3B,$NMID
export REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
nice -n 10 $W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python scripts/experiments/selfmodel_simplecmp_20261126/scmp_range.py --train $DS \
  --models $B/train/models_D2_s0 --out outputs/targeted_20261130/dev/$TAG/range.json RD=outputs/targeted_20261130/dev/$TAG/corr_RD ${TG_RANGE_EXTRA:-} 2>&1 | grep -v Warn | tee outputs/targeted_20261130/dev/$TAG/range.txt
