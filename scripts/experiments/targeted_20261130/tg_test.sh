#!/usr/bin/env bash
# notebook: targeted_button_20261130 -- ButtonPress test (or the frozen-copy check on dev), from the frozen copy asrun_button
#   tg_test.sh <split dev|test> <episodes> <out dir>   (both arms in parallel: A direct, RD = R_D with D2)
set -uo pipefail
SPLIT=$1 EPS=$2 O=$3
W=/workspace/code/locomanipulation-selfwm; R=$W/outputs/targeted_20261130/asrun_button/repo
(cd $R && md5sum -c --quiet ../CODE_MD5) || { echo "FAIL frozen copy"; exit 2; }
cd $R; mkdir -p $O/logs
export TG_SPLIT=$SPLIT NUMPY_MADVISE_HUGEPAGE=0 REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 PYTHONPATH=src OMP_NUM_THREADS=1 MUJOCO_GL=egl \
  MUJOCO_EGL_DEVICE_ID=1 CUDA_VISIBLE_DEVICES=1 SIMPLE_ROOT=$W/third_party/SIMPLE LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
PY=$R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
S="scripts/experiments/simple_eval_20261112/simple_bench.py ButtonPress --method direct --bench-set controller=scalebfm --bench-set sensor=rgbd"
M=$W/outputs/selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1; T=$W/outputs/selfmodel_simpledata_vastgpu_20261127/data3/data/all.npz
lane() {  # lane <arm> <episodes>
  local arm=$1 eps=$2 c=""
  [ $arm = RD ] && c="--correct $M --correct-template $T --correct-rule R --correct-out $O/corr_RD --correct-arm-id 2"
  if [ $arm = RD ]; then REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 nice -n 10 $PY $S --episodes $eps $c --out $O/rows_${arm}_${eps//,/_}.jsonl >> $O/logs/${arm}.log 2>&1
  else nice -n 10 $PY $S --episodes $eps --out $O/rows_${arm}_${eps//,/_}.jsonl >> $O/logs/${arm}.log 2>&1; fi
}
# split the episode list into up to 4 chunks per arm
python3 -c "import sys; v=sys.argv[1].split(','); n=4; [print(','.join(v[i::n])) for i in range(n) if v[i::n]]" "$EPS" > $O/chunks.txt
while read -r c; do lane A $c & lane RD $c & done < $O/chunks.txt; wait
for arm in A RD; do cat $O/rows_${arm}_*.jsonl > $O/${arm}.jsonl; done
echo "A $(wc -l < $O/A.jsonl) rows, RD $(wc -l < $O/RD.jsonl) rows"
