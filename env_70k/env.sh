export MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
H=$MVP/../code/HUMANO
PY=$H/.venv/bin/python
export PYTHONPATH=$PWD/official:$H/baselines/gr00t_n17:$MVP/code_v5_36tasks:$MVP/code_v4:$MVP/code_v3:$MVP/code_v2:$MVP/code
export NO_ALBUMENTATIONS_UPDATE=1 MUJOCO_GL=egl TMPDIR=$MVP/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export GROOT_CHECKPOINT=/wuji-vefps-D/wuji-il/yijie/locoman_mvp/checkpoints/locoman_official/checkpoint-70000
export GROOT_COSMOS=/wuji-vefps-D/wuji-il/yijie/locoman_mvp/checkpoints/locoman_official/nvidia/Cosmos-Reason2-2B
export PYTHONPATH="$PWD:$PYTHONPATH"
export PYTHONPATH="$PWD/upstream:$PYTHONPATH"
