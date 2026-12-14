#!/usr/bin/env bash
set -euo pipefail
MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
H=/wuji-vefps-D/wuji-il/yijie/code/HUMANO
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1,2,3
export TMPDIR=$MVP/tmp
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=2
export PYTHONPATH=$H/baselines/gr00t_n17:$MVP/code

exec $H/.venv/bin/torchrun --nproc_per_node=3 --master_port=29536 \
  $MVP/code/run_locoman_finetune.py \
  --base-model-path $MVP/base_gr00t_n17 \
  --dataset-path $MVP/datasets/locoman_36tasks_base \
  --output-dir $MVP/checkpoints/base_36tasks_r0_ckpt6400 \
  --num-gpus 3 \
  --global-batch-size 48 \
  --grad-accum 1 \
  --max-steps 6400 \
  --save-steps 3200 \
  --learning-rate 1e-4
