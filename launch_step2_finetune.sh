#!/usr/bin/env bash
set -euo pipefail

MVP="/wuji-vefps-D/wuji-il/yijie/locoman_mvp"
H="/wuji-vefps-D/wuji-il/yijie/code/HUMANO"
SDIR="$MVP/rsi_70k_step2_20261214"
RUNTIME_70K="$MVP/checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8"
DATASET_DIR="$MVP/datasets/locoman_70k_step2_mixed"
OUT_CKPT_DIR="$MVP/checkpoints/vla_70k_step2_rsi"

cd "$MVP/evals_v5_36tasks/e1e_70000_20261212"
source env.sh
# STRICT RULE: NEVER touch GPU 0 on 4090a! Only GPUs 1, 2, 3.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1,2,3
export TMPDIR="$MVP/tmp"
export NO_ALBUMENTATIONS_UPDATE=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4

rm -rf "$OUT_CKPT_DIR"
mkdir -p "$OUT_CKPT_DIR" "$SDIR/logs"

echo "[$(date "+%H:%M:%S")] Launching 3-GPU DeepSpeed fine-tuning from official 70k (800 steps, lr=3e-5, batch=48)..."
"$H/.venv/bin/torchrun" --nproc_per_node=3 --master_port=29572 \
    finetune.py \
    --base-model-path "$RUNTIME_70K" \
    --dataset-path "$DATASET_DIR" \
    --output-dir "$OUT_CKPT_DIR" \
    --num-gpus 3 \
    --global-batch-size 48 \
    --grad-accum 1 \
    --max-steps 800 \
    --save-steps 400 \
    --learning-rate 3e-5

echo "[$(date "+%H:%M:%S")] Fine-tuning completed! Preparing runtime checkpoint-800 for official evaluation..."
"$PY" "$SDIR/build_step2_dataset_and_ckpt.py" \
    --mode prepare_ckpt \
    --tuned-ckpt "$OUT_CKPT_DIR/checkpoint-800" \
    --wise-alpha 1.0 \
    --out-runtime-file "$SDIR/runtime_ckpt800.txt"

echo "STEP2_FINETUNE_AND_PREPARE_OK: $(cat "$SDIR/runtime_ckpt800.txt")"
