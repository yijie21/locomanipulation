#!/usr/bin/env bash
# Usage: run_eval_13shards.sh <host_tag:4090a|4090b> <eval_tag> <model_path> <mode> [critic_ckpt]
set -euo pipefail
HOST_TAG=$1
EVAL_TAG=$2
MODEL_PATH=$3
MODE=$4
CRITIC_CKPT=${5:-}

MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
H=/wuji-vefps-D/wuji-il/yijie/code/HUMANO
PY=$H/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR=$MVP/tmp
export NO_ALBUMENTATIONS_UPDATE=1
export MUJOCO_GL=egl
export PYTHONPATH=$H/baselines/gr00t_n17:$MVP/code_v5_36tasks:$MVP/code_v4:$MVP/code_v3:$MVP/code_v2:$MVP/code

OUT_BASE=$MVP/evals_v5_36tasks/$EVAL_TAG
mkdir -p "$OUT_BASE"

CFLAG=()
if [ -n "$CRITIC_CKPT" ]; then
  CFLAG=(--critic-ckpt "$CRITIC_CKPT")
fi

launch_one() {
  local gpu=$1 shard=$2
  mkdir -p "$OUT_BASE/shard_${shard}"
  CUDA_VISIBLE_DEVICES=$gpu $PY $MVP/code_v5_36tasks/agent_guided_36tasks_runner.py \
    --model-path "$MODEL_PATH" \
    --mode "$MODE" \
    --split eval_official \
    --num-task"-shards" 12 \
    --task"-shard-idx" "$shard" \
    --scenes "0,1,2,3,4,5,6,7,8,9" \
    --suites "nominal,perturbed" \
    "${CFLAG[@]}" \
    --out-dir "$OUT_BASE/shard_${shard}" \
    > "$OUT_BASE/shard_${shard}.log" 2>&1 &
}

if [ "$HOST_TAG" = "4090a" ]; then
  # 3 workers on GPU 1 (shard_0 [30 eps], shard_1, shard_2)
  # 3 workers on GPU 2 (shard_3, shard_4, shard_5)
  # 3 workers on GPU 3 (shard_6, shard_7, shard_12 [30 eps])
  mkdir -p "$OUT_BASE/shard_0" "$OUT_BASE/shard_12"
  CUDA_VISIBLE_DEVICES=1 $PY $MVP/code_v5_36tasks/agent_guided_36tasks_runner.py \
    --model-path "$MODEL_PATH" --mode "$MODE" --split eval_official \
    --tasks "Long-Horizon-Execution/task2" --scenes "0,1,2,3,4" --suites "nominal,perturbed" \
    "${CFLAG[@]}" --out-dir "$OUT_BASE/shard_0" > "$OUT_BASE/shard_0.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=3 $PY $MVP/code_v5_36tasks/agent_guided_36tasks_runner.py \
    --model-path "$MODEL_PATH" --mode "$MODE" --split eval_official \
    --tasks "Long-Horizon-Execution/task2" --scenes "5,6,7,8,9" --suites "nominal,perturbed" \
    "${CFLAG[@]}" --out-dir "$OUT_BASE/shard_12" > "$OUT_BASE/shard_12.log" 2>&1 &
  launch_one 1 1
  launch_one 1 2
  launch_one 2 3
  launch_one 2 4
  launch_one 2 5
  launch_one 3 6
  launch_one 3 7
  wait
  # Run the two fast tasks of bucket 0 (40 short eps = ~3 min) across idle GPUs 1 & 3!
  mkdir -p "$OUT_BASE/shard_13" "$OUT_BASE/shard_14"
  CUDA_VISIBLE_DEVICES=1 $PY $MVP/code_v5_36tasks/agent_guided_36tasks_runner.py \
    --model-path "$MODEL_PATH" --mode "$MODE" --split eval_official \
    --tasks "Upper-Body-Manipulation/task5" --scenes "0,1,2,3,4,5,6,7,8,9" --suites "nominal,perturbed" \
    "${CFLAG[@]}" --out-dir "$OUT_BASE/shard_13" > "$OUT_BASE/shard_13.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=3 $PY $MVP/code_v5_36tasks/agent_guided_36tasks_runner.py \
    --model-path "$MODEL_PATH" --mode "$MODE" --split eval_official \
    --tasks "Whole-Body-Coordination/task6" --scenes "0,1,2,3,4,5,6,7,8,9" --suites "nominal,perturbed" \
    "${CFLAG[@]}" --out-dir "$OUT_BASE/shard_14" > "$OUT_BASE/shard_14.log" 2>&1 &
  wait
else
  # 2 workers on GPU 0 (shard_8, shard_9) + 2 workers on GPU 1 (shard_10, shard_11)
  launch_one 0 8
  launch_one 0 9
  launch_one 1 10
  launch_one 1 11
  wait
fi
echo "[$HOST_TAG] Completed all 13-shard eval workers for $EVAL_TAG!"
