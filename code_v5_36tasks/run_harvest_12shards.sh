#!/usr/bin/env bash
# Usage: run_harvest_12shards.sh <host_tag:4090a|4090b> <round_tag> <model_path> <scenes_csv> [critic_ckpt] [plan_json]
set -euo pipefail
HOST_TAG=$1
ROUND_TAG=$2
MODEL_PATH=$3
SCENES_CSV=$4
CRITIC_CKPT=${5:-}
PLAN_JSON=${6:-}

MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
H=/wuji-vefps-D/wuji-il/yijie/code/HUMANO
PY=$H/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR=$MVP/tmp
export NO_ALBUMENTATIONS_UPDATE=1
export MUJOCO_GL=egl
export PYTHONPATH=$H/baselines/gr00t_n17:$MVP/code_v5_36tasks:$MVP/code_v4:$MVP/code_v3:$MVP/code_v2:$MVP/code

OUT_BASE=$MVP/rsi_36tasks_${ROUND_TAG}
mkdir -p "$OUT_BASE"

EXTRA=()
if [ -n "$CRITIC_CKPT" ] && [ -e "$CRITIC_CKPT" ]; then
  EXTRA+=(--critic-ckpt "$CRITIC_CKPT")
fi
if [ -n "$PLAN_JSON" ] && [ -e "$PLAN_JSON" ]; then
  EXTRA+=(--plan-json "$PLAN_JSON")
fi

launch_h() {
  local gpu=$1 shard=$2
  mkdir -p "$OUT_BASE/shard_${shard}" "$OUT_BASE/rescued_${shard}"
  CUDA_VISIBLE_DEVICES=$gpu $PY $MVP/code_v5_36tasks/agent_guided_36tasks_runner.py \
    --model-path "$MODEL_PATH" \
    --mode agent_harvest \
    --split train_raw \
    --round-tag "$ROUND_TAG" \
    --num-task"-shards" 12 \
    --task"-shard-idx" "$shard" \
    --scenes "$SCENES_CSV" \
    --suites "nominal,perturbed" \
    --save-critic-npz "$OUT_BASE/critic_${ROUND_TAG}_s${shard}.npz" \
    --save-rescued-dir "$OUT_BASE/rescued_${shard}" \
    "${EXTRA[@]}" \
    --out-dir "$OUT_BASE/shard_${shard}" \
    > "$OUT_BASE/shard_${shard}.log" 2>&1 &
}

if [ "$HOST_TAG" = "4090a" ]; then
  launch_h 1 0
  launch_h 1 1
  launch_h 1 2
  launch_h 2 3
  launch_h 2 4
  launch_h 2 5
  launch_h 3 6
  launch_h 3 7
else
  launch_h 0 8
  launch_h 0 9
  launch_h 1 10
  launch_h 1 11
fi
wait
echo "[$HOST_TAG] Completed all 12-shard harvest workers for $ROUND_TAG!"
