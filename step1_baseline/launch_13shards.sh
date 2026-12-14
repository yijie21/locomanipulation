#!/usr/bin/env bash
set -euo pipefail

HOST_TAG="${1:?Usage: launch_13shards.sh <4090a|4090b>}"
OUT_DIR="/wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/eval_official_70k_full36_20261214"
RUNNER="$OUT_DIR/run_70k_eval_official.py"
mkdir -p "$OUT_DIR/logs" "$OUT_DIR/shards"

cd /wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/e1e_70000_20261212
source env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1

PIDS=()
SHARDS=()

spawn_shard() {
    local gpu_id="$1"
    local shard_idx="$2"
    local log_file
    log_file=$(printf "%s/logs/shard_%02d.log" "$OUT_DIR" "$shard_idx")
    echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Launching shard $shard_idx on physical GPU $gpu_id -> $log_file"
    CUDA_VISIBLE_DEVICES="$gpu_id" "$PY" -u "$RUNNER" \
        --shard-idx "$shard_idx" \
        --out-dir "$OUT_DIR" \
        > "$log_file" 2>&1 &
    PIDS+=("$!")
    SHARDS+=("$shard_idx")
}

if [[ "$HOST_TAG" == "4090a" ]]; then
    # STRICT RULE: NEVER touch GPU 0 on 4090a! Only GPUs 1, 2, 3.
    spawn_shard 1 0
    spawn_shard 2 3
    spawn_shard 3 6
    spawn_shard 1 1
    spawn_shard 2 4
    spawn_shard 3 7
    spawn_shard 1 2
    spawn_shard 2 5
    spawn_shard 3 12
elif [[ "$HOST_TAG" == "4090b" ]]; then
    spawn_shard 0 8
    spawn_shard 1 10
    spawn_shard 0 9
    spawn_shard 1 11
else
    echo "Unknown HOST_TAG: $HOST_TAG" >&2
    exit 1
fi

FAIL=0
for i in "${!PIDS[@]}"; do
    pid="${PIDS[$i]}"
    sh_id="${SHARDS[$i]}"
    if wait "$pid"; then
        echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Shard $sh_id (PID $pid) finished with code 0."
    else
        rc=$?
        echo "[$(date "+%H:%M:%S")] [$HOST_TAG] ERROR: Shard $sh_id (PID $pid) failed with code $rc!" >&2
        FAIL=1
    fi
done

exit "$FAIL"
