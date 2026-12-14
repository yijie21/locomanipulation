#!/usr/bin/env bash
set -euo pipefail

HOST_TAG="${1:?Usage: launch_step2_eval.sh <4090a|4090b> <runtime_ckpt> <out_dir>}"
RUNTIME_CKPT="${2:?Missing runtime_ckpt}"
OUT_DIR="${3:?Missing out_dir}"
SDIR="/wuji-vefps-D/wuji-il/yijie/locoman_mvp/rsi_70k_step2_20261214"
EVAL_RUNNER="$SDIR/eval_step2_70k.py"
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

spawn_e() {
    local gpu_id="$1"
    local shard_idx="$2"
    local log_f
    log_f=$(printf "%s/logs/shard_%02d.log" "$OUT_DIR" "$shard_idx")
    echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Launching eval shard $shard_idx on GPU $gpu_id -> $log_f"
    CUDA_VISIBLE_DEVICES="$gpu_id" "$PY" -u "$EVAL_RUNNER" \
        --runtime-ckpt "$RUNTIME_CKPT" \
        --shard-idx "$shard_idx" \
        --out-dir "$OUT_DIR" \
        > "$log_f" 2>&1 &
    PIDS+=("$!")
    SHARDS+=("$shard_idx")
}

if [[ "$HOST_TAG" == "4090a" ]]; then
    # STRICT RULE: NEVER touch GPU 0 on 4090a!
    spawn_e 1 0
    spawn_e 2 3
    spawn_e 3 6
    spawn_e 1 1
    spawn_e 2 4
    spawn_e 3 7
    spawn_e 1 2
    spawn_e 2 5
elif [[ "$HOST_TAG" == "4090b" ]]; then
    spawn_e 0 8
    spawn_e 1 10
    spawn_e 0 9
    spawn_e 1 11
else
    echo "Unknown HOST_TAG: $HOST_TAG" >&2
    exit 1
fi

FAIL=0
for i in "${!PIDS[@]}"; do
    pid="${PIDS[$i]}"
    sh="${SHARDS[$i]}"
    if wait "$pid"; then
        echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Eval shard $sh (PID $pid) finished with code 0."
    else
        rc=$?
        echo "[$(date "+%H:%M:%S")] [$HOST_TAG] ERROR: Eval shard $sh (PID $pid) failed with code $rc!" >&2
        FAIL=1
    fi
done

exit "$FAIL"
