#!/usr/bin/env bash
set -euo pipefail

HOST_TAG="${1:?Usage: launch_step3_harvest.sh <4090a|4090b>}"
SDIR="/wuji-vefps-D/wuji-il/yijie/locoman_mvp/rsi_70k_step3_full_20261214"
HARVESTER="$SDIR/harvest_70k_step3.py"
VLM_SERVER="/wuji-vefps-D/wuji-il/yijie/locoman_mvp/code_v5_36tasks/cosmos_vlm_server.py"
mkdir -p "$SDIR/logs"

cd /wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/e1e_70000_20261212
source env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MUJOCO_GL=egl
export HF_HUB_OFFLINE=1

case "$HOST_TAG" in
    4090a) VLM_GPU=3 ;;
    4090b) VLM_GPU=1 ;;
    *) echo "Unknown HOST_TAG: $HOST_TAG" >&2; exit 1 ;;
esac

echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Starting shared Cosmos-Reason2-2B VLM HTTP server on GPU $VLM_GPU port 18833..."
CUDA_VISIBLE_DEVICES="$VLM_GPU" "$PY" -u "$VLM_SERVER" --port 18833 --device cuda:0 > "$SDIR/logs/vlm_server_${HOST_TAG}.log" 2>&1 &
VLM_PID="$!"

cleanup() {
    kill "$VLM_PID"
    wait "$VLM_PID" || [[ $? == 143 ]]
}
trap cleanup EXIT

curl --noproxy '*' -fsS --retry-connrefused --retry 35 --retry-delay 1 --max-time 2 http://127.0.0.1:18833/health

PIDS=()
NAMES=()
scenes=0,1,2,3,4,5,6,7,8,9
supp=14,15,16,17

spawn_queue() {
    local gpu="$1" name="$2+$4"
    local queue="$3:$scenes:$SDIR/harvest_$2;$5:${6:-$scenes}:$SDIR/harvest_$4"
    echo "[$HOST_TAG] Launching $name on GPU $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" "$PY" -u "$HARVESTER" \
        --job-queue "$queue" --suites nominal,perturbed > "$SDIR/logs/harvest_$name.log" 2>&1 &
    PIDS+=("$!")
    NAMES+=("$name")
}

if [[ "$HOST_TAG" == "4090a" ]]; then
    spawn_queue 1 lh4 Long-Horizon-Execution/task4 lb2 Lower-Body-Control/task2
    spawn_queue 1 wb1 Whole-Body-Coordination/task1 lb3 Lower-Body-Control/task3
    spawn_queue 1 lh5 Long-Horizon-Execution/task5 ub2 Upper-Body-Manipulation/task2
    spawn_queue 2 bi3 Bimanual-Coordination/task3 ub6_supp Upper-Body-Manipulation/task6 "$supp"
    spawn_queue 2 lh1 Long-Horizon-Execution/task1 p6_supp Postural-Adaptation/task6 "$supp"
    spawn_queue 2 p1 Postural-Adaptation/task1 ub4 Upper-Body-Manipulation/task4
    spawn_queue 3 bi5 Bimanual-Coordination/task5 ub5 Upper-Body-Manipulation/task5
else
    spawn_queue 0 ub1 Upper-Body-Manipulation/task1 p3 Postural-Adaptation/task3
    spawn_queue 0 bi1 Bimanual-Coordination/task1 bi2 Bimanual-Coordination/task2
    spawn_queue 1 lh6 Long-Horizon-Execution/task6 wb4 Whole-Body-Coordination/task4
fi

FAIL=0
for i in "${!PIDS[@]}"; do
    pid="${PIDS[$i]}"
    nm="${NAMES[$i]}"
    if wait "$pid"; then
        echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Harvest $nm (PID $pid) finished with code 0."
    else
        rc=$?
        echo "[$(date "+%H:%M:%S")] [$HOST_TAG] ERROR: Harvest $nm (PID $pid) failed with code $rc!" >&2
        FAIL=1
    fi
done

exit "$FAIL"
