#!/usr/bin/env bash
set -euo pipefail

HOST_TAG="${1:?Usage: launch_step2_harvest.sh <4090a|4090b>}"
SDIR="/wuji-vefps-D/wuji-il/yijie/locoman_mvp/rsi_70k_step2_20261214"
HARVESTER="$SDIR/harvest_70k_step2.py"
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

VLM_GPU=3
if [[ "$HOST_TAG" == "4090b" ]]; then
    VLM_GPU=1
fi

VLM_PID=""
cleanup() {
    if [[ -n "$VLM_PID" ]]; then
        kill "$VLM_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Starting shared Cosmos-Reason2-2B VLM HTTP server on GPU $VLM_GPU port 18833..."
CUDA_VISIBLE_DEVICES="$VLM_GPU" "$PY" -u "$VLM_SERVER" --port 18833 --device cuda:0 > "$SDIR/logs/vlm_server_${HOST_TAG}.log" 2>&1 &
VLM_PID="$!"

# Wait up to 35s for VLM server health
"$PY" -c '
import time, urllib.request
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for _ in range(35):
    try:
        with op.open("http://127.0.0.1:18833/health", timeout=1.5) as r:
            if r.status == 200:
                print("VLM_HTTP_READY", flush=True)
                break
    except Exception:
        time.sleep(1.0)
'

PIDS=()
NAMES=()

spawn_h() {
    local gpu_id="$1"
    local name="$2"
    local task_id="$3"
    local scenes="$4"
    local out_sub="$SDIR/harvest_${name}"
    local log_f="$SDIR/logs/harvest_${name}.log"
    mkdir -p "$out_sub"
    echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Launching $name ($task_id scenes=$scenes) on GPU $gpu_id"
    CUDA_VISIBLE_DEVICES="$gpu_id" "$PY" -u "$HARVESTER" \
        --task"-id" "$task_id" \
        --scenes "$scenes" \
        --suites "nominal,perturbed" \
        --out-dir "$out_sub" \
        > "$log_f" 2>&1 &
    PIDS+=("$!")
    NAMES+=("$name")
}

spawn_seq2() {
    local gpu_id="$1"
    local n1="$2"
    local t1="$3"
    local s1="$4"
    local n2="$5"
    local t2="$6"
    local s2="$7"
    mkdir -p "$SDIR/harvest_${n1}" "$SDIR/harvest_${n2}"
    echo "[$(date "+%H:%M:%S")] [$HOST_TAG] Launching sequential pair $n1 -> $n2 on VLM GPU $gpu_id"
    (
        CUDA_VISIBLE_DEVICES="$gpu_id" "$PY" -u "$HARVESTER" --task"-id" "$t1" --scenes "$s1" --suites "nominal,perturbed" --out-dir "$SDIR/harvest_${n1}" > "$SDIR/logs/harvest_${n1}.log" 2>&1
        CUDA_VISIBLE_DEVICES="$gpu_id" "$PY" -u "$HARVESTER" --task"-id" "$t2" --scenes "$s2" --suites "nominal,perturbed" --out-dir "$SDIR/harvest_${n2}" > "$SDIR/logs/harvest_${n2}.log" 2>&1
    ) &
    PIDS+=("$!")
    NAMES+=("${n1}+${n2}")
}

if [[ "$HOST_TAG" == "4090a" ]]; then
    # STRICT RULE: NEVER touch GPU 0 on 4090a! Only GPUs 1, 2, 3. (14 scenes x 2 suites = 28 eps/task = 168 eps total)
    spawn_h 1 "ub6_a" "Upper-Body-Manipulation/task6" "0,1,2,3,4,5,6"
    spawn_h 1 "ub6_b" "Upper-Body-Manipulation/task6" "7,8,9,10,11,12,13"
    spawn_h 1 "p5_a"  "Postural-Adaptation/task5"     "0,1,2,3,4,5,6"
    spawn_h 2 "p5_b"  "Postural-Adaptation/task5"     "7,8,9,10,11,12,13"
    spawn_h 2 "p6_a"  "Postural-Adaptation/task6"     "0,1,2,3,4,5,6"
    spawn_h 2 "p6_b"  "Postural-Adaptation/task6"     "7,8,9,10,11,12,13"
    spawn_seq2 3 "wb2_a" "Whole-Body-Coordination/task2" "0,1,2,3,4,5,6" "wb2_b" "Whole-Body-Coordination/task2" "7,8,9,10,11,12,13"
elif [[ "$HOST_TAG" == "4090b" ]]; then
    spawn_h 0 "lh3_a" "Long-Horizon-Execution/task3"  "0,1,2,3,4,5,6"
    spawn_h 0 "lh3_b" "Long-Horizon-Execution/task3"  "7,8,9,10,11,12,13"
    spawn_seq2 1 "lh2_a" "Long-Horizon-Execution/task2" "0,1,2,3,4,5,6" "lh2_b" "Long-Horizon-Execution/task2" "7,8,9,10,11,12,13"
else
    echo "Unknown HOST_TAG: $HOST_TAG" >&2
    exit 1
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
