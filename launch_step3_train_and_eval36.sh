#!/usr/bin/env bash
set -euo pipefail
cd /wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/e1e_70000_20261212
source env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
SDIR="$MVP/rsi_70k_step3_full_20261214"
STEP2="$MVP/rsi_70k_step2_20261214"
DATASET="$MVP/datasets/locoman_70k_step3_fullbase_zeroplanner"
OUT="$MVP/checkpoints/vla_70k_step3_full36_pinned"
RUNTIME="$SDIR/runtime_step3_ckpt1200_wise55.txt"
EVAL="$SDIR/eval_full36"

case "$1" in
    build)
        CUDA_VISIBLE_DEVICES=1 "$PY" "$SDIR/build_step3_fullbase_dataset.py"
        ;;
    train)
        export CUDA_VISIBLE_DEVICES=1,2,3 OMP_NUM_THREADS=4 NCCL_COMM_BLOCKING=1 TORCH_NCCL_USE_COMM_NONBLOCKING=0
        "$PY" -c 'import json, sys
s = json.load(open(sys.argv[1]))
assert s["total_episodes"] == 4549 + s["rescued_episode_copies"] > 4549 and s["total_frames"] > 2574111' "$DATASET/step3_dataset_summary.json"
        "$H/.venv/bin/torchrun" --nproc_per_node=3 --master_port=29583 "$STEP2/finetune_70k_pinned.py" \
            --base-model-path "$MVP/checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8" \
            --dataset-path "$DATASET" --output-dir "$OUT" --num-gpus 3 --global-batch-size 48 \
            --grad-accum 1 --max-steps 1200 --save-steps 600 --learning-rate 2e-5
        # The trainer copies the processor files into the checkpoint root.
        cmp "$OUT/processor/statistics.json" "$GROOT_CHECKPOINT/statistics.json"
        cmp "$OUT/checkpoint-1200/statistics.json" "$GROOT_CHECKPOINT/statistics.json"
        echo STATS_PINNED_BIT_EXACT_OK
        "$PY" "$STEP2/build_step2_dataset_and_ckpt.py" --mode prepare_ckpt \
            --tuned-ckpt "$OUT/checkpoint-1200" --wise-alpha 0.55 --out-runtime-file "$RUNTIME"
        ;;
    4090a|4090b)
        mkdir -p "$EVAL/logs" "$EVAL/shards"
        ckpt=$(cat "$RUNTIME")
        pids=()
        spawn() {
            CUDA_VISIBLE_DEVICES="$1" MUJOCO_EGL_DEVICE_ID="$1" "$PY" -u "$SDIR/run_step3_full36_eval.py" \
                --runtime-ckpt "$ckpt" --shard-idx "$2" --out-dir "$EVAL" > "$EVAL/logs/shard_$2.log" 2>&1 &
            pids+=("$!")
        }
        if [[ $1 == 4090a ]]; then
            for i in 0 1 2; do spawn 1 "$i"; done
            for i in 3 4 5; do spawn 2 "$i"; done
            for i in 6 7 12; do spawn 3 "$i"; done
        else
            spawn 0 8
            spawn 0 9
            spawn 1 10
            spawn 1 11
        fi
        rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
        exit "$rc"
        ;;
    merge)
        cd "$EVAL"
        CUDA_VISIBLE_DEVICES=1 "$PY" - <<'PY'
import json
from pathlib import Path
rows = []
for i in range(13):
    rows.extend(map(json.loads, Path(f"shards/shard_{i:02d}.jsonl").read_text().splitlines()))
assert len(rows) == len({(r["task_id"], r["scene_idx"], r["suite"]) for r in rows}) == 1080
rows.sort(key=lambda r: r["job_id"])
Path("all_1080_results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
PY
        ;;
    *) echo "Usage: $0 build|train|4090a|4090b|merge" >&2; exit 1 ;;
esac
