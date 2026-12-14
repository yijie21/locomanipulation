#!/usr/bin/env bash
set -euo pipefail
cd /wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/e1e_70000_20261212
source env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
S="$MVP/rsi_70k_step4_20261214"
STEP3="$MVP/rsi_70k_step3_full_20261214"
CONT="$MVP/datasets/locoman_step4c_clean_cont"
WIN="$MVP/datasets/locoman_step4c_clean_win"
OUT="$MVP/checkpoints/vla_70k_step4c_clean"
EVAL="$S/eval_r2c_full36"
cd "$S"

case "$1" in
    build)
        "$PY" build_step4_driftfree_streams.py --harvest-roots "$MVP/rsi_70k_step2_20261214,$STEP3,$S" \
            --exclude-sonic-step-bridges --target-cont 14 --target-win 16 --max-copies 3 \
            --out-cont-dir "$CONT" --out-win-dir "$WIN" --summary-out streams_r2c_clean.json
        ;;
    train)
        export CUDA_VISIBLE_DEVICES=1,2,3 OMP_NUM_THREADS=4 NCCL_COMM_BLOCKING=1 TORCH_NCCL_USE_COMM_NONBLOCKING=0
        # GR00T refreshes stats in place. Keep those writes private to this run.
        base="$MVP/datasets/locoman_36tasks_base"
        mkdir base_r2c base_r2c/meta
        ln -s "$base/data" "$base/videos" base_r2c/
        cp "$base"/meta/{info.json,episodes.jsonl,modality.json,tasks.jsonl,stats.json,relative_stats.json} base_r2c/meta/
        "$H/.venv/bin/torchrun" --nproc_per_node=3 --master_port=29591 finetune_70k_step4_mixture.py \
            --base-model-path "$MVP/checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8" \
            --base-dataset-path "$S/base_r2c" --cont-dataset-path "$CONT" --win-dataset-path "$WIN" \
            --mix-ratios 0.70,0.15,0.15 --output-dir "$OUT" --num-gpus 3 --max-steps 1200 --save-steps 600 --grad-accum 1 \
            --learning-rate 2e-5 --global-batch-size 48
        cmp "$OUT/processor/statistics.json" "$GROOT_CHECKPOINT/statistics.json"
        cmp "$OUT/checkpoint-1200/statistics.json" "$GROOT_CHECKPOINT/statistics.json"
        "$PY" finetune_70k_step4_mixture.py --prepare-modality-wise --tuned-ckpt "$OUT/checkpoint-1200" \
            --alpha-cond 0.58 --alpha-dit 0.45 --out-runtime-file runtime_step4c_clean.txt
        cmp "$(cat runtime_step4c_clean.txt)/statistics.json" "$GROOT_CHECKPOINT/statistics.json"
        ;;
    init)
        rm -rf "$EVAL"
        mkdir -p "$EVAL/logs" "$EVAL/shards"
        ;;
    4090a|4090b)
        ckpt=$(cat runtime_step4c_clean.txt)
        pids=()
        spawn() {
            CUDA_VISIBLE_DEVICES="$1" MUJOCO_EGL_DEVICE_ID="$1" "$PY" -u "$STEP3/run_step3_full36_eval.py" \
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
        "$PY" - <<'PY'
import json
from pathlib import Path
rows = []
for i in range(13):
    rows.extend(map(json.loads, Path(f"shards/shard_{i:02d}.jsonl").read_text().splitlines()))
assert len(rows) == len({(r["task_id"], r["scene_idx"], r["suite"]) for r in rows}) == 1080
rows.sort(key=lambda r: r["job_id"])
baseline = sorted(map(json.loads, Path("../locoman_70k_eval_official_1080.jsonl").open()), key=lambda r: r["job_id"])
for ref, row in zip(baseline, rows, strict=True):
    assert all(row[k] == ref[k] for k in ("task_id", "scene_idx", "suite", "job_id", "shard_idx", "policy_seed", "stance_offset"))
Path("all_1080_results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
PY
        ;;
    *) echo "Usage: $0 build|train|init|4090a|4090b|merge" >&2; exit 1 ;;
esac
