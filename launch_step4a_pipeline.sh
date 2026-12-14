#!/usr/bin/env bash
set -euo pipefail
cd /wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/e1e_70000_20261212
source env.sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
S="$MVP/rsi_70k_step4_20261214"
ROOTS="$MVP/rsi_70k_step2_20261214,$MVP/rsi_70k_step3_full_20261214"
CONT="$MVP/datasets/locoman_step4_r1_cont"
WIN="$MVP/datasets/locoman_step4_r1_win"
OUT="$MVP/checkpoints/vla_70k_step4_r1"
cd "$S"
mkdir -p logs

case "$1" in
    basis)
        "$PY" -u build_wholebody_basis_v2.py
        ;;
    prior)
        "$PY" distill_manifold_prior.py
        "$PY" - <<'PY'
import mujoco
from locoman_36tasks_env import FAST_LOCOMAN_REPO, get_disjoint_36_manifest
from eval.sync_eval_mujoco_gr00t.scoring import checker_for
tid = "Bimanual-Coordination/task1"
entry = get_disjoint_36_manifest()[tid][1]
model = mujoco.MjModel.from_xml_path(str(FAST_LOCOMAN_REPO / "data" / entry["xml_rel_to_data"]))
checker_for(tid)(model, hold_seconds=0.0)
mujoco.mj_saveModel(model, "raw__Bimanual-Coordination__task1.mjb")
PY
        ;;
    streams)
        "$PY" build_step4_driftfree_streams.py --harvest-roots "$ROOTS" \
            --out-cont-dir "$CONT" --out-win-dir "$WIN" --summary-out streams_r1.json
        ;;
    train)
        export CUDA_VISIBLE_DEVICES=1,2,3 OMP_NUM_THREADS=4 NCCL_COMM_BLOCKING=1 TORCH_NCCL_USE_COMM_NONBLOCKING=0
        # GR00T refreshes stats in place. Keep those writes private to this run.
        base="$MVP/datasets/locoman_36tasks_base"
        mkdir -p base_r1/meta
        ln -sfn "$base/data" "$base/videos" base_r1/
        cp "$base"/meta/{info.json,episodes.jsonl,modality.json,tasks.jsonl,stats.json,relative_stats.json} base_r1/meta/
        "$H/.venv/bin/torchrun" --nproc_per_node=3 --master_port=29584 finetune_70k_step4_mixture.py \
            --base-model-path "$MVP/checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8" \
            --base-dataset-path "$S/base_r1" --cont-dataset-path "$CONT" --win-dataset-path "$WIN" \
            --mix-ratios 0.50,0.25,0.25 --output-dir "$OUT" --num-gpus 3 --max-steps 1200 --save-steps 600 \
            --learning-rate 2e-5 --global-batch-size 48
        cmp "$OUT/checkpoint-1200/statistics.json" "$GROOT_CHECKPOINT/statistics.json"
        echo STATS_PINNED_BIT_EXACT_OK
        "$PY" finetune_70k_step4_mixture.py --prepare-modality-wise --tuned-ckpt "$OUT/checkpoint-1200" \
            --alpha-cond 0.80 --alpha-dit 0.45 --out-runtime-file runtime_step4_r1.txt
        cmp "$(cat runtime_step4_r1.txt)/statistics.json" "$GROOT_CHECKPOINT/statistics.json"
        ;;
    4090a|4090b)
        runtime=$(cat runtime_step4_r1.txt)
        vlm=3
        if [[ $1 == 4090b ]]; then vlm=1; fi
        CUDA_VISIBLE_DEVICES="$vlm" "$PY" -u "$MVP/code_v5_36tasks/cosmos_vlm_server.py" \
            --port 18833 --device cuda:0 > "logs/vlm_$1.log" 2>&1 &
        server=$!
        trap 'kill "$server"; wait "$server" || [[ $? == 143 ]]' EXIT
        curl --noproxy '*' -fsS --retry-connrefused --retry 45 --retry-delay 1 --max-time 2 http://127.0.0.1:18833/health
        pids=()
        spawn() {
            local gpu=$1 name=$2
            shift 2
            CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" "$PY" -u harvest_70k_step4.py \
                --runtime-ckpt "$runtime" --job-queue "$@" > "logs/queue_$name.log" 2>&1 &
            pids+=("$!")
            echo "Queue $name PID $! GPU $gpu $*"
        }
        if [[ $1 == 4090a ]]; then
            spawn 1 A Long-Horizon-Execution/task4
            spawn 1 B Long-Horizon-Execution/task1
            spawn 1 C Long-Horizon-Execution/task2
            spawn 2 D Long-Horizon-Execution/task5
            spawn 2 E Postural-Adaptation/task1 Lower-Body-Control/task3
            spawn 2 F Postural-Adaptation/task5 Upper-Body-Manipulation/task2
            spawn 3 G Long-Horizon-Execution/task3 Whole-Body-Coordination/task2 Bimanual-Coordination/task3 Upper-Body-Manipulation/task5
        else
            spawn 0 H Bimanual-Coordination/task1 Whole-Body-Coordination/task1 Upper-Body-Manipulation/task6
            spawn 0 I Bimanual-Coordination/task2 Upper-Body-Manipulation/task1 Upper-Body-Manipulation/task4
            spawn 1 J Postural-Adaptation/task6 Long-Horizon-Execution/task6 Postural-Adaptation/task3 Bimanual-Coordination/task5 Lower-Body-Control/task2
        fi
        rc=0
        for pid in "${pids[@]}"; do
            if wait "$pid"; then echo "$pid exited 0"; else rc=$?; echo "$pid failed $rc" >&2; fi
        done
        exit "$rc"
        ;;
    summary)
        "$PY" build_step4_driftfree_streams.py --harvest-roots "$ROOTS,$S" --summary-out combined.json
        "$PY" - "$ROOTS" <<'PY'
import sys
import json
from collections import Counter
from pathlib import Path
summary = json.loads(Path("combined.json").read_text())
summary["round1"] = json.loads(Path("streams_r1.json").read_text())
seen = set()
r1_runs = 0
for root in sys.argv[1].split(","):
    for path in Path(root).glob("harvest_*/metrics.jsonl"):
        for r in map(json.loads, path.open()):
            r1_runs += 1
            seen.add((r["task_id"], r["scene_idx"], r["suite"], 0))
summary["round1"]["episodes"] = r1_runs
round2 = {}
for path in sorted(Path(".").glob("harvest_*/metrics.jsonl")):
    rows = list(map(json.loads, path.open()))
    tid = rows[0]["task_id"]
    assert len(rows) == 24
    for r in rows:
        key = (r["task_id"], r["scene_idx"], r["suite"].split("_")[0], r["pert_seed"])
        assert key not in seen and key[0] == tid
        seen.add(key)
    saved = [r for r in rows if r["accepted_for_train"]]
    assert len(saved) == len(list(path.parent.glob("rescued/*.pkl")))
    round2[tid] = dict(episodes=len(rows), pure_success=sum(r["pure_success"] for r in rows),
                       saved=len(saved), winners=Counter(r["win_label"] for r in saved))
assert len(round2) == 23
summary["below_20_continuations"] = [t for t in round2 if summary["tasks"][t]["cont"] < 20]
summary["round2"] = dict(pure_success=sum(v["pure_success"] for v in round2.values()),
                         episodes=sum(v["episodes"] for v in round2.values()),
                         saved=sum(v["saved"] for v in round2.values()), tasks=round2)
summary["episodes"] = r1_runs + summary["round2"]["episodes"]
Path("step4_r2_harvest_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
        ;;
    *) echo "Usage: $0 basis|prior|streams|train|4090a|4090b|summary" >&2; exit 1 ;;
esac
