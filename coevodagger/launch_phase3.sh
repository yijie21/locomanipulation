#!/usr/bin/env bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
export NCCL_COMM_BLOCKING=1 TORCH_NCCL_USE_COMM_NONBLOCKING=0
REF="${REF:-/wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/e1e_70000_20261212}"
cd "$REF"
source env.sh
S="${S:-$MVP/coevodagger_20261215}"
cd "$S"
export PYTHONPATH="$S:$PYTHONPATH"
mode=$1
round=$2
shift 2
[[ $round =~ ^[1-9][0-9]*$ ]]
R="$S/round$round"
prev=$((round-1))
library=()
if (( prev )); then library=(--library-in "$S/library_v$prev.json"); fi
case "$mode" in
    harvest_4090b|eval_4090b) [[ $(hostname) == di-20261125134836-df8vq ]] ;;
    *) [[ $(hostname) == di-20261118145956-zf4sr ]] ;;
esac

case "$mode" in
    harvest_4090a|harvest_4090b)
        if [[ $mode == harvest_4090a ]]; then
            gpus=(1 1 2 2 3); shard=0; vlm=3
        else
            gpus=(0 0 1); shard=5; vlm=1
        fi
        runtime="$MVP/checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8"
        if (( prev )); then runtime=$(cat "$S/round$prev/runtime.txt"); fi
        mkdir -p "$R"
        health=http://127.0.0.1:18833/health
        if curl --max-time 3 --noproxy '*' -s "$health" >/dev/null; then echo "Port 18833 occupied" >&2; exit 1; fi
        CUDA_VISIBLE_DEVICES="$vlm" "$PY" -u "$MVP/code_v5_36tasks/cosmos_vlm_server.py" \
            --port 18833 --device cuda:0 >"$R/$mode.log" 2>&1 &
        server=$!
        trap 'kill "$server"; wait "$server" || [[ $? == 143 ]]' EXIT
        until curl --max-time 3 --noproxy '*' -fs "$health" >/dev/null; do
            kill -0 "$server"
            (( SECONDS < 600 ))
            sleep 2
        done
        cmd=(coevodagger.harvest_coevodagger --round-idx "$round" --out-dir "$R" --num-shards 8
             --wb-basis-npz "$S/basis/wholebody_empirical_basis_v2.npz"
             --risk-ckpt "$S/phase2/risk/risk_best.pt" --enable-sam3 "${library[@]}")
        ;;
    eval_4090a|eval_4090b)
        if [[ $mode == eval_4090a ]]; then
            gpus=(1 1 2 2 3 3); shard=0
        else
            gpus=(0 0 1 1); shard=6
        fi
        runtime=$(cat "$R/runtime.txt")
        cmd=(coevodagger.eval_subset --out-dir "$R/eval" --num-shards 10)
        ;;
    evolve_teacher)
        exec "$PY" -m coevodagger.teacher_evolution "${library[@]}" --trees-dir "$R/trees" \
            --library-out "$S/library_v$round.json" "$@" ;;
    build_round)
        roots=()
        for ((i=1; i<=round; i++)); do roots+=("$S/round$i/rescued"); done
        exec "$PY" -m coevodagger.build_student_dataset --targets-only --out-dir "$R/corr" \
            --harvest-roots "${roots[@]}" "$@" ;;
    train_round)
        export CUDA_VISIBLE_DEVICES=1,2,3
        exec "$H/.venv/bin/torchrun" --nproc_per_node=3 --master_port=29595 -m coevodagger.finetune_coevodagger \
            --mode train --base-dataset-path "${BASE_DATASET:-$S/phase2/onpolicy_base}" --corr-dataset-path "$R/corr" \
            --output-dir "$R/train" "$@" ;;
    prepare_wise)
        exec "$PY" -m coevodagger.finetune_coevodagger --mode prepare_wise --output-dir "$R/merged" \
            --tuned-ckpt "$R/train/checkpoint-1200" --out-runtime-file "$R/runtime.txt" "$@" ;;
    merge)
        exec "$PY" -m coevodagger.eval_subset --merge --out-dir "$R/eval" --num-shards 10 "$@" ;;
    *) echo "Unknown mode $mode" >&2; exit 1 ;;
esac

pids=()
for gpu in "${gpus[@]}"; do
    CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" "$PY" -m "${cmd[@]}" \
        --runtime-ckpt "$runtime" --shard-idx "$shard" "$@" &
    pids+=("$!")
    shard=$((shard+1))
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit "$rc"
