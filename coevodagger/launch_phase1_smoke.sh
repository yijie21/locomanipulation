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
shift
case "$mode" in
    eval_4090b) [[ $(hostname) == di-20261125134836-df8vq ]] ;;
    *) [[ $(hostname) == di-20261118145956-zf4sr ]] ;;
esac
case "$mode" in
    det_test)
        "$PY" -m coevodagger.det_snapshot "$@"
        ;;
    build)
        "$PY" -m coevodagger.build_student_dataset --build-base-subset --out-dir "$S/base" "$@"
        ;;
    lora_smoke)
        "$PY" -m coevodagger.finetune_coevodagger --mode smoke_local_gpu --num-gpus 1 \
            --base-dataset-path "$S/base" --output-dir "$S/smoke"
        ;;
    train)
        export CUDA_VISIBLE_DEVICES=1,2,3
        "$H/.venv/bin/torchrun" --nproc_per_node=3 --master_port=29593 -m coevodagger.finetune_coevodagger \
            --mode train --base-dataset-path "$S/base" --corr-dataset-path "$S/corr" --output-dir "$S/train" "$@"
        ;;
    prepare_wise)
        "$PY" -m coevodagger.finetune_coevodagger --mode prepare_wise --output-dir "$S/merged" \
            --out-runtime-file "$S/runtime.txt" "$@"
        ;;
    eval_4090a|eval_4090b)
        if [[ $mode == eval_4090a ]]; then
            gpus=(1 1 2 2 3 3)
            shard=0
        else
            gpus=(0 0 1 1)
            shard=6
        fi
        runtime=$(cat runtime.txt)
        pids=()
        for gpu in "${gpus[@]}"; do
            CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" "$PY" -m coevodagger.eval_subset \
                --runtime-ckpt "$runtime" --out-dir "$S/eval" --num-shards 10 --shard-idx "$shard" "$@" &
            pids+=("$!")
            shard=$((shard+1))
        done
        rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
        exit "$rc"
        ;;
    merge) "$PY" -m coevodagger.eval_subset --merge --out-dir "$S/eval" --num-shards 10 "$@" ;;
    *) echo "Expected det_test, build, lora_smoke, train, prepare_wise, eval_4090a, eval_4090b or merge" >&2; exit 1 ;;
esac
