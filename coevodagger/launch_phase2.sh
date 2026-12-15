#!/usr/bin/env bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1
REF="${REF:-/wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/e1e_70000_20261212}"
cd "$REF"
source env.sh
S="${S:-$MVP/coevodagger_20261215}"
cd "$S"
export PYTHONPATH="$S:$PYTHONPATH"
out="$S/phase2"
mode=$1
shift
if [[ $mode == collect_4090b ]]; then
    [[ $(hostname) == di-20261125134836-df8vq ]]
    gpus=(0 0 1 1)
    shard=6
else
    [[ $(hostname) == di-20261118145956-zf4sr ]]
    gpus=(1 1 2 2 3 3)
    shard=0
fi
case "$mode" in
    collect_4090a|collect_4090b)
        pids=()
        for gpu in "${gpus[@]}"; do
            CUDA_VISIBLE_DEVICES="$gpu" MUJOCO_EGL_DEVICE_ID="$gpu" "$PY" -m coevodagger.collect_base_and_mc \
                --out-dir "$out" --num-shards 10 --shard-idx "$shard" "$@" &
            pids+=("$!")
            shard=$((shard+1))
        done
        rc=0
        for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
        exit "$rc"
        ;;
    build_base)
        "$PY" -m coevodagger.collect_base_and_mc --out-dir "$out" --build-onpolicy-base \
            --out-base-dir "$out/onpolicy_base"
        ;;
    train_risk)
        "$PY" -m coevodagger.train_risk_predictor --mc-dir "$out/mc_shards" --out-dir "$out/risk" --device cuda "$@"
        ;;
    *) echo "Expected collect_4090a, collect_4090b, build_base or train_risk" >&2; exit 1 ;;
esac
