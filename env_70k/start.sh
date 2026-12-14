#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source env.sh
test -s smoke.json
case "$(hostname)" in
 di-20261118145956-zf4sr) ids="1 2 3"; rank=0 ;;
 di-20261125134836-df8vq) ids="1"; rank=6 ;;
 *) exit 1;;
esac
for gpu in $ids; do
 free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
 test "$free" -gt 18500
 for n in 1 2; do
  tag=locoman_70000_$rank
  CUDA_VISIBLE_DEVICES=$gpu MUJOCO_EGL_DEVICE_ID=$gpu nohup timeout -k 30 7200 "$PY" -u worker.py "$rank" >>"logs/$tag.log" 2>&1 </dev/null &
  echo "$tag $(hostname) $gpu $!" | tee -a "logs/launch_$(hostname)"
  rank=$((rank+1))
 done
done
