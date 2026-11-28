#!/usr/bin/env bash
# notebook: selfmodel_simplesonicdata_vastgpu_20261128
# SONIC data from scratch on vastgpu (11-26 recipe: in place, settle 5 cm/s, max 6 s, hold 7.5 s; ids and seeds as 11-26),
# from the ScaleBFM collection's frozen copy (its sc_collect.py is 11-26's, md5 7b011795), CODE_MD5 checked.
#   ssv_collect.sh <shards N> <first shard> <last shard>   # one process per shard: its data3 part, then its data3b part
#   ssv_collect.sh finish <shards N>                        # once every shard has logs/done_<k>: merge, check, summary
# nice 10, one thread, CPU only, NUMPY_MADVISE_HUGEPAGE=0; a killed shard resumes with the same command. Log: logs/run.log.
set -uo pipefail
B1=/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata_vastgpu_20261127
B=/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simplesonicdata_vastgpu_20261128
A=$B1/asrun/repo
cd $A || exit 2
export SX_REPO=$A LOCO_REPO=$A OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=src NUMPY_MADVISE_HUGEPAGE=0 \
  REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 SX_BFM_DEVICE=cpu \
  LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
PY=$A/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
C=scripts/experiments/selfmodel_simplecollect_20261126/sc_collect.py
RULE="--controller sonic --no-walk --settle-v 0.05 --settle-max-s 6 --hold-s 7.5"  # 11-26 (user: in place, 5 cm/s)
mkdir -p $B/logs $B/data3 $B/data3b
log() { echo "$(date -u +%FT%TZ) $*" >> $B/logs/run.log; }
(cd $A && md5sum -c --quiet ../CODE_MD5) || { log "FAIL: asrun/repo differs from CODE_MD5"; exit 2; }
if [ "$1" = finish ]; then
  N=$2
  for k in $(seq 0 $((N - 1))); do
    [ -f $B/logs/done_$k ] || { log "FAIL finish: shard $k has no done file"; exit 2; }
    [ "$(cat $B/logs/done_$k)" = "0 0" ] || { log "FAIL finish: shard $k exits $(cat $B/logs/done_$k)"; exit 2; }
  done
  for m in data3 data3b; do
    b=$([ $m = data3b ] && echo --b)
    nice -n 10 $PY $C merge --out $B/$m > $B/$m/merge.txt 2>&1 || { log "FAIL merge $m"; exit 2; }
    nice -n 10 $PY $C check --out $B/$m $b > $B/$m/check.txt 2>&1
    nice -n 10 $PY $C summary --out $B/$m $b > $B/$m/summary.txt 2>&1
    log "$m: $(grep -cE '^(CHECK PASSED|SIMPLE CHECK PASSED)' $B/$m/check.txt) of 2 checks passed"
  done
  touch $B/logs/finished
  log "finished"
  exit 0
fi
N=$1 K0=$2 K1=$3
log "start shards $K0-$K1 of $N (SONIC, data3 30000 / data3b 15000 resets), code $(cd $B1/asrun && md5sum CODE_MD5 | cut -c1-8)"
for k in $(seq $K0 $K1); do
  (
    nice -n 10 $PY $C drive $RULE --out $B/data3 --resets 30000 --seed 142000000 --id0 140000000 \
      --shards $N --shard $k >> $B/logs/d3_w$k.log 2>&1
    e1=$?
    nice -n 10 $PY $C drive $RULE --b --out $B/data3b --resets 15000 --seed 143000000 --id0 141000000 \
      --shards $N --shard $k >> $B/logs/d3b_w$k.log 2>&1
    e2=$?
    echo "$e1 $e2" > $B/logs/done_$k
    log "shard $k: data3 exit $e1, data3b exit $e2"
  ) &
done
wait
