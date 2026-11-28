#!/usr/bin/env bash
# notebook: selfmodel_simpledata_vastgpu_20261127
# The formal collection on vastgpu, from the private frozen copy (asrun/repo, checked against asrun/CODE_MD5):
#   sdv_formal.sh <shards N> <first shard> <last shard>     # one process per shard in [first, last]
#   sdv_formal.sh finish <shards N>                          # once every shard has logs/done_<k>: merge, check, summary
# Each process runs its data3 shard (30000 resets over N shards), then the same-numbered data3b shard (15000 over N),
# nice 10, one thread, CPU only; exit codes in logs/done_<k>. sc_collect resumes a shard from its own records, so a
# killed shard is restarted with the same command. Progress: logs/run.log.
set -uo pipefail
B=/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata_vastgpu_20261127
A=$B/asrun/repo
cd $A || exit 2
export SX_REPO=$A LOCO_REPO=$A OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=src \
  LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
PY=$A/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
C=scripts/experiments/selfmodel_simplecollect_20261126/sc_collect.py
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
log "start shards $K0-$K1 of $N (data3 30000 / data3b 15000 resets), code $(cd $B/asrun && md5sum CODE_MD5 | cut -c1-8)"
for k in $(seq $K0 $K1); do
  (
    nice -n 10 $PY $C drive --controller scalebfm --out $B/data3 --resets 30000 --shards $N --shard $k >> $B/logs/d3_w$k.log 2>&1
    e1=$?
    nice -n 10 $PY $C drive --controller scalebfm --b --out $B/data3b --resets 15000 --shards $N --shard $k >> $B/logs/d3b_w$k.log 2>&1
    e2=$?
    echo "$e1 $e2" > $B/logs/done_$k
    log "shard $k: data3 exit $e1, data3b exit $e2"
  ) &
done
wait
