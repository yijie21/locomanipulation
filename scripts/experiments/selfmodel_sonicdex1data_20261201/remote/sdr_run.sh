#!/usr/bin/env bash
# notebook: skip driver of selfmodel_sonicdex1data_20261201's run on another machine (the launch line carries the notebook id)
# D_S's data (SONIC, in place) recollected on the Dex1 body and D_Sx trained with D_S's recipe, on a machine that shares
# /wuji-vefps-D (4090 / 4090b / H20 / H20b) instead of vastgpu. The targeted test stays on vastgpu (its frozen copy, test
# episodes and earlier rows are there): this run ends with the list of files to send back.
# Run from the frozen tree sdr_setup.sh built (R = $O/asrun/code; sdr_env.sh has the paths):
#   bash $RM/sdr_run.sh env                               versions, policy files and scenes against vastgpu's -> logs/env.txt
#   bash $RM/sdr_run.sh smoke                             8 + 4 resets on the Dex1 floor (2 processes, ~3 min) against
#                                                         vastgpu's smoke -> smoke/smoke.txt (and against an earlier
#                                                         smoke of this machine kept as smoke_try<n> -> smoke/repeat.txt)
#   bash $RM/sdr_run.sh collect <data3|data3b> <N> <first> <last>
#                                                         starts shards first..last of N, detached, one process each
#                                                         (nice 10, one thread, CPU only). Needs "ENV OK" and "SMOKE OK".
#                                                         The same command again starts only the shards that are neither
#                                                         finished nor running: this is how a killed collection resumes.
#                                                         N is fixed by the first call. Several machines may each take a
#                                                         range of the same N (they write the same directory on vePFS).
#   bash $RM/sdr_run.sh chain                             waits for every shard of both parts (exit 0), then merge, check,
#                                                         summary (both checks, fell + lost <= 20 %), D_Sx (t3b_mid, sd_mid,
#                                                         the two checks, t3b_train E3_ensemble seed 0 frac 1), sd_eval on
#                                                         the new data, return.list / return.md5; "DONE" in logs/run.log.
#                                                         Run it detached; the same command again resumes.
#   bash $RM/sdr_run.sh status                            read only: "<resets done> 45000", then where things stand
# Environment: SDR_GPU (the training card; default: the card with the most free memory, >= 8 GB), SDR_FORCE=1 (collect:
# also restart shards another host started), tests only: SDR_LIMIT (resets a shard), SDR_ITERS, SDR_D3 / SDR_D3B, SDR_TEST=1.
# Log: $O/logs/run.log; a shard: logs/<part>_w<k>.{log,pid,exit,start,end}.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
. $HERE/sdr_env.sh || exit 2
[ "$HERE" -ef "$RM" ] || { echo "run the frozen tree's copy: bash $RM/sdr_run.sh ... (sdr_setup.sh builds it)"; exit 2; }
cd $R || exit 2
mkdir -p $O/logs
log() { echo "$(date -u +%FT%TZ) $*" | tee -a $O/logs/run.log; }
die() { log "FAIL $*"; exit 2; }
HOST=$(hostname)

driven() { # driven <part>: resets driven so far (the last "k/n resets" of every shard log)
  local c=0 f k
  for f in $O/logs/${1}_w*.log; do
    [ -f "$f" ] || continue
    k=$(grep -oE '[0-9]+/[0-9]+ resets' "$f" | tail -1 | cut -d/ -f1)
    c=$((c + ${k:-0}))
  done
  echo $c
}
shards() { # shards <part> -> "<N> <exit 0> <other exit> <running here> <not started or dead>"
  local m=$1 N k e ok=0 bad=0 run=0 idle=0 ph pp
  N=$(cat $O/logs/$m.shards 2> /dev/null) || { echo "0 0 0 0 0"; return; }
  for k in $(seq 0 $((N - 1))); do
    if [ -f $O/logs/${m}_w$k.exit ]; then
      e=$(cat $O/logs/${m}_w$k.exit)
      if [ "$e" = 0 ]; then ok=$((ok + 1)); else bad=$((bad + 1)); fi
    elif [ -f $O/logs/${m}_w$k.pid ]; then
      read -r ph pp < $O/logs/${m}_w$k.pid
      if [ "$ph" != "$HOST" ] || kill -0 "$pp" 2> /dev/null; then run=$((run + 1)); else idle=$((idle + 1)); fi
    else
      idle=$((idle + 1))
    fi
  done
  echo "$N $ok $bad $run $idle"
}
status_line() {
  local m o=""
  for m in data3 data3b; do
    read -r N ok bad run idle <<< "$(shards $m)"
    o="$o$m $(driven $m)/$(part $m | cut -d' ' -f1) resets, shards: $ok/$N done, $run running, $bad failed, $idle not running; "
  done
  echo "$o"
}

case ${1:-} in
  env)
    env $DRIVE_ENV $PY $RM/sdr_check.py env 2>&1 | grep -v Warn | tee $O/logs/env.txt
    grep -q "^ENV OK" $O/logs/env.txt || exit 1
    echo "next: bash $RM/sdr_run.sh smoke"
    ;;
  smoke)
    grep -q "^ENV OK" $O/logs/env.txt 2> /dev/null || { echo "run 'env' first (it must end with ENV OK)"; exit 2; }
    SM=$O/smoke
    if [ ! -f $SM/done ]; then
      rm -rf $SM
      mkdir -p $SM
      for m in data3 data3b; do
        read -r n s i bf <<< "$(part $m)"
        lim=8
        [ $m = data3b ] && lim=4
        (
          env $DRIVE_ENV nice -n 10 $PY $C drive $RULE $bf --out $SM/$m --resets $n --seed $s --id0 $i --shards 12 --shard 0 --limit $lim > $SM/$m.log 2>&1
          echo $? > $SM/$m.exit
        ) &
      done
      wait
      for m in data3 data3b; do
        [ "$(cat $SM/$m.exit)" = 0 ] || { echo "FAIL: the $m smoke exited $(cat $SM/$m.exit); the end of $SM/$m.log:"; grep -v Warn $SM/$m.log | tail -n 15; exit 1; }
        echo "$m: $(grep -E '[0-9]+/[0-9]+ resets' $SM/$m.log | tail -n 1)"
      done
      touch $SM/done
    fi
    env $DRIVE_ENV $PY $RM/sdr_check.py smoke $SM 2>&1 | grep -v Warn | tee $SM/smoke.txt
    # an earlier smoke of this machine kept as smoke_try<n>: does the machine repeat itself? (INFO lines, not a gate)
    for prev in $O/smoke_try*; do
      [ -d "$prev/data3" ] && env $DRIVE_ENV $PY $RM/sdr_check.py repeat $SM $prev 2>&1 | grep "^INFO" | sed "s#^INFO#INFO ($(basename $prev))#" | tee -a $SM/repeat.txt
    done
    grep -q "^SMOKE OK" $SM/smoke.txt || exit 1
    echo "next: bash $RM/sdr_run.sh collect data3 <N3> 0 <N3-1>; bash $RM/sdr_run.sh collect data3b <N3B> 0 <N3B-1>; then chain"
    ;;
  collect)
    m=${2:-} N=${3:-} a=${4:-} b=${5:-}
    p=$(part "$m") || { echo "usage: sdr_run.sh collect <data3|data3b> <N> <first> <last>"; exit 2; }
    read -r n s i bf <<< "$p"
    [ -n "$N" ] && [ -n "$a" ] && [ -n "$b" ] && [ "$a" -ge 0 ] && [ "$b" -lt "$N" ] && [ "$a" -le "$b" ] || { echo "usage: sdr_run.sh collect <data3|data3b> <N> <first> <last>"; exit 2; }
    grep -q "^ENV OK" $O/logs/env.txt 2> /dev/null && grep -q "^SMOKE OK" $O/smoke/smoke.txt 2> /dev/null || { echo "run 'env' and 'smoke' first (ENV OK, SMOKE OK)"; exit 2; }
    [ ! -f $O/logs/finished ] || { echo "the collection is finished (logs/finished)"; exit 2; }
    if [ -f $O/logs/$m.shards ]; then
      [ "$(cat $O/logs/$m.shards)" = "$N" ] || { echo "$m was started with $(cat $O/logs/$m.shards) shards: the shard count cannot change"; exit 2; }
    else
      echo $N > $O/logs/$m.shards
    fi
    started=0
    for k in $(seq $a $b); do
      lg=$O/logs/${m}_w$k
      [ "$(cat $lg.exit 2> /dev/null)" = 0 ] && continue
      if [ -f $lg.pid ] && [ ! -f $lg.exit ]; then
        read -r ph pp < $lg.pid
        if [ "$ph" != "$HOST" ]; then
          [ -n "${SDR_FORCE:-}" ] || { echo "shard $k was started on $ph: left alone (SDR_FORCE=1 restarts it here, only when that machine's processes are gone)"; continue; }
        elif kill -0 "$pp" 2> /dev/null; then
          continue
        fi
      fi
      rm -f $lg.exit $lg.end
      setsid nohup bash -c "echo $HOST \$\$ > $lg.pid; date -u +%FT%TZ >> $lg.start; env $DRIVE_ENV nice -n 10 $PY $C drive $RULE $bf --out $O/$m --resets $n --seed $s --id0 $i --shards $N --shard $k ${SDR_LIMIT:+--limit $SDR_LIMIT} >> $lg.log 2>&1; echo \$? > $lg.exit; date -u +%FT%TZ > $lg.end" > /dev/null 2>&1 < /dev/null &
      started=$((started + 1))
    done
    log "collect $m: shards $a-$b of $N on $HOST, $started started${SDR_LIMIT:+ (TEST: $SDR_LIMIT resets a shard)}"
    ;;
  status)
    echo "$(($(driven data3) + $(driven data3b))) 45000"
    status_line
    grep -E "FAIL|DONE|train|offline|checks passed|chain" $O/logs/run.log 2> /dev/null | tail -n 4
    ;;
  chain)
    log "chain start on $HOST; commit $(cat $O/asrun/COMMIT); profile $SDR_PROFILE"
    (cd $R && md5sum -c --quiet ../CODE_MD5) || die "the frozen tree changed (asrun/CODE_MD5)"
    # 1. the collection ------------------------------------------------------------------------------------------------
    if [ ! -f $O/logs/finished ]; then
      t=0
      while true; do
        left=0 failed=0 alive=0
        for m in data3 data3b; do
          read -r N ok bad run idle <<< "$(shards $m)"
          [ "$N" -gt 0 ] && [ "$ok" = "$N" ] || left=1
          failed=$((failed + bad))
          alive=$((alive + run))
        done
        [ $failed = 0 ] || die "$failed shards exited nonzero ($(grep -L '^0$' $O/logs/data3*_w*.exit | xargs -n 1 basename | tr '\n' ' ')): read their logs, run 'collect' again for them, then 'chain'"
        [ $left = 0 ] && break
        [ $((t % 6)) = 0 ] && log "waiting: $(status_line)"
        [ $alive = 0 ] && [ $((t % 6)) = 0 ] && log "NOTHING IS RUNNING: start the missing shards with 'collect' (the same N); the chain keeps waiting"
        t=$((t + 1))
        sleep 300
      done
      log "every shard exited 0: $(status_line)"
      for m in data3 data3b; do
        read -r n s i bf <<< "$(part $m)"
        env SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C merge --out $O/$m > $O/$m/merge.txt 2>&1 || die "merge $m (see $O/$m/merge.txt)"
        env SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C check --out $O/$m $bf > $O/$m/check.txt 2>&1
        env SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C summary --out $O/$m $bf > $O/$m/summary.txt 2>&1
        fl=$(grep -oE "fell\+lost [0-9.]+ %" $O/$m/summary.txt | head -n 1 | grep -oE "[0-9.]+")
        log "$m: $(grep -v Warn $O/$m/summary.txt | head -n 2 | tr -s ' ' | tr '\n' ';')"
        if [ -z "${SDR_TEST:-}" ]; then
          grep -q "^CHECK PASSED" $O/$m/check.txt && grep -q "^SIMPLE CHECK PASSED" $O/$m/check.txt || die "check $m: $(grep -c FAIL $O/$m/check.txt) FAIL lines in $O/$m/check.txt (gate 1: stop, do not train)"
          [ -n "$fl" ] || die "no 'fell+lost' in $O/$m/summary.txt"
          awk "BEGIN { exit !($fl > 20) }" && die "gate 1: $m fell + lost $fl % > 20 % (stop, do not train)"
          log "$m: both checks passed; fell + lost $fl %"
        fi
      done
      touch $O/logs/finished
    fi
    # 2. D_Sx: D_S's training (ssv_train.sh / ssd_train.sh) ---------------------------------------------------------------
    T3B=$S/selfmodel_train3b_20261125 E=$S/selfmodel_simpledata_20261126
    [ "$(md5sum < $T3B/t3b_train.py | cut -c1-8)" = c7ecf581 ] && [ "$(md5sum < $T3B/t3b_mid.py | cut -c1-8)" = 6a39671c ] || die "train3b md5"
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1
    unset REACHWM_X0_REF REACHWM_WALKED0
    OUT=$O/train D3=${SDR_D3:-$O/data3/data/all.npz} D3B=${SDR_D3B:-$O/data3b/data/all.npz}
    mkdir -p $OUT/logs
    MODEL=$OUT/models_DSx_s0/E3_ensemble_f1
    G=${SDR_GPU:-}
    until [ -n "$G" ]; do
      read -r g f <<< "$(nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits | awk -F', ' '{ f = $2 - $3; if (f > b) { b = f; g = $1 } } END { print g, b }')"
      if [ "${f:-0}" -ge 8000 ]; then G=$g; else log "no card with 8 GB free, waiting"; sleep 120; fi
    done
    if [ ! -f $MODEL/model.pt ]; then
      unset REACHWM_FDVEL # the mid files and their checks run with it off
      nice -n 10 $PY $T3B/t3b_mid.py --backend sonic --data3 $D3 --data3b $D3B --out $OUT/mid_t3b > $OUT/logs/mid_t3b.log 2>&1 || die "t3b_mid (see $OUT/logs/mid_t3b.log)"
      nice -n 10 $PY $E/sd_mid.py --backend sonic --data3 $D3 --data3b $D3B --out $OUT/data > $OUT/logs/mid.log 2>&1 || die "sd_mid (see $OUT/logs/mid.log)"
      grep -h "MID CHECKS" $OUT/logs/mid_t3b.log $OUT/logs/mid.log | tee -a $O/logs/run.log
      nice -n 10 $PY $E/sd_mid_check.py --old $OUT/mid_t3b --new $OUT/data --data3 $D3 --data3b $D3B > $OUT/logs/mid_check.log 2>&1 || die "mid check (see $OUT/logs/mid_check.log)"
      grep -v Warn $OUT/logs/mid_check.log | tail -n 3 | tee -a $O/logs/run.log
      MID=$OUT/data/mid_data3.npz,$OUT/data/mid_data3b.npz
      nice -n 10 $PY $E/sd_split_check.py --data3 $D3 --data3b $D3B --mid $MID > $OUT/logs/split_check.log 2>&1 || die "split check (see $OUT/logs/split_check.log)"
      log "$(tail -n 1 $OUT/logs/split_check.log)"
      export REACHWM_FDVEL=1
      log "train D_Sx on card $G${SDR_ITERS:+ (TEST: $SDR_ITERS iterations)}"
      CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $T3B/t3b_train.py E3_ensemble --seed 0 --frac 1 ${SDR_ITERS:+--iters $SDR_ITERS} --data $D3,$D3B,$MID --out-root $OUT/models_DSx_s0 \
        > $OUT/logs/train_DSx.log 2>&1 || die "train D_Sx (see $OUT/logs/train_DSx.log)"
      grep -h "best val" $OUT/logs/train_DSx.log | tee -a $O/logs/run.log
    fi
    export REACHWM_FDVEL=1
    # 3. D_Sx on its own data (the comparison with D_S and the targeted test run on vastgpu) -----------------------------------
    if [ ! -s $OUT/eval_dex1.txt ]; then
      CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $E/sd_eval.py --models $OUT/models_DSx_s0 --data3 $D3 --data3b $D3B --json $OUT/eval_dex1.json > $OUT/eval_dex1.raw 2>&1 || die "eval (see $OUT/eval_dex1.raw)"
      grep -v Warn $OUT/eval_dex1.raw > $OUT/eval_dex1.txt
    fi
    log "offline, D = D_Sx on its own Dex1 data: $(grep 'SIMPLE val' $OUT/eval_dex1.txt | head -n 1)"
    # 4. what goes back to vastgpu ---------------------------------------------------------------------------------------------
    cd $O || die "cd $O"
    {
      for m in data3 data3b; do
        [ -n "${SDR_D3:-}" ] || echo $m/data/all.npz
        ls $m/merge.txt $m/check.txt $m/summary.txt $m/run.json 2> /dev/null
      done
      find train/models_DSx_s0 train/logs -type f
      ls train/eval_dex1.txt train/eval_dex1.json logs/run.log logs/env.txt logs/data3.shards logs/data3b.shards smoke/smoke.txt asrun/COMMIT 2> /dev/null
    } | sort > return.list
    xargs md5sum < return.list > return.md5 || die "return.md5"
    log "return: $(wc -l < return.list) files, $(xargs du -cb < return.list | tail -n 1 | awk '{ printf "%.2f GB", $1 / 1e9 }') (return.list, return.md5 in $O)"
    log "DONE"
    ;;
  *)
    sed -n '2,31p' "${BASH_SOURCE[0]}"
    exit 2
    ;;
esac
