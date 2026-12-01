#!/usr/bin/env bash
# notebook: skip driver of selfmodel_sonicdex1data_20261201 (the launch line carries the notebook id)
# D_S's data (SONIC, in place) recollected on the Dex1 body, D_Sx trained with D_S's recipe, then compared offline and on the
# targeted test. User 12-01: no SONIC mass diagnostic; start after the queued ScaleBFM Dex1 run (selfmodel_dex1data_20261201).
# Re-running the same command resumes: finished phases are skipped (collection by shard, the rest by their outputs).
#   0. wait     until the ScaleBFM Dex1 run's log says DONE; check both frozen copies' CODE_MD5
#   1. collect  $A = the ScaleBFM Dex1 run's collection copy (D_S's 11-27 frozen copy + the SX_SCENE switch + the Dex1 floor),
#               SX_SCENE=simple_g1_dex1, D_S's rule (in place, settle 5 cm/s, max 6 s, hold 7.5 s), 12 shards, each:
#               data3 (30000, seed 142000000, id0 140000000) then data3b (15000, 143000000 / 141000000): D_S's draws
#   2. finish   merge, check, summary of both parts (both checks must pass)
#   3. train    D_S's ssv_train phases: t3b_mid + sd_mid (--backend sonic, FDVEL off), sd_mid_check, sd_split_check;
#               t3b_train E3_ensemble seed 0 frac 1 (FDVEL on) -> D_Sx
#   4. offline  sd_eval with D_Sx as f1, D_S as f0.3, on the Dex1 data and on D_S's Dex3 data
#   5. targeted SONIC test 0-59 from $O/asrun_tg (frozen at registration), targeted_stancepick_sonic_20261130's stances and start
#               jitter, three tasks, RDT (D_S, rerun) and RDTX (D_Sx): 6 processes; sdx_eval.py -> $O/eval_tg.txt
# Log: $O/logs/run.log; progress: logs/<part>_w<k>.log; "DONE" at the end.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/selfmodel_sonicdex1data_20261201
A=$W/outputs/selfmodel_dex1data_20261201/asrun/repo
BS=$W/outputs/selfmodel_simplesonicdata_vastgpu_20261128
PREV=$W/outputs/selfmodel_dex1data_20261201/logs/run.log
N=12 G=1
mkdir -p $O/logs
log() { echo "$(date -u +%FT%TZ) $*" >> $O/logs/run.log; }
die() { log "FAIL $*"; exit 2; }
log "start; entry md5 $(md5sum ~/research-notebook/experiments/selfmodel_sonicdex1data_20261201.md | cut -c1-8)"
# 0. wait --------------------------------------------------------------------------------------------------------------
if ! grep -q " DONE$" $PREV; then
  log "waiting for the ScaleBFM Dex1 run (DONE in $PREV)"
  until grep -q " DONE$" $PREV; do sleep 300; done
  log "the ScaleBFM Dex1 run is DONE"
fi
[ -f $O/asrun_tg/CODE_MD5 ] || die "no frozen targeted copy"
(cd $A && md5sum -c --quiet ../CODE_MD5) || die "asrun md5"
(cd $O/asrun_tg/repo && md5sum -c --quiet ../CODE_MD5) || die "asrun_tg md5"
cd $A || die "cd asrun"
export SX_REPO=$A LOCO_REPO=$A PYTHONPATH=src NUMPY_MADVISE_HUGEPAGE=0 LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
PY=$A/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
C=scripts/experiments/selfmodel_simplecollect_20261126/sc_collect.py
RULE="--controller sonic --no-walk --settle-v 0.05 --settle-max-s 6 --hold-s 7.5"   # D_S's (ssv_collect.sh)
PARTS="data3:30000:142000000:140000000 data3b:15000:143000000:141000000"
# 1-2. collect, finish -------------------------------------------------------------------------------------------------
if [ ! -f $O/logs/finished ]; then
  log "collect: $N shards on the Dex1 floor (SX_SCENE=simple_g1_dex1), SONIC, code $(md5sum < $(dirname $A)/CODE_MD5 | cut -c1-8)"
  for k in $(seq 0 $((N - 1))); do
    (
      ex=""
      for p in $PARTS; do
        IFS=: read m n s i <<< "$p"
        bf=""; [ $m = data3b ] && bf=--b
        SX_SCENE=simple_g1_dex1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 \
          SX_BFM_DEVICE=cpu nice -n 10 $PY $C drive $RULE $bf --out $O/$m --resets $n --seed $s --id0 $i --shards $N --shard $k \
          >> $O/logs/${m}_w$k.log 2>&1
        ex="$ex $?"
      done
      echo $ex > $O/logs/done_$k
      log "shard $k exits:$ex"
    ) &
  done
  wait
  for k in $(seq 0 $((N - 1))); do
    [ "$(cat $O/logs/done_$k 2>/dev/null)" = "0 0" ] || die "shard $k exits $(cat $O/logs/done_$k 2>/dev/null)"
  done
  for p in $PARTS; do
    IFS=: read m n s i <<< "$p"
    bf=""; [ $m = data3b ] && bf=--b
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C merge --out $O/$m > $O/$m/merge.txt 2>&1 || die "merge $m"
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C check --out $O/$m $bf > $O/$m/check.txt 2>&1
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C summary --out $O/$m $bf > $O/$m/summary.txt 2>&1
    grep -q "^CHECK PASSED" $O/$m/check.txt && grep -q "^SIMPLE CHECK PASSED" $O/$m/check.txt || die "check $m"
    log "$m: both checks passed"
  done
  touch $O/logs/finished
fi
# 3. train --------------------------------------------------------------------------------------------------------------
T3B=$A/scripts/experiments/selfmodel_train3b_20261125 E=$A/scripts/experiments/selfmodel_simpledata_20261126
[ "$(md5sum < $T3B/t3b_train.py | cut -c1-8)" = c7ecf581 ] && [ "$(md5sum < $T3B/t3b_mid.py | cut -c1-8)" = 6a39671c ] || die "train3b md5"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1
unset REACHWM_X0_REF
OUT=$O/train D3=$O/data3/data/all.npz D3B=$O/data3b/data/all.npz
mkdir -p $OUT/logs
MODEL=$OUT/models_DSx_s0/E3_ensemble_f1
gpu_free() {  # wait until GPU $G has >= 8 GB free
  local f
  while true; do
    f=$(nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits -i $G | awk -F, '{print $1 - $2}')
    [ "$f" -ge 8000 ] && break
    log "GPU $G: $f MiB free, waiting"; sleep 120
  done
}
if [ ! -f $MODEL/model.pt ]; then
  unset REACHWM_FDVEL  # the mid files and their checks run with it off (D_S's ssv_train.sh)
  nice -n 10 $PY $T3B/t3b_mid.py --backend sonic --data3 $D3 --data3b $D3B --out $OUT/mid_t3b > $OUT/logs/mid_t3b.log 2>&1 || die "t3b_mid"
  nice -n 10 $PY $E/sd_mid.py --backend sonic --data3 $D3 --data3b $D3B --out $OUT/data > $OUT/logs/mid.log 2>&1 || die "sd_mid"
  grep -h "MID CHECKS" $OUT/logs/mid_t3b.log $OUT/logs/mid.log >> $O/logs/run.log
  nice -n 10 $PY $E/sd_mid_check.py --old $OUT/mid_t3b --new $OUT/data --data3 $D3 --data3b $D3B > $OUT/logs/mid_check.log 2>&1 || die "mid check"
  grep -v Warn $OUT/logs/mid_check.log | tail -n 3 >> $O/logs/run.log
  MID=$OUT/data/mid_data3.npz,$OUT/data/mid_data3b.npz
  nice -n 10 $PY $E/sd_split_check.py --data3 $D3 --data3b $D3B --mid $MID > $OUT/logs/split_check.log 2>&1 || die "split check"
  log "$(tail -n 1 $OUT/logs/split_check.log)"
  export REACHWM_FDVEL=1
  gpu_free
  log "train D_Sx"
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $T3B/t3b_train.py E3_ensemble --seed 0 --frac 1 --data $D3,$D3B,$MID --out-root $OUT/models_DSx_s0 \
    > $OUT/logs/train_DSx.log 2>&1 || die "train D_Sx"
  grep -h "best val" $OUT/logs/train_DSx.log >> $O/logs/run.log
fi
export REACHWM_FDVEL=1
# 4. offline ------------------------------------------------------------------------------------------------------------
mkdir -p $OUT/cmp && ln -sfn $MODEL $OUT/cmp/E3_ensemble_f1 && ln -sfn $BS/train/models_D_s0/E3_ensemble_f1 $OUT/cmp/E3_ensemble_f0.3
for e in dex1:$O dex3:$BS; do
  IFS=: read tag d <<< "$e"
  [ -s $OUT/eval_$tag.txt ] && continue
  gpu_free
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $E/sd_eval.py --models $OUT/cmp --data3 $d/data3/data/all.npz --data3b $d/data3b/data/all.npz \
    --json $OUT/eval_$tag.json > $OUT/eval_$tag.raw 2>&1 || die "eval $tag"
  grep -v Warn $OUT/eval_$tag.raw > $OUT/eval_$tag.txt
  log "offline $tag (D = D_Sx, D_f0.3 = D_S): $(grep 'SIMPLE val' $OUT/eval_$tag.txt | head -1)"
done
# 5. targeted -------------------------------------------------------------------------------------------------------------
R=$O/asrun_tg/repo
T=$R/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh
EP=$(seq -s, 0 59)
log "targeted: 6 runs"
for t in PianoPress ButtonPress ShelfPick; do
  case $t in PianoPress) s="0.28 -0.11";; ButtonPress) s="0.42 -0.26";; ShelfPick) s="0.42 -0.20";; esac   # chosen.json
  for a in RDT RDTX; do
    f=$O/tg/stance/${t}_$a.jsonl
    [ -f $f ] && [ "$(wc -l < $f)" -eq 60 ] && continue
    rm -f $f
    (bash $T $R test sonic $t $a $EP $O/tg/stance $s jitter; log "targeted stance $t $a exit $?") &
  done
done
wait
(cd $R && md5sum -c --quiet ../CODE_MD5) || log "FAIL frozen targeted copy changed"
python3 $W/scripts/experiments/selfmodel_sonicdex1data_20261201/sdx_eval.py $O > $O/eval_tg.txt 2>&1; log "eval exit $?"
log "DONE"
