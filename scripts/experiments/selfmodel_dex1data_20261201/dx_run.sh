#!/usr/bin/env bash
# notebook: skip driver of selfmodel_dex1data_20261201 (the launch line carries the notebook id)
# D2's data recollected on the Dex1 body, D2x trained with D2's recipe, then compared offline and on the targeted test.
# Re-running the same command resumes: finished phases are skipped (collection by chunk, the rest by their outputs).
#   0. freeze   the targeted copy ($O/asrun_tg) from the worktree at the first start; check both frozen copies' CODE_MD5
#   1. collect  $O/asrun (D2's 11-27 frozen copy + the SX_SCENE switch + the Dex1 floor), SX_SCENE=simple_g1_dex1, 12 shards,
#               each: b1 data3 (30000, seed 81000000, id0 50000000), b1 data3b (15000, 83000000 / 60000000),
#               b2 data3 (30000, 81100000 / 50100000), b2 data3b (15000, 83100000 / 60100000): D's and D2's draws
#   2. finish   merge, check, summary of the four parts (both checks must pass)
#   3. train    sd_mid + split check per batch; t3b_train E3_ensemble seed 0 frac 1 on the eight files in D2's order -> D2x
#   4. offline  sd_eval with D2x as f1, D2 as f0.3, on the Dex1 b1 and b2 data and on D's Dex3 data
#   5. targeted ScaleBFM test 0-59, from $O/asrun_tg, 15 processes; dx_eval.py -> $O/eval_tg.txt:
#               walk-in and in-place (stancepick) settings, three tasks, RDT (D2, rerun) and RDTX (D2x);
#               the matched in-place start (targeted_matchstart's: the walk's stop pose), three tasks, RDTX only (its D2 rows exist)
# Log: $O/logs/run.log; progress: logs/<part>_w<k>.log; "DONE" at the end.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/selfmodel_dex1data_20261201
A=$O/asrun/repo
B1=$W/outputs/selfmodel_simpledata_vastgpu_20261127 B2=$W/outputs/selfmodel_simpledata2_vastgpu_20261128
N=12 G=1
mkdir -p $O/logs
log() { echo "$(date -u +%FT%TZ) $*" >> $O/logs/run.log; }
die() { log "FAIL $*"; exit 2; }
log "start; entry md5 $(md5sum ~/research-notebook/experiments/selfmodel_dex1data_20261201.md | cut -c1-8)"
# 0. freeze ------------------------------------------------------------------------------------------------------------
if [ ! -f $O/asrun_tg/CODE_MD5 ]; then
  rm -rf $O/asrun_tg; mkdir -p $O/asrun_tg/repo
  cp -r $W/scripts $W/src $O/asrun_tg/repo/
  for d in assets configs outputs; do ln -s $W/$d $O/asrun_tg/repo/$d; done
  ln -s $(readlink -f $W/third_party) $O/asrun_tg/repo/third_party
  (cd $O/asrun_tg/repo && find scripts src -type f ! -path '*/__pycache__/*' | sort | xargs md5sum > ../CODE_MD5)
  log "frozen targeted copy: $(wc -l < $O/asrun_tg/CODE_MD5) files, md5 $(md5sum < $O/asrun_tg/CODE_MD5 | cut -c1-8)"
fi
(cd $A && md5sum -c --quiet ../CODE_MD5) || die "asrun md5"
(cd $O/asrun_tg/repo && md5sum -c --quiet ../CODE_MD5) || die "asrun_tg md5"
cd $A || die "cd asrun"
export SX_REPO=$A LOCO_REPO=$A PYTHONPATH=src NUMPY_MADVISE_HUGEPAGE=0 LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
PY=$A/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
C=scripts/experiments/selfmodel_simplecollect_20261126/sc_collect.py
PARTS="b1:data3:30000:81000000:50000000 b1:data3b:15000:83000000:60000000 b2:data3:30000:81100000:50100000 b2:data3b:15000:83100000:60100000"
# 1-2. collect, finish -------------------------------------------------------------------------------------------------
if [ ! -f $O/logs/finished ]; then
  log "collect: $N shards on the Dex1 floor (SX_SCENE=simple_g1_dex1), code $(md5sum < $O/asrun/CODE_MD5 | cut -c1-8)"
  for k in $(seq 0 $((N - 1))); do
    (
      ex=""
      for p in $PARTS; do
        IFS=: read b m n s i <<< "$p"
        bf=""; [ $m = data3b ] && bf=--b
        SX_SCENE=simple_g1_dex1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n 10 $PY $C drive --controller scalebfm $bf \
          --out $O/$b/$m --resets $n --seed $s --id0 $i --shards $N --shard $k >> $O/logs/${b}_${m}_w$k.log 2>&1
        ex="$ex $?"
      done
      echo $ex > $O/logs/done_$k
      log "shard $k exits:$ex"
    ) &
  done
  wait
  for k in $(seq 0 $((N - 1))); do
    [ "$(cat $O/logs/done_$k 2>/dev/null)" = "0 0 0 0" ] || die "shard $k exits $(cat $O/logs/done_$k 2>/dev/null)"
  done
  for p in $PARTS; do
    IFS=: read b m n s i <<< "$p"
    bf=""; [ $m = data3b ] && bf=--b
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C merge --out $O/$b/$m > $O/$b/$m/merge.txt 2>&1 || die "merge $b $m"
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C check --out $O/$b/$m $bf > $O/$b/$m/check.txt 2>&1
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C summary --out $O/$b/$m $bf > $O/$b/$m/summary.txt 2>&1
    grep -q "^CHECK PASSED" $O/$b/$m/check.txt && grep -q "^SIMPLE CHECK PASSED" $O/$b/$m/check.txt || die "check $b $m"
    log "$b $m: both checks passed"
  done
  touch $O/logs/finished
fi
# 3. train --------------------------------------------------------------------------------------------------------------
T3B=$A/scripts/experiments/selfmodel_train3b_20261125 E=$A/scripts/experiments/selfmodel_simpledata_20261126
[ "$(md5sum < $T3B/t3b_train.py | cut -c1-8)" = c7ecf581 ] || die "train3b md5"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1
OUT=$O/train
mkdir -p $OUT/logs
MODEL=$OUT/models_D2x_s0/E3_ensemble_f1
if [ ! -f $MODEL/model.pt ]; then
  DS=""
  for b in b1 b2; do
    unset REACHWM_FDVEL  # sd_mid and the split check run with it off (sd_mid asserts it)
    nice -n 10 $PY $E/sd_mid.py --backend scalebfm --data3 $O/$b/data3/data/all.npz --data3b $O/$b/data3b/data/all.npz \
      --out $OUT/data_$b > $OUT/logs/mid_$b.log 2>&1 || die "sd_mid $b"
    grep -h "MID CHECKS" $OUT/logs/mid_$b.log | sed "s/^/$b /" >> $O/logs/run.log
    MID=$OUT/data_$b/mid_data3.npz,$OUT/data_$b/mid_data3b.npz
    nice -n 10 $PY $E/sd_split_check.py --data3 $O/$b/data3/data/all.npz --data3b $O/$b/data3b/data/all.npz --mid $MID \
      > $OUT/logs/split_check_$b.log 2>&1 || die "split check $b"
    log "$b $(tail -n 1 $OUT/logs/split_check_$b.log)"
    DS="$DS,$O/$b/data3/data/all.npz,$O/$b/data3b/data/all.npz,$MID"
  done
  export REACHWM_FDVEL=1
  log "train D2x"
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $T3B/t3b_train.py E3_ensemble --seed 0 --frac 1 --data ${DS#,} --out-root $OUT/models_D2x_s0 \
    > $OUT/logs/train_D2x.log 2>&1 || die "train D2x"
  grep -h "best val" $OUT/logs/train_D2x.log >> $O/logs/run.log
fi
export REACHWM_FDVEL=1
# 4. offline ------------------------------------------------------------------------------------------------------------
mkdir -p $OUT/cmp && ln -sfn $MODEL $OUT/cmp/E3_ensemble_f1 && ln -sfn $B2/train/models_D2_s0/E3_ensemble_f1 $OUT/cmp/E3_ensemble_f0.3
for e in dex1_b1:$O/b1 dex1_b2:$O/b2 dex3_b1:$B1; do
  IFS=: read tag d <<< "$e"
  [ -s $OUT/eval_$tag.txt ] && continue
  CUDA_VISIBLE_DEVICES=$G nice -n 10 $PY $E/sd_eval.py --models $OUT/cmp --data3 $d/data3/data/all.npz --data3b $d/data3b/data/all.npz \
    --json $OUT/eval_$tag.json > $OUT/eval_$tag.raw 2>&1 || die "eval $tag"
  grep -v Warn $OUT/eval_$tag.raw > $OUT/eval_$tag.txt
  log "offline $tag (D = D2x, D_f0.3 = D2): $(grep 'SIMPLE val' $OUT/eval_$tag.txt | head -1)"
done
# 5. targeted -------------------------------------------------------------------------------------------------------------
R=$O/asrun_tg/repo
T=$R/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh
EP=$(seq -s, 0 59)
log "targeted: 15 runs"
SRC=$W/outputs/targeted_20261130/test_dex1
for t in PianoPress ButtonPress ShelfPick; do
  s="0.30 -0.20"; [ $t = PianoPress ] && s="0.25 -0.05"
  f=$O/tg/match/${t}_RDTX.jsonl
  [ -f $f ] && [ "$(wc -l < $f)" -eq 60 ] && continue
  rm -f $f
  (bash $T $R test scalebfm $t RDTX $EP $O/tg/match $s $SRC/$t/${t}_A.jsonl; log "targeted match $t RDTX exit $?") &
done
for st in walk stance; do
  for t in PianoPress ButtonPress ShelfPick; do
    if [ $st = walk ]; then s="0.30 -0.20"; [ $t = PianoPress ] && s="0.25 -0.05"; start=walk
    else s="0.38 -0.26"; [ $t = PianoPress ] && s="0.36 -0.11"; start=jitter; fi
    for a in RDT RDTX; do
      f=$O/tg/$st/${t}_$a.jsonl
      [ -f $f ] && [ "$(wc -l < $f)" -eq 60 ] && continue
      rm -f $f
      (bash $T $R test scalebfm $t $a $EP $O/tg/$st $s $start; log "targeted $st $t $a exit $?") &
    done
  done
done
wait
(cd $R && md5sum -c --quiet ../CODE_MD5) || log "FAIL frozen targeted copy changed"
python3 $W/scripts/experiments/selfmodel_dex1data_20261201/dx_eval.py $O > $O/eval_tg.txt 2>&1; log "eval exit $?"
log "DONE"
