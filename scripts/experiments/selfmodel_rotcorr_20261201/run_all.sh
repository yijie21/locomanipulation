#!/usr/bin/env bash
# notebook: skip driver of selfmodel_rotcorr_20261201 and targeted_matchstart_20261201 (the launch line carries the notebook ids)
#   run_all.sh rot     dev, freeze, test (selfmodel_rotcorr_20261201); "DONE rot" in $O/run.log at the end
#   run_all.sh match   waits for "DONE rot", then match (targeted_matchstart_20261201); "DONE match" at the end
# Steps, in order (progress: $O/run.log):
#   dev      selfmodel_rotcorr: targeted dev 0-29 RDT and RDTQ for the two cells (working tree), SIMPLE dev (rc_simple.sh dev);
#            rc_eval.py on them -> $O/dev_eval.txt. A dev cell stops the run only for a bug (no rows, a flag-off arm that does
#            not reproduce the earlier dev rows); the parameters (ROT_W, ROT_MAX_DEG, ITERS) are not changed on dev.
#   freeze   $O/asrun/repo: scripts/ and src/ copied, assets / configs / outputs / third_party linked; $O/asrun/CODE_MD5
#   test     selfmodel_rotcorr: targeted test 0-59, A / RDT / RDTQ for the two cells, and SIMPLE test (rc_simple.sh test),
#            from the frozen copy -> $O/test_eval.txt
#   match    targeted_matchstart: ScaleBFM, three scenes, test 0-59: walk A / RDT (the walk-in setting rerun) and match A / RDT
#            (started where targeted_dex1's walk ended), from the frozen copy -> $M/eval.txt
# Cells: sb_piano = ScaleBFM PianoPress, stance 0.36 / -0.11 (targeted_stancepick_20261130's pick);
#        so_shelf = SONIC ShelfPick, stance 0.42 / -0.20 (targeted_stancepick_sonic_20261130's pick); both start near the
#        stance with the seeded +-6 cm / +-8 deg offset (start "jitter"), as those runs.
set -uo pipefail
STEP=$1
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/selfmodel_rotcorr_20261201
M=$W/outputs/targeted_matchstart_20261201
X=$W/scripts/experiments/selfmodel_rotcorr_20261201
XM=$W/scripts/experiments/targeted_matchstart_20261201
SRC=$W/outputs/targeted_20261130/test_dex1   # targeted_dex1_20261130's walk-in test rows: the matched starts
mkdir -p $O $M
log() { echo "[$(date -u +%FT%TZ)] $*" >> $O/run.log; }
DEV=$(seq -s, 0 29) TEST=$(seq -s, 0 59)
cells() {  # cells <split> <eps> <repo> <arms...>: lines "<repo> <split> <ctrl> <task> <arm> <eps> <out> <stand> <side> jitter"
  local sp=$1 e=$2 r=$3; shift 3
  for a in "$@"; do
    echo "$r $sp scalebfm PianoPress $a $e $O/tg_$sp/sb_piano 0.36 -0.11 jitter"
    echo "$r $sp sonic ShelfPick $a $e $O/tg_$sp/so_shelf 0.42 -0.20 jitter"
  done
}
runl() {  # runl <parallel> <tg_one.sh>: one tg_one.sh run a line of stdin
  xargs -P $1 -L 1 sh -c 'bash '$2' "$@"; echo "[$(date -u +%FT%TZ)] tg $3 $4 $5 $2 exit $?" >> '$O'/run.log' _
}
if [ "$STEP" = rot ]; then
log "start rot $(cd $W && git log -1 --format=%h) + uncommitted; entries md5 $(md5sum ~/research-notebook/experiments/selfmodel_rotcorr_20261201.md | cut -c1-8)"
# -- dev ---------------------------------------------------------------------------------------------------------------
cells dev $DEV $W RDT RDTQ | runl 4 $X/tg_one.sh &
SLOTS="1 1 1 1 1 1 1 1" bash $X/rc_simple.sh dev; log "simple dev exit $?"
wait
{ python3 $X/rc_eval.py tg $O/tg_dev/sb_piano PianoPress $W/outputs/targeted_stancepick_20261130/dev/PianoPress
  python3 $X/rc_eval.py tg $O/tg_dev/so_shelf ShelfPick $W/outputs/targeted_stancepick_sonic_20261130/dev/ShelfPick
  python3 $X/rc_eval.py simple $O/simple_dev $W/outputs/simple_dev2_vastgpu_20261128/uns_check/rows; } > $O/dev_eval.txt 2>&1
log "dev eval exit $?"
for f in $O/tg_dev/sb_piano/PianoPress_RDT.jsonl $O/tg_dev/sb_piano/PianoPress_RDTQ.jsonl $O/tg_dev/so_shelf/ShelfPick_RDT.jsonl \
         $O/tg_dev/so_shelf/ShelfPick_RDTQ.jsonl $O/simple_dev/rows/UQF1_XMovePickTeleop.jsonl $O/simple_dev/rows/UQF1_BendPickMP.jsonl; do
  [ -s $f ] || { log "FAIL dev: $f missing"; exit 2; }
done
if grep -E "^  (RDT|UF1|AF1):.*success differs [1-9]" $O/dev_eval.txt > /dev/null; then log "FAIL dev: a flag-off arm does not reproduce its earlier dev rows"; exit 2; fi
# -- freeze --------------------------------------------------------------------------------------------------------------
rm -rf $O/asrun; mkdir -p $O/asrun/repo
cp -r $W/scripts $W/src $O/asrun/repo/
for d in assets configs outputs; do ln -s $W/$d $O/asrun/repo/$d; done
ln -s $(readlink -f $W/third_party) $O/asrun/repo/third_party
(cd $O/asrun/repo && find scripts src -type f ! -path '*/__pycache__/*' | sort | xargs md5sum > ../CODE_MD5)
log "frozen: $(wc -l < $O/asrun/CODE_MD5) files, md5 $(md5sum < $O/asrun/CODE_MD5 | cut -c1-8)"
R=$O/asrun/repo
(cd $R && md5sum -c --quiet ../CODE_MD5) || { log "FAIL frozen copy"; exit 2; }
# -- test (selfmodel_rotcorr) -----------------------------------------------------------------------------------------------
cells test $TEST $R A RDT RDTQ | runl 6 $R/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh &
SLOTS="1 1 1 1 1 1 1 1" bash $R/scripts/experiments/selfmodel_rotcorr_20261201/rc_simple.sh test; log "simple test exit $?"
wait
{ python3 $X/rc_eval.py tg $O/tg_test/sb_piano PianoPress $W/outputs/targeted_stancepick_20261130/test/PianoPress
  python3 $X/rc_eval.py tg $O/tg_test/so_shelf ShelfPick $W/outputs/targeted_stancepick_sonic_20261130/test/ShelfPick
  python3 $X/rc_eval.py simple $O/simple_test $W/outputs/selfmodel_unified_sonic_20261128/run/rows; } > $O/test_eval.txt 2>&1
log "test eval exit $?"
log "DONE rot"
exit 0
fi
[ "$STEP" = match ] || { echo "step rot or match"; exit 2; }
until grep -q "DONE rot" $O/run.log 2>/dev/null; do grep -q "FAIL" $O/run.log 2>/dev/null && { echo "rot failed"; exit 2; }; sleep 30; done
log "start match; entry md5 $(md5sum ~/research-notebook/experiments/targeted_matchstart_20261201.md | cut -c1-8)"
R=$O/asrun/repo
# -- match (targeted_matchstart) ---------------------------------------------------------------------------------------------
(cd $R && md5sum -c --quiet ../CODE_MD5) || { log "FAIL frozen copy before match"; exit 2; }
for t in PianoPress ButtonPress ShelfPick; do
  st="0.30 -0.20"; [ $t = PianoPress ] && st="0.25 -0.05"   # targeted_dex1's stances (the piano's, simple_bench's defaults)
  for a in A RDT; do
    echo "$R test scalebfm $t $a $TEST $M/walk $st walk"
    echo "$R test scalebfm $t $a $TEST $M/match $st $SRC/$t/${t}_A.jsonl"
  done
done | runl 12 $R/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh
python3 $XM/ms_eval.py $M $SRC > $M/eval.txt 2>&1; log "match eval exit $?"
log "DONE match"
