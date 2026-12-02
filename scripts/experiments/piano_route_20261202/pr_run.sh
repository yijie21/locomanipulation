#!/usr/bin/env bash
# notebook: piano_route_20261202
# The driver of piano_route_20261202 (resumable): pr_run.sh dev | pr_run.sh test
#   dev   1. the six routes (pr_one.sh: B0 H7 H9 F02 F05 F10) x arms A, RDTX (D2x) x settings walk, stance on the 15 dev episodes
#            with the 2x keys (positions 15-29)                                              -> dev2x/
#         2. pr_select.py rank: the routes by the registered rule                              -> ranked.txt
#         3. for the routes in that order: the 15 dev episodes with the 1.5x keys (0-14), also B0; pr_select.py guard <route>;
#            the first route that passes is chosen                                             -> dev15/, chosen.txt
#   test  the chosen route x arms A, RDTX, RDT (D2) x settings walk, stance on the 60 test episodes -> test/ ; pr_eval.py -> eval.txt
# Three simulation processes at a time (the SONIC collection holds 12). Log: logs/run.log; each phase ends with "<phase> DONE" or FAIL.
set -uo pipefail
PHASE=${1:?dev or test}
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/piano_route_20261202
X=$W/scripts/experiments/piano_route_20261202
PAR=3
mkdir -p $O/logs
log() { echo "$(date -u +%FT%TZ) $*" >> $O/logs/run.log; }
die() { log "FAIL $*"; exit 1; }
log "start $PHASE; entry md5 $(md5sum ~/research-notebook/experiments/piano_route_20261202.md | cut -c1-8)"
if [ ! -f $O/asrun/CODE_MD5 ]; then
  rm -rf $O/asrun; mkdir -p $O/asrun/repo
  cp -r $W/scripts $W/src $O/asrun/repo/
  for d in assets configs outputs; do ln -s $W/$d $O/asrun/repo/$d; done
  ln -s $(readlink -f $W/third_party) $O/asrun/repo/third_party
  (cd $O/asrun/repo && find scripts src -type f ! -path '*/__pycache__/*' | sort | xargs md5sum > ../CODE_MD5)
  log "frozen copy: $(wc -l < $O/asrun/CODE_MD5) files, md5 $(md5sum < $O/asrun/CODE_MD5 | cut -c1-8)"
fi
(cd $O/asrun/repo && md5sum -c --quiet ../CODE_MD5) || die "asrun md5"
ONE=$O/asrun/repo/scripts/experiments/piano_route_20261202/pr_one.sh
PY=python3
BIG=$(seq -s, 15 29); SMALL=$(seq -s, 0 14); ALL=$(seq -s, 0 59)
jobs_run() { xargs -P $PAR -L 1 bash $ONE; }
case $PHASE in
dev)
  for c in B0 H7 H9 F02 F05 F10; do for st in stance walk; do for a in A RDTX; do echo "dev2x dev $c $st $a $BIG 15"; done; done; done | jobs_run
  $PY $X/pr_select.py $O rank > $O/select_rank.txt 2> $O/logs/select.err || die "rank (see select_rank.txt)"
  log "ranked: $(tr '\n' ' ' < $O/ranked.txt)"
  [ -s $O/ranked.txt ] || die "no route with at most 2 stops on the dev episodes"
  rm -f $O/chosen.txt
  for c in $(cat $O/ranked.txt); do
    for cc in B0 $c; do for st in stance walk; do for a in A RDTX; do echo "dev15 dev $cc $st $a $SMALL 15"; done; done; done | jobs_run
    if $PY $X/pr_select.py $O guard $c > $O/select_guard_$c.txt 2>> $O/logs/select.err; then
      echo $c > $O/chosen.txt; log "guard $c: pass -> chosen"; break
    else
      log "guard $c: fail"
    fi
  done
  [ -s $O/chosen.txt ] || die "no route passes the guards"
  (cd $O/asrun/repo && md5sum -c --quiet ../CODE_MD5) || die "frozen copy changed"
  log "dev DONE"
  ;;
test)
  [ -s $O/chosen.txt ] || die "no chosen route"
  c=$(cat $O/chosen.txt)
  for st in stance walk; do for a in A RDTX RDT; do echo "test test $c $st $a $ALL 60"; done; done | jobs_run
  for st in stance walk; do for a in A RDTX RDT; do
    [ "$(cat $O/test/${c}_${st}_${a}/PianoPress_$a.jsonl 2>/dev/null | wc -l)" -eq 60 ] || die "test rows $st $a"
  done; done
  (cd $O/asrun/repo && md5sum -c --quiet ../CODE_MD5) || die "frozen copy changed"
  $PY $X/pr_eval.py $O > $O/eval.txt 2> $O/logs/eval.err || die "eval"
  log "test DONE"
  ;;
*) die "phase $PHASE";;
esac
