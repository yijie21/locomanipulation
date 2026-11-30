#!/usr/bin/env bash
# notebook: targeted_stancepick_sonic_20261130 -- SONIC (D_S), Dex1, the three targeted scenes started near the stance (as
# targeted_stance_20261130), with each scene's stance picked on the dev episodes from the DIRECT command only:
#   1. sweep   dev 0-29, arm A, stand = current + {-0.04, 0, +0.04, +0.08, +0.12} m, side_off = current + {-0.12, -0.06, 0, +0.06} m
#              (ScaleBFM's twelve plus a ring further out: its choices sat on the grid's corner)
#              (current: PianoPress 0.28 / -0.05, ButtonPress and ShelfPick 0.30 / -0.20), working tree
#   2. select  sp_select.py -> $O/chosen.json (presses: smallest median fingertip miss; shelf: most successes)
#   3. dev     A, RD, RDT at the chosen stance, dev 0-29, working tree (descriptive; A must equal the sweep's)
#   4. test    A, RD, RDT at the chosen stance, test 0-59, from the frozen copy $O/asrun/repo (CODE_MD5 checked)
#   5. eval    sp_eval.py -> $O/test/eval.txt
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
O=${SP_OUT:-$W/outputs/targeted_stancepick_sonic_20261130}
X=$W/scripts/experiments/targeted_stancepick_20261130
R=$O/asrun/repo
N=${SLOTS:-8}
mkdir -p $O/sweep $O/dev $O/test
log() { echo "[$(date -u +%FT%TZ)] $*" >> $O/run.log; }
log "start $(cd $W && git log -1 --format=%h) + uncommitted"
DEV=$(seq -s, 0 29) TEST=$(seq -s, 0 59)
declare -A BS=([PianoPress]=0.28 [ButtonPress]=0.30 [ShelfPick]=0.30) BO=([PianoPress]=-0.05 [ButtonPress]=-0.20 [ShelfPick]=-0.20)
for t in PianoPress ButtonPress ShelfPick; do
  for ds in -0.04 0 0.04 0.08 0.12; do for dso in -0.12 -0.06 0 0.06; do
    st=$(python3 -c "print(f'{${BS[$t]} + $ds:.2f}')"); so=$(python3 -c "print(f'{${BO[$t]} + $dso:.2f}')")
    echo "$t $st $so"
  done; done
done | xargs -P $N -L 1 sh -c 'bash '$X'/sp_one_sonic.sh '$W' dev $0 A '$DEV' '$O'/sweep/$0_s$1_o$2 $1 $2 > '$O'/sweep/log_$0_$1_$2.txt 2>&1; echo "[$(date -u +%FT%TZ)] sweep $0 $1 $2 exit $?" >> '$O'/run.log'
python3 $X/sp_select.py $O/sweep $O/chosen.json > $O/select.txt 2>&1 || { log "FAIL select"; exit 2; }
log "chosen $(tail -1 $O/select.txt)"
stance() { python3 -c "import json; c = json.load(open('$O/chosen.json'))['choice']['$1']; print(f\"{c['stand']:.2f} {c['side']:.2f}\")"; }
for t in PianoPress ButtonPress ShelfPick; do for a in A RD RDT; do echo "$t $a $(stance $t)"; done; done |
  xargs -P 9 -L 1 sh -c 'bash '$X'/sp_one_sonic.sh '$W' dev $0 $1 '$DEV' '$O'/dev/$0 $2 $3 > '$O'/dev/log_$0_$1.txt 2>&1; echo "[$(date -u +%FT%TZ)] dev $0 $1 exit $?" >> '$O'/run.log'
(cd $R && md5sum -c --quiet ../CODE_MD5) || { log "FAIL frozen copy"; exit 2; }
for t in PianoPress ButtonPress ShelfPick; do for a in A RD RDT; do echo "$t $a $(stance $t)"; done; done |
  xargs -P 9 -L 1 sh -c 'bash '$R'/scripts/experiments/targeted_stancepick_20261130/sp_one_sonic.sh '$R' test $0 $1 '$TEST' '$O'/test/$0 $2 $3 > '$O'/test/log_$0_$1.txt 2>&1; echo "[$(date -u +%FT%TZ)] test $0 $1 exit $?" >> '$O'/run.log'
python3 $X/sp_eval.py $O sonic > $O/test/eval.txt 2>&1; log "eval exit $?"
log "DONE"
