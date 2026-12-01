#!/usr/bin/env bash
# notebook: skip driver of dex1_mass_20261201 (the launch line carries the notebook id)
# Freeze the code ($O/asrun/repo: scripts/ and src/ copied, assets / configs / outputs / third_party linked; $O/asrun/CODE_MD5),
# then 12 ScaleBFM runs from the frozen copy in parallel: PianoPress / ButtonPress / ShelfPick dev 0-29, walk-in setting
# (targeted_dex1_20261130's stances), arms A and RDT, the Dex1 hands as they are (off) and at the Dex3's mass (on,
# TG_DEX1_MASS_MATCH=1); then md_eval.py -> $O/eval.txt. Progress: $O/run.log ("DONE" at the end).
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/dex1_mass_20261201
mkdir -p $O
log() { echo "[$(date -u +%FT%TZ)] $*" >> $O/run.log; }
log "start; entry md5 $(md5sum ~/research-notebook/experiments/dex1_mass_20261201.md | cut -c1-8)"
rm -rf $O/asrun; mkdir -p $O/asrun/repo
cp -r $W/scripts $W/src $O/asrun/repo/
for d in assets configs outputs; do ln -s $W/$d $O/asrun/repo/$d; done
ln -s $(readlink -f $W/third_party) $O/asrun/repo/third_party
(cd $O/asrun/repo && find scripts src -type f ! -path '*/__pycache__/*' | sort | xargs md5sum > ../CODE_MD5)
log "frozen: $(wc -l < $O/asrun/CODE_MD5) files, md5 $(md5sum < $O/asrun/CODE_MD5 | cut -c1-8)"
R=$O/asrun/repo
T=$R/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh
E=$(seq -s, 0 29)
for t in PianoPress ButtonPress ShelfPick; do
  st="0.30 -0.20"; [ $t = PianoPress ] && st="0.25 -0.05"   # targeted_dex1's stances
  for a in A RDT; do
    (bash $T $R dev scalebfm $t $a $E $O/off $st walk; log "off $t $a exit $?") &
    (bash $T $R dev scalebfm $t $a $E $O/on $st walk "" mass; log "on $t $a exit $?") &
  done
done
wait
(cd $R && md5sum -c --quiet ../CODE_MD5) || log "FAIL frozen copy changed"
python3 $W/scripts/experiments/dex1_mass_20261201/md_eval.py $O > $O/eval.txt 2>&1; log "eval exit $?"
log "DONE"
