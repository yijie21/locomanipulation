#!/usr/bin/env bash
# notebook: skip driver of targeted_latefirst_20261201 (the launch line carries the notebook id)
# Freeze the code ($O/asrun/repo: scripts/ and src/ copied, assets / configs / outputs / third_party linked; $O/asrun/CODE_MD5),
# then three ScaleBFM PianoPress test runs (0-59) from the frozen copy, in parallel:
#   late A, late RDT   in place at targeted_dex1's walk stop pose (its A rows' bel), the first command at the frame
#                      targeted_dex1's RDT run sent its first command at (TG_FIRST_CMD_FROM = its RDT rows)
#   match RDT          the same start with the switch off (targeted_matchstart's match RDT rerun: the reproduction)
# then lf_eval.py -> $O/eval.txt. Progress: $O/run.log ("DONE" at the end).
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/targeted_latefirst_20261201
MS=$W/outputs/targeted_matchstart_20261201
SRC=$W/outputs/targeted_20261130/test_dex1/PianoPress
mkdir -p $O
log() { echo "[$(date -u +%FT%TZ)] $*" >> $O/run.log; }
log "start; entry md5 $(md5sum ~/research-notebook/experiments/targeted_latefirst_20261201.md | cut -c1-8)"
rm -rf $O/asrun; mkdir -p $O/asrun/repo
cp -r $W/scripts $W/src $O/asrun/repo/
for d in assets configs outputs; do ln -s $W/$d $O/asrun/repo/$d; done
ln -s $(readlink -f $W/third_party) $O/asrun/repo/third_party
(cd $O/asrun/repo && find scripts src -type f ! -path '*/__pycache__/*' | sort | xargs md5sum > ../CODE_MD5)
log "frozen: $(wc -l < $O/asrun/CODE_MD5) files, md5 $(md5sum < $O/asrun/CODE_MD5 | cut -c1-8)"
R=$O/asrun/repo
T=$R/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh
E=$(seq -s, 0 59)
for a in A RDT; do
  (bash $T $R test scalebfm PianoPress $a $E $O/late 0.25 -0.05 $SRC/PianoPress_A.jsonl $SRC/PianoPress_RDT.jsonl; log "late $a exit $?") &
done
(bash $T $R test scalebfm PianoPress RDT $E $O/match 0.25 -0.05 $SRC/PianoPress_A.jsonl; log "match RDT exit $?") &
wait
(cd $R && md5sum -c --quiet ../CODE_MD5) || log "FAIL frozen copy changed"
python3 $W/scripts/experiments/targeted_latefirst_20261201/lf_eval.py $O $MS > $O/eval.txt 2>&1; log "eval exit $?"
log "DONE"
