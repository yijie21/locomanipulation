#!/usr/bin/env bash
# notebook: piano_edge_lift_20261202
# The driver of piano_edge_lift_20261202 (resumable; rerun it after a stop): PianoPress, ScaleBFM, the in-place setting with the
# picked stance (targeted_stancepick's: stand 0.36, side -0.11, start jitter), the 60 test episodes, from a frozen copy of the code.
#   x0  D2x as it is                                  (60 episodes; must reproduce selfmodel_dex1data_20261201's stance rows)
#   xu  D2x, the first reach's command 1.2 cm higher  (60 episodes; TG_PRE_CMD_DZ=0.012)
#   td  D2,  the first reach's command 1.2 cm lower   (60 episodes; TG_PRE_CMD_DZ=-0.012)
#   xh  D2x, the first reach's command 0.6 cm higher  (the 30 episodes with the 2x keys, 30..59; TG_PRE_CMD_DZ=0.006)
# Two simulation processes at a time (the SONIC collection holds 12). Then pel_eval.py -> eval.txt. Log: logs/run.log, ends with DONE or FAIL.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/piano_edge_lift_20261202
mkdir -p $O/logs
log() { echo "$(date -u +%FT%TZ) $*" >> $O/logs/run.log; }
die() { log "FAIL $*"; exit 1; }
log "start; entry md5 $(md5sum ~/research-notebook/experiments/piano_edge_lift_20261202.md | cut -c1-8)"
if [ ! -f $O/asrun/CODE_MD5 ]; then
  rm -rf $O/asrun; mkdir -p $O/asrun/repo
  cp -r $W/scripts $W/src $O/asrun/repo/
  for d in assets configs outputs; do ln -s $W/$d $O/asrun/repo/$d; done
  ln -s $(readlink -f $W/third_party) $O/asrun/repo/third_party
  (cd $O/asrun/repo && find scripts src -type f ! -path '*/__pycache__/*' | sort | xargs md5sum > ../CODE_MD5)
  log "frozen copy: $(wc -l < $O/asrun/CODE_MD5) files, md5 $(md5sum < $O/asrun/CODE_MD5 | cut -c1-8)"
fi
(cd $O/asrun/repo && md5sum -c --quiet ../CODE_MD5) || die "asrun md5"
R=$O/asrun/repo
T=$R/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh
ALL=$(seq -s, 0 59)
BIG=$(seq -s, 30 59)
run() {  # <tag> <arm> <episodes> <rows expected> <switches>
  local tag=$1 arm=$2 eps=$3 n=$4 sw=$5
  local f=$O/$tag/PianoPress_$arm.jsonl
  if [ -f $f ] && [ "$(wc -l < $f)" -eq $n ]; then log "$tag: $n rows present"; return 0; fi
  rm -rf $O/$tag
  bash $T $R test scalebfm PianoPress $arm $eps $O/$tag 0.36 -0.11 jitter "" "" "$sw"
  log "$tag $arm [$sw] exit $? rows $(cat $f 2>/dev/null | wc -l)"
}
(run x0 RDTX $ALL 60 ""; run td RDT $ALL 60 "TG_PRE_CMD_DZ=-0.012") &
(run xu RDTX $ALL 60 "TG_PRE_CMD_DZ=0.012"; run xh RDTX $BIG 30 "TG_PRE_CMD_DZ=0.006") &
wait
(cd $R && md5sum -c --quiet ../CODE_MD5) || die "frozen copy changed"
for x in x0:RDTX:60 xu:RDTX:60 td:RDT:60 xh:RDTX:30; do
  IFS=: read tag arm n <<< "$x"
  [ "$(cat $O/$tag/PianoPress_$arm.jsonl 2>/dev/null | wc -l)" -eq $n ] || die "$tag rows"
done
python3 $W/scripts/experiments/piano_edge_lift_20261202/pel_eval.py $O > $O/eval.txt 2> $O/logs/eval.err || die "eval"
log "DONE"
