#!/usr/bin/env bash
# notebook: skip one run of piano_route_20261202 (called by pr_run.sh)
# pr_one.sh <phase dir> <split dev|test> <candidate> <setting walk|stance> <arm A|RDT|RDTX> <episodes> <rows expected>
# One PianoPress run (ScaleBFM) from the frozen copy, with the candidate's route switches. Skips a finished run.
# Rows -> <run dir>/<phase dir>/<candidate>_<setting>_<arm>/PianoPress_<arm>.jsonl ; a line in logs/run.log.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/piano_route_20261202
R=$O/asrun/repo
D=$1 SPLIT=$2 C=$3 ST=$4 ARM=$5 EPS=$6 N=$7
case $C in
  B0) SW="";;                                                     # the route as it was
  H7) SW="TG_KEY_PRE=0.07";;                                      # the tip 7 cm over the key top before the press (was 5)
  H9) SW="TG_KEY_PRE=0.09";;                                      # 9 cm
  F02) SW="TG_PRESS_FRONT=1 SB_FRONT_OUT=0.02 SB_FRONT_UP=0.02";;  # a waypoint first: the hand 2 cm out of the front, 2 cm over the pregrasp's height
  F05) SW="TG_PRESS_FRONT=1 SB_FRONT_OUT=0.05 SB_FRONT_UP=0.02";;  # 5 cm out
  F10) SW="TG_PRESS_FRONT=1 SB_FRONT_OUT=0.10 SB_FRONT_UP=0.02";;  # 10 cm out (the shelf's setting)
  *) echo "bad candidate $C"; exit 2;;
esac
case $ST in
  walk) S="0.25 -0.05"; START=walk;;      # targeted_dex1_20261130's walk-in setting
  stance) S="0.36 -0.11"; START=jitter;;  # targeted_stancepick_20261130's picked stance
  *) echo "bad setting $ST"; exit 2;;
esac
OUT=$O/$D/${C}_${ST}_${ARM}
F=$OUT/PianoPress_$ARM.jsonl
if [ -f $F ] && [ "$(wc -l < $F)" -eq $N ]; then exit 0; fi
rm -rf $OUT
bash $R/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh $R $SPLIT scalebfm PianoPress $ARM $EPS $OUT $S $START "" "" "$SW"
echo "$(date -u +%FT%TZ) $D $C $ST $ARM [$SW] exit $? rows $(cat $F 2>/dev/null | wc -l)" >> $O/logs/run.log
