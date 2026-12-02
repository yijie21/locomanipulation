#!/usr/bin/env bash
# notebook: skip helper of selfmodel_dex1data_20261201 (the launch line carries the notebook id)
# 12-01 18:33 UTC dx_run.sh stopped at "FAIL check b1 data3" (gate 1: stop and find the cause). This runs dx_run.sh's phase 2
# (merge, check, summary; the same commands, the same files) on the three parts it had not reached, then dx_elab_all.py
# (check item (2) on every settled end label, not the check's 300 sampled segments) on the four Dex1 parts and on D2's four.
# It decides nothing: no logs/finished, no training. Output: $O/logs/finish_rest.log, $O/diag/elab_all.txt.
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm
O=$W/outputs/selfmodel_dex1data_20261201
A=$O/asrun/repo
B1=$W/outputs/selfmodel_simpledata_vastgpu_20261127 B2=$W/outputs/selfmodel_simpledata2_vastgpu_20261128
mkdir -p $O/diag
log() { echo "$(date -u +%FT%TZ) $*" >> $O/logs/finish_rest.log; }
(cd $A && md5sum -c --quiet ../CODE_MD5) || { log "FAIL asrun md5"; exit 2; }
cd $A || exit 2
export SX_REPO=$A LOCO_REPO=$A PYTHONPATH=src NUMPY_MADVISE_HUGEPAGE=0 LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
PY=$A/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
C=scripts/experiments/selfmodel_simplecollect_20261126/sc_collect.py
for p in b1:data3b b2:data3 b2:data3b; do
  (
    IFS=: read b m <<< "$p"
    bf=""; [ $m = data3b ] && bf=--b
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C merge --out $O/$b/$m > $O/$b/$m/merge.txt 2>&1 || { log "FAIL merge $b $m"; exit 2; }
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C check --out $O/$b/$m $bf > $O/$b/$m/check.txt 2>&1
    SX_SCENE=simple_g1_dex1 nice -n 10 $PY $C summary --out $O/$b/$m $bf > $O/$b/$m/summary.txt 2>&1
    log "$b $m: $(grep -h '^CHECK\|^SIMPLE CHECK' $O/$b/$m/check.txt | tr '\n' ' ')"
  ) &
done
wait
nice -n 10 $PY $W/scripts/experiments/selfmodel_dex1data_20261201/dx_elab_all.py $O/b1/data3 $O/b1/data3b $O/b2/data3 $O/b2/data3b \
  $B1/data3 $B1/data3b $B2/data3 $B2/data3b > $O/diag/elab_all.raw 2> $O/diag/elab_all.err
log "elab_all exit $?"
grep -v -i warn $O/diag/elab_all.raw > $O/diag/elab_all.txt
log "END"
