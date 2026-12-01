#!/usr/bin/env bash
# notebook: skip selfbench_20261127: the benchmark's formal episodes (user 2026-11-28: 120 test + 60 development, physics
# decides). Per split: candidates (sb_place.py, its own seed range, 2x the needed count per band) -> MuJoCo settle check
# (sb_scene.py) -> first look in Isaac for those that rest (sb_render_look.py) -> the first N per band that pass both
# (sb_select.py). Out: outputs/selfbench_20261127/episodes/{dev,test}.jsonl (+ candidates, settle, look, logs).
#   sb_generate.sh            # both splits
set -uo pipefail
W=/workspace/code/locomanipulation-selfwm; cd $W
X=scripts/experiments/selfbench_20261127; O=$W/outputs/selfbench_20261127; G=$O/episodes
PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python S=/workspace/code/locomanipulation/third_party/SIMPLE
SR=$W/outputs/reachwm_20261030/simready
mkdir -p $G
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a $G/generate.log; }
# split, seed0, per band kept, candidates per band
# v2 (2026-11-28): two bands (midlow, midhigh), no fridge, new seeds; v1 (three bands) is in episodes_v1/
NB=2
# pdev (2026-11-28): a second development split for the perception rules only (looks and segmentation, no robot run)
for spec in "dev 974000 30 60" "test 975000 60 120" "pdev 976000 60 120"; do
  set -- $spec; sp=$1 seed0=$2 keep=$3 cand=$4
  [[ " ${SPLITS:-dev test} " == *" $sp "* ]] || continue  # SPLITS="dev": the development split only
  /venv/main/bin/python -I $X/sb_place.py --surfaces $O/surfaces --objects $SR --dex3 $O/dex3 --mjroom $O/mjroom \
    --out $G/${sp}_candidates.jsonl --n $((NB * cand)) --seed0 $seed0 > $G/${sp}_place.log 2>&1 || { log "FAIL place $sp"; exit 2; }
  log "$sp: $(wc -l < $G/${sp}_candidates.jsonl) candidates; $(tail -1 $G/${sp}_place.log)"
  nice -n 10 $PY -I $X/sb_scene.py settle $G/${sp}_candidates.jsonl $G/${sp}_settle --mjroom $O/mjroom --objects $SR \
    --floors $O/surfaces > $G/${sp}_settle.log 2>&1 || { log "FAIL settle $sp"; exit 2; }
  log "$sp settle: $(tail -1 $G/${sp}_settle.log)"
  python3 -c "
import json, sys
ok = {r['id'] for r in json.load(open('$G/${sp}_settle/settle.json')) if r['all_ok']}
with open('$G/${sp}_resting.jsonl', 'w') as f:
    f.writelines(l for l in open('$G/${sp}_candidates.jsonl') if json.loads(l)['id'] in ok)"
  log "$sp: $(wc -l < $G/${sp}_resting.jsonl) rest"
  (cd $S && CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES timeout 7200 .venv/bin/python $W/$X/sb_render_look.py $G/${sp}_resting.jsonl \
    $G/${sp}_look --rooms livingroom=$O/clean/livingroom.usd,kitchen=$O/clean/kitchen.usd --floors $O/surfaces --objects $SR/dl \
    > $G/${sp}_look.log 2>&1) || { log "FAIL look $sp"; exit 2; }
  grep -aE '^\{' $G/${sp}_look.log > $G/${sp}_look/look.jsonl
  log "$sp look: $(wc -l < $G/${sp}_look/look.jsonl) rendered"
  python3 $X/sb_select.py $G/${sp}_candidates.jsonl $G/${sp}_settle/settle.json $G/${sp}_look/look.jsonl $G/$sp.jsonl \
    --per-band $keep 2>&1 | tee -a $G/generate.log
done
md5sum $(ls $G/dev.jsonl $G/test.jsonl 2>/dev/null) | tee $G/MD5
log "done"
