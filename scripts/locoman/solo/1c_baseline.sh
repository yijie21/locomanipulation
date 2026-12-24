#!/bin/bash
# Step 1c of solo round 1: the first student's (checkpoint-70000) strict baseline on the official scenes: the pilot set
# (BC1, BC3, BC6: 180 episodes) under PlacedJudge, each row with both verdicts (strict and official) and the failure
# class (python -m locomani.locoman.solo.evaluate), 4 processes, then merge, in the systemd user unit locoman-eval
# (memory cap 36G), log <round>/eval_70k.log. Writes <round>/eval_70k_pilot: round 1's report pairs the candidate
# with it, every later round reports against it too. A rerun resumes the shards. Needs step 1's server (70k).
#
#   scripts/locoman/1c_baseline.sh 1 --mode solo
set -euo pipefail
source "$(dirname "$0")/../env.sh" "$@" --mode solo

[ "$ROUND" -eq 1 ] || die "the baseline of round $ROUND is round $((ROUND - 1))'s evaluation (${BASELINE}_pilot); the 70k baseline belongs to round 1"
if [ "${REST[0]:-}" = --run ]; then # inside the unit
  for i in 0 1 2 3; do
    "$PY" -m locomani.locoman.solo.evaluate run --out-dir "${BASELINE}_pilot" --shard "$i/4" \
      --policy "$ENDPOINT" --locoman-config "$L" >"${BASELINE}_pilot_$i.log" 2>&1 &
  done
  wait
  "$PY" -m locomani.locoman.solo.evaluate merge --out-dir "${BASELINE}_pilot" --num-shards 4
  exit 0
fi

unit_active locoman-serve || die "the round's server is not running: scripts/locoman/1_serve.sh $ROUND$M"
if [ -e "${BASELINE}_pilot/all_eval_results.jsonl" ]; then die "${BASELINE}_pilot/all_eval_results.jsonl exists: the baseline is measured"; fi
if unit_active locoman-pools; then
  echo "warning: locoman-pools is running: both share the student's server and the machine's memory; better one after the other"
fi
mkdir -p "$R"
start_unit locoman-eval 36G "$R/eval_70k.log" --working-directory="$REPO" -- \
  "$REPO/scripts/locoman/solo/1c_baseline.sh" "$ROUND" --run
echo "  180 episodes under the strict judge, about half an hour; result: ${BASELINE}_pilot/all_eval_results.jsonl"
