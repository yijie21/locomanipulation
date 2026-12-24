#!/bin/bash
# Step 7b of a round: evaluate the candidate on the official scenes, the pilot set (180 episodes) then the retention set
# (300), 4 processes each, then merge, in the systemd user unit locoman-eval (memory cap 36G: a retention process takes
# more than a pilot one), log <round>/eval_cand.log. Writes <round>/eval_cand_pilot and <round>/eval_cand_retention.
# A rerun resumes the shards. Needs 7a's server.
#
#   scripts/locoman/7b_eval.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"
solo_step "$@" # --mode solo: solo/7b_eval.sh

if [ "${REST[0]:-}" = --run ]; then # inside the unit
  for ts in pilot retention; do
    for i in 0 1 2 3; do
      "$PY" -m locomani.locoman.evaluate run --task-set "$ts" --out-dir "$R/eval_cand_$ts" --shard "$i/4" \
        --policy "$ENDPOINT" --locoman-config "$L" >"$R/eval_cand_${ts}_$i.log" 2>&1 &
    done
    wait
    "$PY" -m locomani.locoman.evaluate merge --task-set "$ts" --out-dir "$R/eval_cand_$ts" --num-shards 4
  done
  exit 0
fi

unit_active locoman-serve-cand || die "the candidate's server is not running: scripts/locoman/7a_serve_candidate.sh $ROUND"
start_unit locoman-eval 36G "$R/eval_cand.log" --working-directory="$REPO" -- "$REPO/scripts/locoman/7b_eval.sh" "$ROUND" --run
echo "  about an hour; next, when the unit has stopped: scripts/locoman/7c_report.sh $ROUND"
