#!/bin/bash
# Step 7b of a solo round: evaluate the candidate on the official scenes under the strict judge: the pilot set (BC1,
# BC3, BC6: 180 episodes), each row with both verdicts (strict and official) and the failure class
# (python -m locomani.locoman.solo.evaluate), 4 processes, then merge, in the systemd user unit locoman-eval (memory
# cap 36G), log <round>/eval_cand.log. Writes <round>/eval_cand_pilot. With `--retention` (the final student) the
# retention set (300 episodes) follows under the official judge, as in the handback mode: <round>/eval_cand_retention.
# A rerun resumes the shards. Needs 7a's server.
#
#   scripts/locoman/7b_eval.sh <round> --mode solo [--retention]
set -euo pipefail
source "$(dirname "$0")/../env.sh" "$@" --mode solo

retention=0
run=0
for a in "${REST[@]}"; do
  case $a in
    --retention) retention=1 ;;
    --run) run=1 ;;
    *) die "unknown argument $a (usage: 7b_eval.sh <round> --mode solo [--retention])" ;;
  esac
done
if [ "$run" -eq 1 ]; then # inside the unit
  for i in 0 1 2 3; do
    "$PY" -m locomani.locoman.solo.evaluate run --out-dir "$R/eval_cand_pilot" --shard "$i/4" \
      --policy "$ENDPOINT" --locoman-config "$L" >"$R/eval_cand_pilot_$i.log" 2>&1 &
  done
  wait
  "$PY" -m locomani.locoman.solo.evaluate merge --out-dir "$R/eval_cand_pilot" --num-shards 4
  if [ "$retention" -eq 1 ]; then
    for i in 0 1 2 3; do
      "$PY" -m locomani.locoman.evaluate run --task-set retention --out-dir "$R/eval_cand_retention" --shard "$i/4" \
        --policy "$ENDPOINT" --locoman-config "$L" >"$R/eval_cand_retention_$i.log" 2>&1 &
    done
    wait
    "$PY" -m locomani.locoman.evaluate merge --task-set retention --out-dir "$R/eval_cand_retention" --num-shards 4
  fi
  exit 0
fi

unit_active locoman-serve-cand || die "the candidate's server is not running: scripts/locoman/7a_serve_candidate.sh $ROUND$M"
extra=()
if [ "$retention" -eq 1 ]; then extra=(--retention); fi
start_unit locoman-eval 36G "$R/eval_cand.log" --working-directory="$REPO" -- \
  "$REPO/scripts/locoman/solo/7b_eval.sh" "$ROUND" "${extra[@]}" --run
echo "  strict pilot (180 episodes)$([ "$retention" -eq 1 ] && echo ', then the official retention set (300)')"
echo "  next, when the unit has stopped: scripts/locoman/7c_report.sh $ROUND$M"
