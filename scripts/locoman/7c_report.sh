#!/bin/bash
# Step 7c of a round: pair the candidate's episodes with the round's student (the baseline: checkpoint-70000 in round 1,
# round k-1's candidate in round k) and judge it by decision Q20 (evaluate report): <round>/report.md and .json. From
# round 2 on also against checkpoint-70000: <round>/report_vs_70k.md and .json.
#
#   scripts/locoman/7c_report.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"
solo_step "$@" # --mode solo: solo/7c_report.sh

if unit_active locoman-eval; then die "the evaluation is still running (scripts/locoman/status.sh $ROUND)"; fi
report() { # report <baseline label> <baseline prefix> <output stem>
  local ts
  for ts in pilot retention; do
    need "$2_$ts/all_eval_results.jsonl" "the baseline's $ts results"
    need "$R/eval_cand_$ts/all_eval_results.jsonl" "the candidate's $ts results (scripts/locoman/7b_eval.sh $ROUND)"
  done
  "$PY" -m locomani.locoman.evaluate report \
    --baseline "$1=$2_pilot/all_eval_results.jsonl" --baseline "$1=$2_retention/all_eval_results.jsonl" \
    --candidate "R$ROUND=$R/eval_cand_pilot/all_eval_results.jsonl" \
    --candidate "R$ROUND=$R/eval_cand_retention/all_eval_results.jsonl" --out-json "$3.json" --out-md "$3.md"
}

if [ "$ROUND" -eq 1 ]; then
  report 70k "$BASELINE" "$R/report"
else
  report "R$((ROUND - 1))" "$BASELINE" "$R/report"
  report 70k outputs/locoman/round1/eval_70k "$R/report_vs_70k"
fi
echo "read $R/report.md. Passed: stop locoman-serve-cand, then round $((ROUND + 1)) starts with"
echo "scripts/locoman/1_serve.sh $((ROUND + 1)). Not passed: stop and review (decision Q12)."
