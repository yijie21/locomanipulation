#!/bin/bash
# Step 7c of a solo round: pair the candidate's strict episodes with the round's student (the baseline: checkpoint-70000
# in round 1, round k-1's candidate in round k) and report (python -m locomani.locoman.solo.evaluate report):
# <round>/report.md and .json. The pass: the pooled BC1 + BC3 + BC6 strict success, paired, has a 95 % interval whose
# lower bound is above 0. Also in the report, for reading only: the official verdict of the same episodes, each task
# alone, the failure classes of both students (counts, shares, change), from round 2 on the same against
# checkpoint-70000, and the retention tasks when 7b ran with --retention (against the 70k student's official retention
# run of the handback mode). The script prints the verdict and the classes and stops nothing: what comes next is the
# operator's decision.
#
#   scripts/locoman/7c_report.sh <round> --mode solo
set -euo pipefail
source "$(dirname "$0")/../env.sh" "$@" --mode solo
FIRST=$OUT/round1/eval_70k_pilot/all_eval_results.jsonl                    # solo/1c_baseline.sh
RETENTION_70K=outputs/locoman/round1/eval_70k_retention/all_eval_results.jsonl # docs/locoman.md 3.2 (official judge)

if unit_active locoman-eval; then die "the evaluation is still running (scripts/locoman/status.sh $ROUND$M)"; fi
base=${BASELINE}_pilot/all_eval_results.jsonl
cand=$R/eval_cand_pilot/all_eval_results.jsonl
if [ "$ROUND" -eq 1 ]; then
  label=70k
  need "$base" "the 70k student's strict baseline (scripts/locoman/1c_baseline.sh 1$M)"
else
  label=S$((ROUND - 1))
  need "$base" "round $((ROUND - 1))'s evaluation of its candidate (scripts/locoman/7b_eval.sh $((ROUND - 1))$M)"
fi
need "$cand" "the candidate's strict results (scripts/locoman/7b_eval.sh $ROUND$M)"
args=(--baseline "$label=$base" --candidate "S$ROUND=$cand" --out-json "$R/report.json" --out-md "$R/report.md")
if [ "$ROUND" -gt 1 ]; then
  if [ -e "$FIRST" ]; then
    args+=(--first "70k=$FIRST")
  else
    echo "warning: $FIRST is missing: no tables against the 70k student (scripts/locoman/1c_baseline.sh 1$M)"
  fi
fi
if [ -e "$R/eval_cand_retention/all_eval_results.jsonl" ]; then
  if [ -e "$RETENTION_70K" ]; then
    args+=(--retention-baseline "70k=$RETENTION_70K")
    args+=(--retention-candidate "S$ROUND=$R/eval_cand_retention/all_eval_results.jsonl")
  else
    echo "warning: $RETENTION_70K is missing: no retention table (docs/locoman.md 3.2 measures it)"
  fi
fi
"$PY" -m locomani.locoman.solo.evaluate report "${args[@]}"
echo "the next round, if it is run: scripts/locoman/1_serve.sh $((ROUND + 1))$M (after stopping locoman-serve-cand)."
echo "Nothing stops by itself on a FAIL: read $R/report.md and decide."
