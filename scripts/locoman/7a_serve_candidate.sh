#!/bin/bash
# Step 7a of a round: the GR00T server of the round's candidate student (<round>/candidate_runtime.txt) on
# tcp://127.0.0.1:5555, in the systemd user unit locoman-serve-cand (memory cap 14G), at the round's cadence. Waits until
# it serves. Round k+1's student is this candidate (its 1_serve.sh starts the same model in locoman-serve).
#
#   scripts/locoman/7a_serve_candidate.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"

need "$R/candidate_runtime.txt" "export the candidate first: scripts/locoman/6b_export.sh $ROUND$M"
if unit_active locoman-train; then die "training is still running"; fi
if port_busy; then die "port ${ENDPOINT##*:} is in use (stop the other server: scripts/locoman/status.sh $ROUND$M)"; fi
runtime=$(cat "$R/candidate_runtime.txt")
start_unit locoman-serve-cand 14G "$R/serve_cand.log" --working-directory="$REPO" --setenv=PYTHONPATH=src -- \
  "$REPO/$G" -m locomani.locoman.serve --endpoint "$ENDPOINT" --policy gr00t --locoman-config "$L" \
  --locoman-set "checkpoint=$runtime" --gr00t-root "$GR00T_ROOT"
wait_serving locoman-serve-cand "$REPO/$R/serve_cand.log"
echo "next: scripts/locoman/7b_eval.sh $ROUND$M"
