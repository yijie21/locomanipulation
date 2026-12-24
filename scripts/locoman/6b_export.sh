#!/bin/bash
# Step 6b of a round: merge the trained weights into checkpoint-70000 with WiSE 0.85 / 0.55 / 0.35 and write the
# candidate's runtime directory (train --mode prepare_wise), in a memory-capped (56G) systemd unit in the foreground.
# Writes <round>/export and <round>/candidate_runtime.txt (the path the candidate's server and round k+1 serve).
#
#   scripts/locoman/6b_export.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"

if unit_active locoman-train; then die "training is still running (scripts/locoman/status.sh $ROUND$M)"; fi
ckpt=$R/train/checkpoint-1200
need "$ckpt" "train first (scripts/locoman/6_train.sh $ROUND$M), or see $R/train.log"
if [ -e "$R/candidate_runtime.txt" ]; then die "$R/candidate_runtime.txt exists: the candidate is exported"; fi

TP=$REPO/$(dirname "$G"):$CUDA/bin:$PATH
T=(--base-dataset "$BASE" --corr-dataset "$R/corr" --cosmos "$COSMOS" --locoman-config "$L" --locoman-set "checkpoint=$CKPT70K")
systemd-run --user --quiet --wait --pipe --collect --working-directory="$REPO" "${UNIT_ENV[@]}" --setenv=PYTHONPATH=src \
  --setenv=CUDA_HOME="$CUDA" --setenv=PATH="$TP" -p MemoryMax=56G "$REPO/$G" -m locomani.locoman.train \
  --mode prepare_wise --output-dir "$R/export" "${T[@]}" --tuned-ckpt "$ckpt" --out-runtime-file "$R/candidate_runtime.txt"
echo "candidate runtime: $(cat "$R/candidate_runtime.txt")"
echo "next: scripts/locoman/7a_serve_candidate.sh $ROUND$M"
