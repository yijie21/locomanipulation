#!/bin/bash
# Step 6 of a round: train the round's candidate student with the P1-LoRA recipe (decision Q6 A), always from
# checkpoint-70000, on the base demonstrations mixed with <round>/corr (rounds 1..k), in the systemd user unit
# locoman-train (memory cap 56G), log <round>/train.log, output <round>/train/checkpoint-1200. Measured 2026-12-17: GPU
# 17.7 of 32 GB; host memory ~54 GB (26 GB of it the pinned CPU optimizer state), so this stops the GR00T server first
# and refuses while a simulation job runs or less than 55 GB is available. Prints the dry-run plan first.
#
#   scripts/locoman/6_train.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"

need "$R/corr/meta/info.json" "build the correction dataset first: scripts/locoman/5_dataset.sh $ROUND$M"
if [ -e "$R/train" ]; then die "$R/train exists: move it away to train again"; fi
for u in locoman-loop locoman-harvest locoman-pools locoman-eval; do
  if unit_active "$u"; then die "$u is running: training needs the machine's memory"; fi
done
for u in locoman-serve locoman-serve-cand; do
  if unit_active "$u"; then
    echo "stopping $u (training needs the machine's memory)"
    systemctl --user stop "$u"
  fi
done
avail=$(free -g | awk '/^Mem:/ {print $7}')
if [ "$avail" -lt 55 ]; then
  die "$avail GB of memory available, training needs about 54 GB: close large programs (a browser, ...) and retry"
fi

TP=$REPO/$(dirname "$G"):$CUDA/bin:$PATH # DeepSpeed finds ninja and nvcc here (docs/locoman.md 1.5)
T=(--base-dataset "$BASE" --corr-dataset "$R/corr" --cosmos "$COSMOS" --locoman-config "$L" --locoman-set "checkpoint=$CKPT70K")
PATH=$TP CUDA_HOME=$CUDA "$G" -m locomani.locoman.train --mode train --output-dir "$R/train" "${T[@]}" --dry-run >"$R/train_plan.json"
echo "plan: $R/train_plan.json"
start_unit locoman-train 56G "$R/train.log" --working-directory="$REPO" --setenv=PYTHONPATH=src \
  --setenv=CUDA_HOME="$CUDA" --setenv=PATH="$TP" -- "$REPO/$G" -m locomani.locoman.train --mode train \
  --output-dir "$R/train" "${T[@]}"
echo "  1200 steps, about 3 s each once warm; next, when the unit has stopped: scripts/locoman/6b_export.sh $ROUND$M"
