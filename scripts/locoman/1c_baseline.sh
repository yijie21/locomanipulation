#!/bin/bash
# Step 1c, solo mode only: the first student's (checkpoint-70000) strict baseline on the official scenes, the pilot set
# (180 episodes) under PlacedJudge with both verdicts and the failure class in every row (solo/1c_baseline.sh). The
# handback mode's baseline is the official one of docs/locoman.md 3.2 and has no step here.
#
#   scripts/locoman/1c_baseline.sh 1 --mode solo
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"
solo_step "$@" # --mode solo: solo/1c_baseline.sh
die "this step is the solo mode's: scripts/locoman/1c_baseline.sh $ROUND --mode solo (handback: docs/locoman.md 3.2)"
