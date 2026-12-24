#!/bin/bash
# Step 5 of a round: the correction dataset of rounds 1..k together (every round's harvest keeps its own rescues, even of
# the same scene and seed: locomani.locoman.dataset.harvest), its third-person videos for people to watch
# (locomani.locoman.views: the robot over its shoulder, the episode's head-camera video inset) and the learnability check
# against the demonstrations, in the foreground (minutes). Only the rescues PlacedJudge passes go in: each round's
# harvest is audited once into round<k>/harvest_placed (locomani.locoman.placed: a rescue harvested under the official
# judge is replayed and released; one harvested with judge=placed passes as it is), and the dataset reads those.
# Writes <round>/corr, <round>/corr_third_person, <round>/learnability.json and any missing round<k>/harvest_placed.
#
#   scripts/locoman/5_dataset.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"
solo_step "$@" # --mode solo: solo/5_dataset.sh

if unit_active locoman-harvest; then die "the harvest is still running (scripts/locoman/status.sh $ROUND)"; fi
for d in "$R/corr" "$R/corr_third_person"; do
  if [ -e "$d" ]; then die "$d exists: move it away to build it again"; fi
done
roots=()
for k in $(seq 1 "$ROUND"); do
  d=outputs/locoman/round$k/harvest
  p=outputs/locoman/round$k/harvest_placed
  need "$d" "round $k's harvest (scripts/locoman/4_harvest.sh $k)"
  if [ ! -d "$p" ]; then
    lk=outputs/locoman/round$k/locoman.json # the config round k harvested with (env.sh's L of that round)
    if [ "$k" -eq 1 ]; then lk=outputs/locoman/locoman.json; fi
    "$PY" -m locomani.locoman.placed --harvest-root "$d" --out-dir "$p" --locoman-config "$lk"
  fi
  echo "round $k: $(find "$p" -path '*/rescues/*.pkl' | wc -l) of $(find "$d" -path '*/rescues/*.pkl' | wc -l)" \
    "verified rescues placed ($p)"
  roots+=("$p")
done

"$PY" -m locomani.locoman.dataset --base-dir "$BASE" --out-dir "$R/corr" --harvest-roots "${roots[@]}" \
  --third-person-dir "$R/corr_third_person" --locoman-config "$L"
"$PY" -m locomani.locoman.learnability --sources demo="$BASE" corr="$R/corr" --out "$R/learnability.json"
echo "next: scripts/locoman/6_train.sh $ROUND (stops the GR00T server: training needs the machine's memory)"
