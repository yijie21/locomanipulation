#!/bin/bash
# Step 5 of a round: the correction dataset of rounds 1..k together (every round's harvest keeps its own rescues, even of
# the same scene and seed: locomani.locoman.dataset.harvest), its third-person videos for people to watch
# (locomani.locoman.views: the robot over its shoulder, the episode's head-camera video inset) and the learnability check
# against the demonstrations, in the foreground (minutes). Writes <round>/corr, <round>/corr_third_person and
# <round>/learnability.json.
#
#   scripts/locoman/5_dataset.sh <round>
set -euo pipefail
source "$(dirname "$0")/env.sh" "${1:-}"

if unit_active locoman-harvest; then die "the harvest is still running (scripts/locoman/status.sh $ROUND)"; fi
roots=()
for k in $(seq 1 "$ROUND"); do
  d=outputs/locoman/round$k/harvest
  need "$d" "round $k's harvest (scripts/locoman/4_harvest.sh $k)"
  echo "round $k: $(find "$d" -path '*/rescues/*.pkl' | wc -l) verified rescues in $d"
  roots+=("$d")
done
for d in "$R/corr" "$R/corr_third_person"; do
  if [ -e "$d" ]; then die "$d exists: move it away to build it again"; fi
done

"$PY" -m locomani.locoman.dataset --base-dir "$BASE" --out-dir "$R/corr" --harvest-roots "${roots[@]}" \
  --third-person-dir "$R/corr_third_person" --locoman-config "$L"
"$PY" -m locomani.locoman.learnability --sources demo="$BASE" corr="$R/corr" --out "$R/learnability.json"
echo "next: scripts/locoman/6_train.sh $ROUND (stops the GR00T server: training needs the machine's memory)"
