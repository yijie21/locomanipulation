#!/bin/bash
# Step 5 of a solo round: the training dataset of solo rounds 1..k together (locomani.locoman.dataset), its third-person
# videos for people to watch and the learnability check against the demonstrations, in the foreground (minutes). A solo
# episode enters from its takeover tick to the judge's success, the still second at the end included: every frame is
# the teacher's, all with the same weight, and none of the student's frames before the takeover. The harvest was judged
# by PlacedJudge already (the solo bed has no other judge on training scenes), so there is no placed audit here.
# Writes <round>/corr, <round>/corr_third_person and <round>/learnability.json. Under 20 episodes in all it warns
# (decision Q20: train from 20 on) and still builds the dataset.
#
#   scripts/locoman/5_dataset.sh <round> --mode solo
set -euo pipefail
source "$(dirname "$0")/../env.sh" "$@" --mode solo
MIN_EPISODES=20

if unit_active locoman-harvest; then die "the harvest is still running (scripts/locoman/status.sh $ROUND$M)"; fi
for d in "$R/corr" "$R/corr_third_person"; do
  if [ -e "$d" ]; then die "$d exists: move it away to build it again"; fi
done
roots=()
total=0
for k in $(seq 1 "$ROUND"); do
  d=$OUT/round$k/harvest
  need "$d" "solo round $k's harvest (scripts/locoman/4_harvest.sh $k$M)"
  n=$(find "$d" -path '*/rescues/*.pkl' | wc -l)
  echo "solo round $k: $n verified episodes ($d)"
  total=$((total + n))
  roots+=("$d")
done
if [ "$total" -lt "$MIN_EPISODES" ]; then
  echo "warning: $total verified episodes in all, fewer than $MIN_EPISODES: too few to train on (decision Q20)"
fi

"$PY" -m locomani.locoman.dataset --base-dir "$BASE" --out-dir "$R/corr" --harvest-roots "${roots[@]}" \
  --third-person-dir "$R/corr_third_person" --locoman-config "$L"
"$PY" -m locomani.locoman.learnability --sources demo="$BASE" corr="$R/corr" --out "$R/learnability.json"
echo "next: scripts/locoman/6_train.sh $ROUND$M (stops the GR00T server: training needs the machine's memory)"
