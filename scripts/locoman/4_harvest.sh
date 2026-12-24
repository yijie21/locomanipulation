#!/bin/bash
# Step 4 of a round: export the loop's final teacher package to <round>/teacher_final/skills (the next round's
# bench.seed), then run it on fresh student failures of the train_raw scenes, HARVEST_REPS policy seeds per scene
# (env.sh: 4), and keep the verified rescues (python -m locomani.bench.locoman harvest, bc1 then bc3 then bc6, one
# episode at a time), in the systemd user unit locoman-harvest (memory cap 16G), log <round>/harvest.log. The episodes
# are judged by JUDGE (env.sh: placed, PlacedJudge: the box placed and at rest for 1 s, not the official first
# contact). Refuses when the loop accepted no package (final = seed), and when <round>/teacher_final holds another
# loop's package. Needs step 1's server.
#
#   scripts/locoman/4_harvest.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"

if [ "${REST[0]:-}" = --run ]; then # inside the unit
  for t in "${TASKS[@]}"; do
    rc=0
    # shellcheck disable=SC2086  # $B is a list of --set arguments
    "$PY" -m "$BENCH" harvest "$t" --skills "$R/teacher_final/skills" --out "$R/harvest/$t" \
      --reps "$HARVEST_REPS" $B || rc=$?
    echo "harvest $t exit=$rc $(date +%T)"
  done
  echo "verified rescues: $(find "$R/harvest" -path '*/rescues/*.pkl' | wc -l)"
  exit 0
fi

if unit_active locoman-loop; then die "the loop is still running (scripts/locoman/status.sh $ROUND$M)"; fi
need "$H/sealed/summary.json" "the loop has not finished: it runs the sealed set when it stops"
final=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["final"])' "$H/sealed/summary.json")
if [ "$final" = seed ]; then die "the loop accepted no package (final = seed): stop and review before harvesting"; fi
need "$H/gate/$final/cand/skills/skill.py" "the final package of $H/sealed/summary.json"
if [ ! -d "$R/teacher_final/skills" ]; then
  python3 - "$H/gate/$final/cand/skills" "$R/teacher_final" "$final" "$H/sealed/summary.json" <<'EOF'
import json
import shutil
import sys
from pathlib import Path

src, out, final, summary = sys.argv[1:]
shutil.copytree(src, Path(out) / "skills", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
note = dict(final=final, source=src, sealed=json.loads(Path(summary).read_text()))
(Path(out) / "source.json").write_text(json.dumps(note, indent=1) + "\n")
print(f"exported the final teacher package {final} to {out}/skills")
EOF
fi
python3 - "$R/teacher_final/source.json" "$H/gate/$final/cand/skills" <<'EOF' || die "$R/teacher_final is not this loop's final package: move it away"
import json
import sys

sys.exit(0 if json.load(open(sys.argv[1])).get("source") == sys.argv[2] else 1)
EOF
unit_active locoman-serve || die "the round's server is not running: scripts/locoman/1_serve.sh $ROUND$M"
if [ -e "$R/harvest" ]; then die "$R/harvest exists: move it away to harvest again"; fi

start_unit locoman-harvest 16G "$R/harvest.log" --working-directory="$REPO" -- "$REPO/scripts/locoman/4_harvest.sh" "$ROUND" --mode "$MODE" --run
echo "  $HARVEST_REPS policy seeds per train_raw scene, one episode at a time, judge=$JUDGE"
echo "  next, when the unit has stopped: scripts/locoman/5_dataset.sh $ROUND$M"
