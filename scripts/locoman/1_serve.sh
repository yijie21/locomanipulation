#!/bin/bash
# Step 1 of a round: the GR00T server of the round's student on tcp://127.0.0.1:5555, in the systemd user unit
# locoman-serve (memory cap 14G). Round 1 serves checkpoint-70000 (outputs/locoman/locoman.json); round k > 1 first
# writes its own LocomanConfig, round 1's with round k-1's candidate as the checkpoint. Waits until the server serves.
#
#   scripts/locoman/1_serve.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"

mkdir -p "$R"
if [ "$ROUND" -gt 1 ] && [ ! -f "$L" ]; then
  need "$PREV/candidate_runtime.txt" "run 6b_export.sh $((ROUND - 1))$M first"
  python3 - "$PREV/candidate_runtime.txt" outputs/locoman/locoman.json "$L" <<'EOF'
import json
import sys
from pathlib import Path

runtime, base, out = sys.argv[1:]
cfg = json.loads(Path(base).read_text())
cfg["checkpoint"] = Path(runtime).read_text().strip()
Path(out).write_text(json.dumps(cfg) + "\n")
print(f"wrote {out}: {cfg}")
EOF
fi
need "$L" "the round's LocomanConfig (docs/locoman.md 1.4)"
if port_busy; then die "port ${ENDPOINT##*:} is in use (another GR00T server?): scripts/locoman/status.sh $ROUND$M"; fi

echo "round $ROUND ($MODE) student: $STUDENT, $(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$L")"
start_unit locoman-serve 14G "$R/serve.log" --working-directory="$REPO" --setenv=PYTHONPATH=src -- \
  "$REPO/$G" -m locomani.locoman.serve --endpoint "$ENDPOINT" --policy gr00t --locoman-config "$L" \
  --gr00t-root "$GR00T_ROOT"
wait_serving locoman-serve "$REPO/$R/serve.log"
