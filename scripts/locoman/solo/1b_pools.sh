#!/bin/bash
# Step 1b of a solo round: the failure pools of the round's student, P, A and S of bc1, bc3 and bc6, 60 entries each,
# with the record of how every failure went (python -m locomani.bench.locoman_solo; docs/locoman_solo.md), in the
# systemd user unit locoman-pools (memory cap 32G), at most 6 processes at once.
#
# Round 1: the student is checkpoint-70000 and its strict pools exist (the handback mode's, 540 roots): they are copied
# to this mode's own directory (the originals are never written) and `classify` reruns the student once from every root,
# a tracker watching, to record how it fails there. Round k > 1: the pools are built for round k-1's candidate with the
# solo find_root, which records the failure while it finds the root (two more student reruns per root, as in the
# handback mode). Then the classes of the nine pools go to <round>/failure_classes.json, printed beside the round
# before. Needs step 1's server. A rerun goes on where it stopped.
#
#   scripts/locoman/1b_pools.sh <round> --mode solo
set -euo pipefail
source "$(dirname "$0")/../env.sh" "$@" --mode solo
POOL_SOURCE=outputs/locoman_bench_pools_placed # round 1: the 70k student's strict pools (handback mode, 2026-12-20)

classes() { # the pools' failure classes: <round>/failure_classes.json, and a table beside the round before
  # shellcheck disable=SC2086  # $B is a list of --set arguments
  "$PY" -m "$BENCH" classes $B >"$R/failure_classes.json"
  python3 - "$R/failure_classes.json" "${PREV:+$PREV/failure_classes.json}" <<'PYEOF'
import json
import sys
from pathlib import Path

now = json.loads(Path(sys.argv[1]).read_text())
old = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
before = json.loads(old.read_text()) if old is not None and old.is_file() else None


def share(d):
    n = sum(d.values())
    return {k: (v, 100 * v / n if n else 0.0) for k, v in d.items()}


a, b = share(now["all"]), share(before["all"]) if before else {}
print(f"failure classes of the pools ({sys.argv[1]}):")
for cls, (n, pct) in a.items():
    was = f"   round before: {b[cls][0]:4d} ({b[cls][1]:5.1f} %)" if cls in b else ""
    print(f"  {cls:14s} {n:4d} ({pct:5.1f} %){was}")
gap = [
    f"{k}/{p} {v['classified']}/{v['entries']}"
    for k, t in now.items() if k != "all" for p, v in t.items() if v["classified"] < v["entries"]
]
if gap:
    print("warning: roots without a failure record: " + ", ".join(gap) + " (run this step again)")
PYEOF
}

if [ "${REST[0]:-}" = --run ]; then # inside the unit
  mkdir -p "$R/pools"
  one_pool() {
    local rc=0
    # shellcheck disable=SC2086  # $B is a list of --set arguments
    if [ "$ROUND" -eq 1 ]; then
      "$PY" -m "$BENCH" classify --task "$1" --pool "$2" $B >"$R/pools/pool_$1_$2.log" 2>&1 || rc=$?
    else
      "$PY" -m "$BENCH" pools --task "$1" --pool "$2" --count 60 $B >"$R/pools/pool_$1_$2.log" 2>&1 || rc=$?
    fi
    echo "pool $1 $2 exit=$rc $(date +%T)"
  }
  export -f one_pool
  export PY B R ROUND BENCH
  for t in bc6 bc3 bc1; do for p in P A S; do echo "$t $p"; done; done | xargs -P 6 -L 1 bash -c 'one_pool "$0" "$1"'
  echo "entries in $POOL_DIR:"
  pool_counts
  classes
  exit 0
fi

unit_active locoman-serve || die "the round's server is not running: scripts/locoman/1_serve.sh $ROUND$M"
if unit_active locoman-eval; then
  echo "warning: locoman-eval is running: both share the student's server and the machine's memory; better one after the other"
fi
mkdir -p "$R"
if [ "$ROUND" -eq 1 ] && [ ! -d "$POOL_DIR" ]; then
  need "$POOL_SOURCE/train_raw" "the 70k student's strict pools (handback mode: scripts/locoman/1b_pools.sh 1)"
  cp -rL "$POOL_SOURCE" "$POOL_DIR" # -L: a linked source is copied, never written through
  echo "copied $POOL_SOURCE to $POOL_DIR (the copy gets the failure records; the original is not written)"
fi
echo "pools of $STUDENT in $POOL_DIR now:"
pool_counts
start_unit locoman-pools 32G "$R/pools.log" --working-directory="$REPO" -- \
  "$REPO/scripts/locoman/solo/1b_pools.sh" "$ROUND" --run
if [ "$ROUND" -eq 1 ]; then
  echo "  per pool: $R/pools/pool_<task>_<pool>.log; one tracked student rerun per root (540 roots)"
else
  echo "  per pool: $R/pools/pool_<task>_<pool>.log; judge=$JUDGE, two student reruns per root"
fi
echo "  when the unit has stopped: $R/failure_classes.json, then scripts/locoman/2_sandbox.sh $ROUND$M"
if [ "$ROUND" -eq 1 ]; then echo "  the 70k student's strict baseline (once): scripts/locoman/1c_baseline.sh 1$M"; fi
