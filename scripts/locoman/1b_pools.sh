#!/bin/bash
# Step 1b: the failure pools of the round's student, P, A and S of bc1, bc3 and bc6, 60 entries each (BC6 from perturbed
# starts), judged by JUDGE (env.sh: placed), in the systemd user unit locoman-pools (memory cap 32G): at most 6 builds
# at once, each peaks at about 4.8 GB. A failure is kept only when the student, run on alone from its root twice more,
# fails both times (pools.py). Needs step 1's server. A rerun tops the pools up where they stopped.
#
#   scripts/locoman/1b_pools.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"
solo_step "$@" # --mode solo: solo/1b_pools.sh

if [ "${REST[0]:-}" = --run ]; then # inside the unit
  mkdir -p "$R/pools"
  one_pool() {
    local rc=0
    # shellcheck disable=SC2086  # $B is a list of --set arguments
    "$PY" -m locomani.bench.locoman pools --task "$1" --pool "$2" --count 60 $B >"$R/pools/pool_$1_$2.log" 2>&1 || rc=$?
    echo "pool $1 $2 exit=$rc $(date +%T)"
  }
  export -f one_pool
  export PY B R
  for t in bc6 bc3 bc1; do for p in P A S; do echo "$t $p"; done; done | xargs -P 6 -L 1 bash -c 'one_pool "$0" "$1"'
  echo "entries in $POOL_DIR:"
  pool_counts
  exit 0
fi

unit_active locoman-serve || die "the round's server is not running: scripts/locoman/1_serve.sh $ROUND"
echo "pools of $STUDENT in $POOL_DIR now:"
pool_counts
start_unit locoman-pools 32G "$R/pools.log" --working-directory="$REPO" -- "$REPO/scripts/locoman/1b_pools.sh" "$ROUND" --run
echo "  per pool: $R/pools/pool_<task>_<pool>.log; judge=$JUDGE, two student reruns per root"
