#!/bin/bash
# Step 3 of a round: the teacher's RSI inner loop in the round's sandbox, in the systemd user unit locoman-loop (memory
# cap 24G), log <sandbox>/loop.log. The roles call `claude -p` (model cost: it stops at the cap, default 100 USD); it also
# stops after two iterations without progress and at the wall clock cap (48 h, env.sh; checked at the end of an
# iteration), then runs the final package on the sealed set. `--stub` runs one iteration with canned role answers
# instead (no model calls) to check the plumbing. Needs step 1's server.
#
#   scripts/locoman/3_loop.sh <round> [<cost cap in USD> | --stub] [--mode handback|solo]
#   RSI_MAX_WALL_H=72 scripts/locoman/3_loop.sh <round> ...     # another wall clock cap, in hours
#   LOOP_LATE_MIN=45 scripts/locoman/3_loop.sh <round> ...      # minutes a late Engineer gets (30, env.sh; 0: no limit)
#   RSI_MODEL=<model id> scripts/locoman/3_loop.sh <round> ...  # the roles' model (default: scripts/rsi/state.py)
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"

arg=${REST[0]:-100}
[[ $LOOP_WALL_H =~ ^[0-9]+([.][0-9]+)?$ ]] || die "RSI_MAX_WALL_H must be a number of hours: $LOOP_WALL_H"
[[ $LOOP_LATE_MIN =~ ^[0-9]+([.][0-9]+)?$ ]] || die "LOOP_LATE_MIN must be a number of minutes: $LOOP_LATE_MIN"
# the roles' scratch directories go under it (state.SCRATCH_ROOT); checked for --stub too, whose roles are canned
if ! mkdir -p "$ROLE_SCRATCH" 2>/dev/null || [ ! -w "$ROLE_SCRATCH" ]; then
  die "the roles' scratch directory $ROLE_SCRATCH is not writable: export LOCOMANI_WORKSPACE (scripts/paths.sh), e.g. in ~/.bashrc"
fi
need "$S/scripts/rsi/loop.py" "build the sandbox first: scripts/locoman/2_sandbox.sh $ROUND$M"
unit_active locoman-serve || die "the round's server is not running: scripts/locoman/1_serve.sh $ROUND$M"
if [ "$arg" = --stub ]; then
  run=(run "$FAMILY" --stub --max-iters 1)
  cost=()
else
  [[ $arg =~ ^[0-9]+([.][0-9]+)?$ ]] || die "the cost cap must be a number of USD, or --stub: $arg"
  command -v claude >/dev/null || die "claude is not on PATH (the roles run claude -p)"
  run=(run "$FAMILY")
  cost=(--setenv=RSI_COST_CAP_USD="$arg")
fi
run+=(--engineer-late-min "$LOOP_LATE_MIN")

start_unit locoman-loop 24G "$S/loop.log" --working-directory="$S" --setenv=RSI_GPUS=0 \
  --setenv=RSI_MAX_WALL_H="$LOOP_WALL_H" "${cost[@]}" -- "$LPY" scripts/rsi/loop.py "${run[@]}"
echo "  wall clock cap: $LOOP_WALL_H h (RSI_MAX_WALL_H; the hours the loop stood stopped do not count)"
echo "  a late Engineer gets $LOOP_LATE_MIN min once half the drafts are in (LOOP_LATE_MIN; 0: no limit)"
echo "  progress and cost: (cd $S && $LPY scripts/rsi/loop.py status $FAMILY)"
echo "  when the unit has stopped: $H/sealed/summary.json (final package, sealed wins); then scripts/locoman/4_harvest.sh $ROUND$M"
