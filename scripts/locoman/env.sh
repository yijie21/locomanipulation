# The paths, labels and helpers of one round of the LocoMan outer loop (docs/locoman.md 3.10). Every step script of this
# directory sources it with its own arguments, the round number first:
#
#   source "$(dirname "$0")/env.sh" "$@"
#
# `--mode handback|solo` (anywhere after the round; default handback) picks the teacher mode: handback is the mode of
# docs/locoman.md (the teacher corrects and hands back to the student), solo the one of docs/locoman_solo.md (the
# teacher finishes the task itself). The two keep their outputs, pools, sandboxes and loop families apart (below), and
# a step that differs in solo mode has its own script in solo/ (solo_step). The arguments left are in REST.
#
# Round 1: the student is checkpoint-70000, its baseline was measured in 3.2, its pools are built by 1b_pools.sh, the
# teacher starts from the adapter's empty seed. Round k > 1: the student is round k-1's candidate, it gets pools of its
# own (1b_pools.sh), the teacher starts from round k-1's final package (bench.seed), and the new candidate is trained
# from checkpoint-70000 on the correction data of rounds 1..k together (5_dataset.sh).
# shellcheck shell=bash

die() {
  echo "error: $*" >&2
  exit 1
}

ROUND=${1:-}
[[ $ROUND =~ ^[1-9][0-9]*$ ]] || die "usage: $(basename "$0") <round: 1, 2, ...> [--mode handback|solo]"
MODE=handback
REST=() # the step's own arguments, --mode taken out
shift
while [ $# -gt 0 ]; do
  case $1 in
    --mode)
      MODE=${2:-}
      shift
      ;;
    --mode=*) MODE=${1#--mode=} ;;
    *) REST+=("$1") ;;
  esac
  shift || true
done
case $MODE in
  handback)
    FAMILY=locoman_bc              # the loop family (scripts/rsi/families)
    BENCH=locomani.bench.locoman   # the bench adapter's module
    OUT=outputs/locoman            # the rounds' outputs
    SANDBOX=locoman-bc             # the rounds' loop sandboxes: <SANDBOX>-round<k>
    LABEL=gr00t                    # a later round's student: <LABEL>-round<k-1>
    POOLS=outputs/locoman_bench_pools
    M=""                           # what a hint for the next step adds to its command
    ;;
  solo)
    FAMILY=locoman_solo
    BENCH=locomani.bench.locoman_solo
    OUT=outputs/locoman/solo
    SANDBOX=locoman-solo
    LABEL=gr00t-solo
    POOLS=outputs/locoman_solo_pools
    M=" --mode solo"
    ;;
  *) die "--mode must be handback or solo, not '$MODE'" ;;
esac
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$REPO"

PY=third_party/SIMPLE/.venv/bin/python                            # simulation: evaluation, pools, harvest, dataset
G=third_party/LocoMan/train/.venv-gr00t/bin/python                # GR00T: the policy server and training
LPY=$REPO/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python # the RSI loop
BASE=datasets/locoman/data/sonic_six_mujoco_left
CKPT70K=datasets/locoman/models/gr00t/checkpoint-70000
COSMOS=datasets/locoman/models/gr00t/nvidia/Cosmos-Reason2-2B
GR00T_ROOT=third_party/LocoMan/train/repo/Isaac-GR00T
CUDA=/usr/local/cuda-12.8
ENDPOINT=tcp://127.0.0.1:5555
TASKS=(bc1 bc3 bc6)
HARVEST_REPS=4 # 4_harvest.sh: policy seeds per train_raw scene (the harvest command's own default is 2)
# 3_loop.sh: the loop's wall clock cap in hours (the loop's own default is 6: one iteration here took 7.3 h on
# 2026-12-21). The loop reads it at the end of an iteration; RSI_MAX_WALL_H in the calling shell replaces it.
LOOP_WALL_H=${RSI_MAX_WALL_H:-48}
# 3_loop.sh: minutes an Engineer still at work gets once half the drafts (rounded up) are in, then its draft is void; 0
# waits for ever. The loop's own default is 10: on 2026-12-22 it stopped bc3's Engineer in both iterations (bc3 has the
# longest episodes, and all drafts share one simulator). LOOP_LATE_MIN in the calling shell replaces it.
LOOP_LATE_MIN=${LOOP_LATE_MIN:-30}
# 2_sandbox.sh: how long a loop job waits for the one LocoMan bed (the bench default is 1 h; on 2026-12-21 two knob
# sweeps waited longer behind another draft's sweep and lost 4 of 10 rows each)
LOCK_WAIT_S=21600
# The round's episode judge: PlacedJudge (the box placed and at rest 1 s) for the pools, the loop (a pool's roots carry
# their judge) and the harvest. The evaluations (3.2, step 7) keep LocoMan's official checker.
JUDGE=placed
SANDBOXES=${LOCOMAN_SANDBOXES:-$HOME/workspace/code/rsi-scene} # where the rounds' loop sandboxes go

R=$OUT/round$ROUND                                # this round's outputs
S=$SANDBOXES/$SANDBOX-round$ROUND                 # this round's loop sandbox
H=$S/outputs/scene_rsi_20261016_hidden/$FAMILY    # its hidden tree: the gate and the sealed set
if [ "$ROUND" -eq 1 ]; then
  PREV=""
  L=outputs/locoman/locoman.json          # checkpoint-70000 at exec_steps 40
  STUDENT=gr00t-70k
  # the 2026-12-17 pools (official judge, roots not rerun) stay in outputs/locoman_bench_pools: round 1's first loop
  POOL_DIR=outputs/locoman_bench_pools_placed
  # solo: a copy of those strict pools (solo/1b_pools.sh makes it and adds how each failure went); never the original
  if [ "$MODE" = solo ]; then POOL_DIR=${POOLS}_round1; fi
  TEACHER_SEED=""                         # the adapter's empty seed package (decision Q23 A)
  BASELINE=$R/eval_70k                    # <BASELINE>_pilot and <BASELINE>_retention
else
  PREV=$OUT/round$((ROUND - 1))
  L=$R/locoman.json                       # 1_serve.sh writes it: round 1's config with round k-1's candidate
  STUDENT=$LABEL-round$((ROUND - 1))
  POOL_DIR=${POOLS}_round$ROUND
  TEACHER_SEED=$PREV/teacher_final/skills # 4_harvest.sh of round k-1 exports it
  BASELINE=$PREV/eval_cand                # round k-1's evaluation of its candidate, the student of this round
fi
B="--set policy=$ENDPOINT --set student=$STUDENT --set render=true --set locoman_config=$L --set pool_dir=$POOL_DIR"
B="$B --set judge=$JUDGE"
export PYTHONPATH=src

# What a systemd unit gets from this shell: a unit starts from the user manager's environment, not the shell's, so
# ~/.bashrc's LOCOMANI_WORKSPACE (scripts/paths.sh) would be missing and locomani.paths would fall back to /workspace
# (the loop's roles keep their scratch directories under its tmp: LOCOMANI_TMP, else <LOCOMANI_WORKSPACE>/tmp).
# RSI_MODEL is the model of the loop's roles (step 3; unset: the default in scripts/rsi/state.py).
UNIT_ENV=()
for _v in LOCOMANI_WORKSPACE LOCOMANI_TMP RSI_MODEL; do
  if [ -n "${!_v:-}" ]; then UNIT_ENV+=(--setenv="$_v=${!_v}"); fi
done
ROLE_SCRATCH=${LOCOMANI_TMP:-${LOCOMANI_WORKSPACE:-/workspace}/tmp} # locomani.paths.TMP as the units see it

need() { [ -e "$1" ] || die "$1 is missing: $2"; }
# solo_step "$@": in solo mode, hand this step over to its solo script (solo/<the same name>), with the same arguments
solo_step() {
  if [ "$MODE" = solo ]; then exec "$REPO/scripts/locoman/solo/$(basename "$0")" "$@"; fi
}
unit_active() { systemctl --user is-active -q "$1"; }
port_busy() { ss -ltn 2>/dev/null | grep -q ":${ENDPOINT##*:} "; }

# start_unit <unit> <MemoryMax> <log> [systemd-run options ...] -- <command ...>
# A detached systemd user unit: over its memory cap only this job stops (not VS Code or the desktop), and its log starts
# empty. Relative log paths are below the repository. The unit gets this shell's PATH and UNIT_ENV; a --setenv of the
# caller's replaces one of the same name, as systemd-run refuses a name set twice ("Invalid environment block").
start_unit() {
  local unit=$1 mem=$2 log=$3 opts=() envs=() rest=() o k i
  shift 3
  while [ $# -gt 0 ] && [ "$1" != -- ]; do
    opts+=("$1")
    shift
  done
  [ "${1:-}" = -- ] || die "start_unit: no -- before the command"
  shift
  for o in --setenv=PATH="$PATH" "${UNIT_ENV[@]}" "${opts[@]}"; do
    if [[ $o != --setenv=* ]]; then
      rest+=("$o")
      continue
    fi
    k=${o#--setenv=}
    k=${k%%=*}
    for i in "${!envs[@]}"; do
      if [[ ${envs[i]} == --setenv="$k"=* ]]; then unset 'envs[i]'; fi
    done
    envs+=("$o")
  done
  if unit_active "$unit"; then die "$unit is still running (stop it with: systemctl --user stop $unit)"; fi
  systemctl --user reset-failed "$unit" 2>/dev/null || true
  case $log in /*) ;; *) log=$REPO/$log ;; esac
  mkdir -p "$(dirname "$log")"
  systemd-run --user --quiet --unit="$unit" "${envs[@]}" -p MemoryMax="$mem" \
    -p StandardOutput=truncate:"$log" -p StandardError=inherit "${rest[@]}" "$@"
  echo "started $unit (memory cap $mem), log $log"
  echo "  running? systemctl --user is-active $unit    stop: systemctl --user stop $unit"
}

# wait_serving <unit> <log>: until the GR00T server prints its "serving" line (at most 10 minutes)
wait_serving() {
  local _
  for _ in $(seq 1 120); do
    if grep -q '"serving"' "$2" 2>/dev/null; then
      grep '"serving"' "$2" | tail -n 1
      return 0
    fi
    unit_active "$1" || die "$1 stopped before serving: see $2 and journalctl --user -u $1"
    sleep 5
  done
  die "$1 is not serving after 10 minutes: see $2"
}

entries() { cat "$POOL_DIR/train_raw/$1/$2/entries.jsonl" 2>/dev/null | wc -l; }
pool_counts() {
  local t
  for t in "${TASKS[@]}"; do echo "  $t: P $(entries "$t" P)  A $(entries "$t" A)  S $(entries "$t" S)"; done
}
pools_full() {
  local t p
  for t in "${TASKS[@]}"; do
    for p in P A S; do [ "$(entries "$t" "$p")" -ge 60 ] || return 1; done
  done
}
