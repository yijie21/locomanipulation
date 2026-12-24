#!/bin/bash
# Where a round stands: the state of every step's systemd unit, the round's pools and what each step has written, and
# the loop's own status line when the sandbox exists. Read-only.
#
#   scripts/locoman/status.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"

echo "round $ROUND ($MODE): student $STUDENT ($L), outputs $R, sandbox $S"
echo "units:"
for u in locoman-serve locoman-pools locoman-loop locoman-harvest locoman-train locoman-serve-cand locoman-eval; do
  printf '  %-20s %s\n' "$u" "$(systemctl --user is-active "$u" 2>/dev/null || true)"
done
echo "pools ($POOL_DIR, 60 each):"
pool_counts
have() { if [ -e "$1" ]; then echo "yes"; else echo "no"; fi; }
echo "steps:"
echo "  2 sandbox           $(have "$S/scripts/rsi/loop.py")"
echo "  3 sealed summary    $(have "$H/sealed/summary.json")"
echo "  4 teacher_final     $(have "$R/teacher_final/skills")   rescues $(find "$R/harvest" -path '*/rescues/*.pkl' 2>/dev/null | wc -l)"
echo "  5 corr dataset      $(have "$R/corr/meta/info.json")"
echo "  6 checkpoint-1200   $(have "$R/train/checkpoint-1200")   6b candidate_runtime.txt $(have "$R/candidate_runtime.txt")"
for ts in pilot retention; do
  echo "  7 eval_cand_$ts $(cat "$R"/eval_cand_"$ts"/shards/*.jsonl 2>/dev/null | wc -l) rows, merged $(have "$R/eval_cand_$ts/all_eval_results.jsonl")"
done
echo "  7c report.md        $(have "$R/report.md")"
if [ "$MODE" = solo ]; then
  echo "  1b failure classes  $(have "$R/failure_classes.json")"
  echo "  1c 70k strict pilot $(have "$OUT/round1/eval_70k_pilot/all_eval_results.jsonl")"
fi
if [ -f "$S/scripts/rsi/loop.py" ]; then
  echo "loop:"
  (cd "$S" && "$LPY" scripts/rsi/loop.py status "$FAMILY" 2>&1 | tail -n 5) || true
fi
