#!/bin/bash
# Step 2 of a round: the loop sandbox <sandboxes>/locoman-bc-round<k> (solo mode: locoman-solo-round<k>, of the family
# locoman_solo; env.sh), built by scripts/rsi/sandbox.py, which draws the
# diagnostic and acceptance ids), its family file pointed at the round's student, LocomanConfig, pools and judge, with
# a 6 h wait for the one LocoMan bed (env.sh), and from round 2 on `bench.seed` = round k-1's final teacher package:
# the loop starts from it, it is the gate's first incumbent, and the sandbox's read-only copy shows it instead of the
# empty seed. Checks the sandbox (backend_bench.audit) and commits the edits in the sandbox's own git. No simulation.
#
#   scripts/locoman/2_sandbox.sh <round> [--mode handback|solo]
set -euo pipefail
source "$(dirname "$0")/env.sh" "$@"

if ! pools_full; then
  pool_counts
  die "the pools in $POOL_DIR are not full (60 per pool): scripts/locoman/1b_pools.sh $ROUND$M"
fi
need "$L" "scripts/locoman/1_serve.sh $ROUND$M writes it"
if [ -n "$TEACHER_SEED" ]; then need "$TEACHER_SEED/skill.py" "4_harvest.sh $((ROUND - 1))$M exports round $((ROUND - 1))'s final package"; fi
if [ -e "$S" ]; then die "$S exists (one sandbox per round)"; fi
if [ "$MODE" = solo ]; then # a root without its failure record still runs: its card and env.view.failure() are empty
  mkdir -p "$R"
  # shellcheck disable=SC2086  # $B is a list of --set arguments
  "$PY" -m "$BENCH" classes $B >"$R/failure_classes.json"
  python3 - "$R/failure_classes.json" <<'EOF'
import json
import sys

d = json.load(open(sys.argv[1]))
gap = [
    f"{k}/{p} {v['classified']}/{v['entries']}"
    for k, t in d.items() if k != "all" for p, v in t.items() if v["classified"] < v["entries"]
]
if gap:
    print("warning: roots without a failure record (scripts/locoman/1b_pools.sh --mode solo fills them): " + ", ".join(gap))
else:
    print("every root carries its failure record")
EOF
fi

python3 scripts/rsi/sandbox.py "$S" "$FAMILY"
cd "$S"
"$LPY" - "$FAMILY" "$ENDPOINT" "$STUDENT" "$L" "$POOL_DIR" "$TEACHER_SEED" "$ROUND" "$JUDGE" "$LOCK_WAIT_S" <<'EOF'
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "scripts/rsi")
family, endpoint, student, cfg, pool_dir, seed, rnd, judge, lock_wait_s = sys.argv[1:]
path = Path(f"scripts/rsi/families/{family}.json")
fam = json.loads(path.read_text())
fam["bench"]["config"] = dict(
    policy=endpoint, student=student, render=True, locoman_config=cfg, pool_dir=pool_dir, judge=judge,
    lock_wait_s=float(lock_wait_s),
)
if seed:
    fam["bench"]["seed"] = seed
    fam["about"] += (
        f" Round {rnd} of the outer loop: the package starts from round {int(rnd) - 1}'s final package ({seed}),"
        " not from the empty seed."
    )
path.write_text(json.dumps(fam, indent=1) + "\n")

import backend_bench as BB  # noqa: E402
import bench_common as C  # noqa: E402

fam = BB.load(family)
nest = Path(fam["sandbox"]["dir"])
if seed:  # the read-only copy sandbox.py made is the adapter's empty seed: show the package the round starts from
    stale = nest / BB.ADAPTERS[fam["bench"]["name"]]["seed"]
    if stale.is_dir():
        shutil.rmtree(stale)
    C._copy(BB.base_dir(fam), nest / BB.base_rel(fam))
bad = BB.audit(Path("."))
if bad:
    sys.exit("sandbox audit: " + "; ".join(bad))
print(f"family: bench.config {json.dumps(fam['bench']['config'])}; seed package {BB.base_dir(fam)}")
EOF
git add -A
git -c user.name=rsi-scene -c user.email=rsi-scene@localhost commit -q -m "round $ROUND: student $STUDENT${TEACHER_SEED:+, seed package $TEACHER_SEED}"
echo "sandbox $S ready; next: scripts/locoman/3_loop.sh $ROUND$M"
