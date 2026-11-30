"""selfmodel_sonic_settlefirst_20261130: the development check's numbers and conditions (read only).

  python3 sf_eval.py <run dir>

1. consistency: AF1 and UF1 against the 2026-11-30 uns_check rows of the same episodes (success_45, t_success, the
   pregrasp's S0)
2. success per task and arm (45 s / official); the settle before the first reach (S arms): wait median, settled share
3. D_S's coverage and error (scmp_range.py's range.json), U arms, first reach and entry apart, per task and all:
   in-range share, neighbour share, nearest-neighbour distance median, D error at the label median
4. the entry's conditions K1-K3 and the outcome
"""

import json
import statistics
import sys
from pathlib import Path

RUN = Path(sys.argv[1])
W = Path("/workspace/code/locomanipulation-selfwm/outputs")
TREE = {"TabletopGraspMP": W / "simple_dev_vastgpu_20261127", "BendPickMP": W / "simple_dev2_vastgpu_20261128",
        "XMovePickTeleop": W / "simple_dev2_vastgpu_20261128"}
TASKS = tuple(TREE)
ARMS = ("AF1", "UF1", "AF1S", "UF1S")
TID = {"XMovePickTeleop": 0, "BendPickMP": 2, "TabletopGraspMP": 3}  # scmp_correct's task index in the reset id


def load(f):
    f = Path(f)
    return {(r["level"], int(r["index"])): r for r in map(json.loads, open(f))} if f.exists() else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def stage(r, n):
    return next((s for s in r["stages"] if s["stage"] == n), {})


rows = {(a, t): load(RUN / "rows" / f"{a}_{t}.jsonl") for a in ARMS for t in TASKS}
print("== 1. consistency against uns_check")
for a in ("AF1", "UF1"):
    for t in TASKS:
        x, y = rows[(a, t)], load(TREE[t] / "uns_check" / "rows" / f"{a}_{t}.jsonl")
        if x is None or y is None:
            print(f"  {a} {t}: missing")
            continue
        key = lambda r: (r.get("success_45"), r.get("t_success"), stage(r, "pregrasp").get("S0"))  # noqa: E731
        diff = [k for k in sorted(set(x) | set(y)) if k not in x or k not in y or key(x[k]) != key(y[k])]
        print(f"  {a} {t}: {len(diff)} of {len(set(x) | set(y))} differ {diff[:6]}")

print("== 2. success (45 s / official) and the settle before the first reach")
tot = {}
for a in ARMS:
    parts, n45 = [], 0
    for t in TASKS:
        R = rows[(a, t)] or {}
        s45 = sum(bool(r.get("success_45")) for r in R.values())
        n45 += s45
        parts.append(f"{t[:13]} {s45}/{sum(bool(r.get('success_official')) for r in R.values())} of {len(R)}")
    tot[a] = n45
    sf = [r.get("settle_first") for t in TASKS for r in (rows[(a, t)] or {}).values() if r.get("settle_first")]
    extra = (f"  | settle first: wait median {med([s['wait_s'] for s in sf])} s, settled {sum(bool(s['settled']) for s in sf)} / {len(sf)}"
             if sf else "")
    print(f"  {a:5s}: " + ", ".join(parts) + f"  | 45 s total {n45}" + extra)

print("== 3. D_S coverage and error at the label (U arms)")
rj = json.loads((RUN / "range.json").read_text()) if (RUN / "range.json").exists() else None
cov = {}
if rj:
    for arm in ("UF1", "UF1S"):
        R = rj["sets"].get(arm, [])
        for ch, nm in ((0, "first reach"), (1, "entry")):
            for t in ("all",) + TASKS:
                rr = [r for r in R if r["chain"] == ch and (t == "all" or r["task"] == t)]
                if not rr:
                    continue
                ir = sum(r["in_range"] for r in rr) / len(rr)
                cov[(arm, ch, t)] = (ir, med([r["err_cm"] for r in rr]))
                print(f"  {arm:5s} {nm:11s} {t:15s} n {len(rr):2d}: in range {100 * ir:5.1f} %, neighbour {100 * sum(r['neighbour'] for r in rr) / len(rr):5.1f} %,"
                      f" range39 {100 * sum(r['range39'] for r in rr) / len(rr):5.1f} %, nn median {med([r['nn'] for r in rr])},"
                      f" D error median {med([r['err_cm'] for r in rr])} cm")
print("== 4. conditions")
if rj and ("UF1", 0, "all") in cov and ("UF1S", 0, "all") in cov:
    (i0, e0), (i1, e1) = cov[("UF1", 0, "all")], cov[("UF1S", 0, "all")]
    k1 = i1 >= 0.60 and i1 - i0 >= 0.25
    k2 = e1 <= e0 - 0.5
    k3 = tot["UF1S"] >= tot["UF1"] - 1 and tot["AF1S"] >= tot["AF1"] - 1
    print(f"  K1 first-reach coverage: UF1S {100 * i1:.1f} % >= 60 % and >= UF1 {100 * i0:.1f} % + 25 pp: {k1}")
    print(f"  K2 first-reach D error: UF1S {e1} <= UF1 {e0} - 0.5 cm: {k2}")
    print(f"  K3 no harm at 45 s: UF1S {tot['UF1S']} >= UF1 {tot['UF1']} - 1 and AF1S {tot['AF1S']} >= AF1 {tot['AF1']} - 1: {k3}")
    if k1 and k2 and k3:
        out = "1: settling first brings the first reach into D_S's data and makes it more accurate"
    elif k1 and not k2:
        out = "2: covered now, but no more accurate -- coverage is not what limits D_S"
    elif not k1:
        out = "3: settling does not bring the first reach into the data (the arms-down posture or the cap)"
    else:
        out = "4: coverage and accuracy improve, but an arm loses successes"
    print(f"  -> outcome {out}")
