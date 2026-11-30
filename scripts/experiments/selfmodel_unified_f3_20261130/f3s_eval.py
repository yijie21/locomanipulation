"""selfmodel_unified_f3s_20261130: F3S (F3 with a 0.2 s hold between the two reaches) against F1 and F3 on BendPick's
development episodes, and the entry's rule (read only).

  python3 f3s_eval.py <f3 run dir> <f3s run dir>

Arms UF1, UF3, AF1, AF3 from the F3 run (f3_dev.sh), UF3S, AF3S, UF3R from the F3S run (f3s_dev.sh). Per arm: successes at
45 s and at the official 8 s, success time median (crouch / standing apart), D's entry error at its label (the stage
record's pred_err13_cm; overall, crouch, standing), the hand's speed over the last 0.1 s before the entry's command (the
50 Hz trace), and on the crouch episodes the paired difference of D's entry error against UF1. Then UF3R against UF3,
episode by episode, and the three conditions written in the entry before the run.
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np

F3, F3S = Path(sys.argv[1]), Path(sys.argv[2])
T = "BendPickMP"


def load(d, arm):
    f = d / "rows" / f"{arm}_{T}.jsonl"
    return {(r["level"], int(r["index"])): r for r in map(json.loads, open(f))} if f.exists() else None


def med(xs):
    return round(statistics.median(xs), 3) if xs else None


def stage(r, name):
    return next((s for s in r["stages"] if s["stage"] == name), {})


def e_err(r):
    return (stage(r, "entry").get("correct") or {}).get("pred_err13_cm")


def v_cmd(r):
    """The hand's speed (cm/s) over the last 0.1 s of the pregrasp phase in the trace: when the entry's command goes out."""
    tr = r.get("trace") or []
    pts = [(e[0], np.asarray(e[2], float) / 10) for e in tr if e[1] == "pregrasp"]
    if len(pts) < 6:
        return None
    (t0, p0), (t1, p1) = pts[-6], pts[-1]
    return float(np.linalg.norm(p1 - p0) / max(t1 - t0, 1e-6))


rows = {a: load(F3, a) for a in ("UF1", "UF3", "AF1", "AF3")}
rows.update({a: load(F3S, a) for a in ("UF3S", "AF3S", "UF3R")})
for arm, R in rows.items():
    if R is None:
        print(f"{arm}: no rows")
        continue
    V = list(R.values())
    ok = [r for r in V if r.get("success_45")]
    cr = lambda c: [r for r in V if (r["pz"] > 0) == c]  # noqa: E731
    print(f"{arm:5s} 45 s {len(ok):2d}  official {sum(bool(r.get('success_official')) for r in V):2d}  t_success median "
          f"{med([r['t_success'] for r in ok])} (crouch {med([r['t_success'] for r in ok if r['pz'] > 0])}, standing "
          f"{med([r['t_success'] for r in ok if r['pz'] <= 0])}, max {max((r['t_success'] for r in ok), default=None)})  "
          f"crouch {sum(bool(r.get('success_45')) for r in cr(True))} / {len(cr(True))} at 45 s, "
          f"{sum(bool(r.get('success_official')) for r in cr(True))} official")
    ee = lambda c: [e_err(r) for r in cr(c) if e_err(r) is not None]  # noqa: E731
    print(f"      D entry error median {med([e_err(r) for r in V if e_err(r) is not None])} cm (crouch {med(ee(True))}, "
          f"standing {med(ee(False))});  hand speed at the entry's command median crouch {med([v_cmd(r) for r in cr(True) if v_cmd(r) is not None])}, "
          f"standing {med([v_cmd(r) for r in cr(False) if v_cmd(r) is not None])} cm/s")

U1 = rows["UF1"]
crouch = sorted(k for k, r in U1.items() if r["pz"] > 0)
dif = {}
for arm in ("UF3", "UF3S"):
    if rows.get(arm) is None:
        continue
    d = [e_err(rows[arm][k]) - e_err(U1[k]) for k in crouch]
    dif[arm] = med(d)
    print(f"\ncrouch episodes, D entry error {arm} - UF1 (cm): {[round(x, 3) for x in d]}  median {dif[arm]}, "
          f"higher in {sum(x > 0 for x in d)} / {len(d)}")

print("\nUF3R vs UF3 (f3_dev.sh's rows):")
if rows.get("UF3R") is not None:
    a, b = rows["UF3R"], rows["UF3"]
    diff = [k for k in sorted(set(a) | set(b)) if k not in a or k not in b
            or (a[k].get("success_45"), a[k].get("t_success"), e_err(a[k])) != (b[k].get("success_45"), b[k].get("t_success"), e_err(b[k]))]
    print(f"  {len(set(a) | set(b))} episodes, {len(diff)} differ (success_45, t_success, D entry error): {diff}")

if rows.get("UF3S") is not None:
    s = list(rows["UF3S"].values())
    k1 = dif["UF3S"] <= 0.2
    k2 = sum(bool(r.get("success_official")) for r in s) >= 17
    k3 = sum(bool(r.get("success_45")) for r in s) >= sum(bool(r.get("success_45")) for r in U1.values()) - 1
    print("\nconditions:")
    print(f"  K1 crouch D entry error, median paired UF3S - UF1 <= +0.2 cm: {k1} ({dif['UF3S']})")
    print(f"  K2 UF3S official >= 17: {k2}")
    print(f"  K3 UF3S 45 s >= UF1 45 s - 1: {k3}")
    if k1 and k2 and k3:
        v = "1: F3S keeps the crouch accuracy and stays inside 8 s"
    elif not k2 or not k3:
        v = "4: F3S loses time or successes"
    elif dif["UF3S"] < dif["UF3"] - 0.1:
        v = "2: partial (better than F3, not within +0.2 cm of F1)"
    else:
        v = "3: the short hold does not help"
    print(f"  -> outcome {v}")
