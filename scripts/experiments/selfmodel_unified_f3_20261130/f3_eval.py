"""selfmodel_unified_f3_20261130: the development check's numbers and the entry's go / no-go rule (read only).

  python3 f3_eval.py <run dir> <2026-11-28 development rows dir>

Per arm: successes at 45 s and at BendPick's official 8 s, success time median (crouch / standing episodes apart), the
hand's still time between the reaches (trace: hand slower than 2 cm/s at a stage's start and end), and for the U arms D's
entry error at its label (stage record pred_err13_cm). Then AF2C against the 2026-11-28 AF rows, episode by episode, and
the four go conditions written in the entry before the run.
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np

RUN, OLD = Path(sys.argv[1]), Path(sys.argv[2])
T, LIM, V_STILL = "BendPickMP", 8.0, 0.02


def load(path):
    return {(r["level"], r["index"]): r for r in map(json.loads, open(path))}


def med(xs):
    return round(statistics.median(xs), 2) if xs else None


def still(r):
    """(pregrasp's still tail, entry's still head, entry's still tail) in s, from the 50 Hz hand trace."""
    tr = r.get("trace") or []
    t = np.array([e[0] for e in tr])
    ph = np.array([e[1] for e in tr])
    p = np.array([e[2] for e in tr], float) / 1000
    v = np.r_[0, np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(np.diff(t), 1e-6)]
    out = []
    for name in ("pregrasp", "entry"):
        m = ph == name
        tt, vv = t[m], v[m]
        mov = np.where(vv > V_STILL)[0]
        if len(mov) == 0:
            out.append((float(tt[-1] - tt[0]), 0.0))
            continue
        out.append((float(tt[mov[0]] - tt[0]), float(tt[-1] - tt[mov[-1]])))
    return out[0][1], out[1][0], out[1][1]


res = {}
for arm in ("AF1", "UF1", "AF3", "UF3", "AF2C"):
    f = RUN / "rows" / f"{arm}_{T}.jsonl"
    if not f.exists():
        print(f"{arm}: no rows")
        continue
    R = load(f)
    ok = [r for r in R.values() if r.get("success_45")]
    off = [r for r in R.values() if r.get("success_official")]
    cr = [r for r in R.values() if r["pz"] > 0]
    e_err = [s["correct"]["pred_err13_cm"] for r in R.values() for s in r["stages"]
             if s["stage"] == "entry" and s.get("correct") and s["correct"].get("pred_err13_cm") is not None]
    st = [still(r) for r in R.values() if r.get("trace")]
    res[arm] = dict(n=len(R), ok45=len(ok), off=len(off), err=med(e_err))
    print(f"{arm:5s} n {len(R)}  45 s {len(ok):2d}  official {len(off):2d}  "
          f"t_success median {med([r['t_success'] for r in ok])} (crouch {med([r['t_success'] for r in ok if r['pz'] > 0])}, "
          f"standing {med([r['t_success'] for r in ok if r['pz'] <= 0])})  "
          f"crouch: {sum(bool(r.get('success_45')) for r in cr)} / {len(cr)} at 45 s, "
          f"{sum(bool(r.get('success_official')) for r in cr)} official")
    print(f"      still between reaches (median s): pregrasp tail {med([x[0] for x in st])}, entry head {med([x[1] for x in st])}, "
          f"entry tail {med([x[2] for x in st])};  D entry error at the label median {res[arm]['err']} cm (n {len(e_err)})")

print("\nAF2C vs the 2026-11-28 development AF rows:")
if "AF2C" in res:
    new, old = load(RUN / "rows" / f"AF2C_{T}.jsonl"), load(OLD / f"AF_{T}.jsonl")
    keys = sorted(set(new) | set(old), key=lambda k: (int(k[0]), int(k[1])))
    diff = [k for k in keys if k not in new or k not in old
            or (new[k].get("success_45"), new[k].get("t_success"), new[k]["stages"][0]["S0"] if new[k]["stages"] else None)
            != (old[k].get("success_45"), old[k].get("t_success"), old[k]["stages"][0]["S0"] if old[k]["stages"] else None)]
    print(f"  {len(keys)} episodes, {len(diff)} differ (success_45, t_success, the pregrasp's S0): {diff}")

if all(a in res for a in ("UF1", "UF3", "AF3")):
    u1, u3, a3 = res["UF1"], res["UF3"], res["AF3"]
    c = {
        "a UF3 official >= UF1 official + 8": u3["off"] >= u1["off"] + 8,
        "b UF3 45 s >= UF1 45 s - 1": u3["ok45"] >= u1["ok45"] - 1,
        "c UF3 D entry error median <= UF1's + 0.5 cm": None if u3["err"] is None or u1["err"] is None else u3["err"] <= u1["err"] + 0.5,
        "d UF3 official - AF3 official >= +3": u3["off"] - a3["off"] >= 3,
    }
    print("\ngo conditions:")
    for k, v in c.items():
        print(f"  {k}: {v}")
    print(f"  -> {'GO (pre-register F3 on the four tasks test episodes)' if all(c.values()) else 'NO GO'}")
