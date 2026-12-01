"""targeted_20261130 round 2/3: the ShelfPick size sweep table, python3 tg_sweep_table.py <servo tag prefix> <A tag prefix>  (dev/<prefix>_r{0,1,2})"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
eps = [json.loads(line) for line in open(REPO / "outputs/targeted_20261130/episodes/sweep_ShelfPick.jsonl")]


def load(prefix):
    out = {}
    for r_ in range(3):
        f = REPO / f"outputs/targeted_20261130/dev/{prefix}_r{r_}/ShelfPick_A.jsonl"
        if f.exists():
            for line in open(f):
                r = json.loads(line)
                out[r["ep"]] = r
    return out


S = load(sys.argv[1])
A = load(sys.argv[2]) if len(sys.argv) > 2 else {}
T = collections.defaultdict(lambda: [0, 0, 0, [], 0])
for i, e in enumerate(eps):
    t = T[(e["row"], round(e["extra_m"] * 100), "lip" if e["lip"] > 0 else "nolip")]
    t[2] += 1
    t[0] += bool(S.get(i, {}).get("success_end"))
    t[1] += bool(A.get(i, {}).get("success_end"))
    t[4] += S.get(i, {}).get("why") == "no grasp"
    if A.get(i, {}).get("palm_cm") is not None:
        t[3].append(A[i]["palm_cm"])
print("row  open  lip    servo  A    A palm err median cm  (servo no-grasp episodes)")
for k in sorted(T):
    t = T[k]
    print(f"{k[0]}  +{k[1]:2d}  {k[2]:5s}  {t[0]}/{t[2]}  {t[1]}/{t[2]}  {np.median(t[3]) if t[3] else float('nan'):.1f}   ({t[4]})")
print("total servo", sum(t[0] for t in T.values()), "A", sum(t[1] for t in T.values()), "of", len(eps))
