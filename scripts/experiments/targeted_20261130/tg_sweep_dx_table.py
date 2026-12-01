"""round 4: the open-shelf Dex1 sweep table (dev/sdy_{servo,A}_r{0,1,2})."""
import collections
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
eps = [json.loads(line) for line in open(REPO / "outputs/targeted_20261130/episodes/sweep_ShelfDex1.jsonl")]


def load(arm):
    out = {}
    for r_ in range(3):
        for line in open(REPO / f"outputs/targeted_20261130/dev/sdy_{arm}_r{r_}/ShelfPick_A.jsonl"):
            r = json.loads(line)
            out[r["ep"]] = r
    return out


S, A = load("servo"), load("A")
T = collections.defaultdict(lambda: [0, 0, 0, [], []])
for i, e in enumerate(eps):
    t = T[(e["row"], round(e["extra_m"] * 100))]
    t[2] += 1
    t[0] += bool(S[i]["success_end"])
    t[1] += bool(A[i]["success_end"])
    t[3].append(A[i]["palm_cm"] if A[i]["palm_cm"] is not None else np.nan)
    t[4].append(S[i]["palm_cm"] if S[i]["palm_cm"] is not None else np.nan)
print("level clear  servo  A   A palm err median cm   servo palm err")
for k in sorted(T):
    t = T[k]
    print(f"{k[0]}      +{k[1]}   {t[0]}/{t[2]}   {t[1]}/{t[2]}   {np.nanmedian(t[3]):.1f}   {np.nanmedian(t[4]):.1f}")
print("total servo", sum(t[0] for t in T.values()), "A", sum(t[1] for t in T.values()), "of 36")
