"""selfmodel_dex1data_20261201's targeted evaluation (registered with the pre-registration; reads rows only).

  dx_eval.py <run dir>
<run dir>/tg/{walk,stance}/<task>_{RDT,RDTX}.jsonl and <run dir>/tg/match/<task>_RDTX.jsonl: ScaleBFM, Dex1, test 0-59;
RDT = D2 (rerun), RDTX = D2x (D2's recipe on the Dex1 body). The earlier rows: walk = targeted_dex1_20261130
(outputs/targeted_20261130/test_dex1/<task>/), stance = targeted_stancepick_20261130 (outputs/targeted_stancepick_20261130/
test/<task>/), match = targeted_matchstart_20261201 (outputs/targeted_matchstart_20261201/match/; no RDT rerun there: its
RDT is the earlier D2 rows); A rows are the direct command (A does not use a model). The match setting also prints RDTX
match vs the walk-in RDTX (does the in-place deficit remain with D2x). Pairs by (level, index). Prints per setting and task: the RDT rerun against the earlier RDT rows; success (45 s)
of A, RDT, RDTX; exact McNemar RDTX vs RDT, RDTX vs A, RDT vs A; per stage the tool point's landed - predicted z and 3-D
miss (medians); for the presses the entry tip depth and the target key fraction. Then per setting the three tasks pooled.
"""

import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

TASKS = ("PianoPress", "ButtonPress", "ShelfPick")
W = "/workspace/code/locomanipulation-selfwm/outputs"
OLD = {"walk": f"{W}/targeted_20261130/test_dex1/{{t}}", "stance": f"{W}/targeted_stancepick_20261130/test/{{t}}",
       "match": f"{W}/targeted_matchstart_20261201/match"}


def rows(p):
    return {(str(r["level"]), int(r["index"])): r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def mcn(a, b):
    ks = sorted(set(a) & set(b))
    x = sum(bool(a[k]["success_45"]) and not b[k]["success_45"] for k in ks)
    y = sum(bool(b[k]["success_45"]) and not a[k]["success_45"] for k in ks)
    p = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
    return f"{x}:{y} (diff {x - y:+d}, p {p:.4g}, n {len(ks)})"


def med(v):
    v = [x for x in v if x is not None]
    return "%.2f" % np.median(v) if v else "-"


def tip(R, st):
    z, e = [], []
    for r in R.values():
        s = next((s for s in r["stages"] if s["stage"] == st), None)
        c = (s or {}).get("correct") or {}
        if c.get("land_htip") and c.get("pred_htip"):
            z.append(100 * (c["land_htip"][2] - c["pred_htip"][2]))
            e.append(c.get("pred_err_tip_cm"))
    return f"{st} tip z landed - predicted med {med(z)} cm, 3-D miss med {med(e)} cm"


def press(R):
    dep, frac = [], []
    for r in R.values():
        e = next((s for s in r["stages"] if s["stage"] == "entry"), None)
        if e and e.get("tip_depth_cm") is not None:
            dep.append(e["tip_depth_cm"])
        pr = r.get("press") or {}
        if pr.get("frac"):
            frac.append(pr["frac"][pr["target"]])
    return f"entry tip depth med {med(dep)} cm, target key frac med {med(frac)}"


def main(run):
    for st in ("walk", "stance", "match"):
        pool = {a: {} for a in ("A", "RDT", "RDTX")}
        for t in TASKS:
            od = OLD[st].format(t=t)
            G = {"A": rows(f"{od}/{t}_A.jsonl"), "RDT_old": rows(f"{od}/{t}_RDT.jsonl"),
                 "RDT": rows(f"{run}/tg/{st}/{t}_RDT.jsonl"), "RDTX": rows(f"{run}/tg/{st}/{t}_RDTX.jsonl")}
            if st == "match":  # no rerun: the earlier D2 rows stand as RDT
                G["RDT"], G["RDT_old"] = G["RDT_old"], None
            print(f"== {st} {t}")
            N, O = G["RDT"], G["RDT_old"]
            if N and O:
                ks = sorted(set(N) & set(O))
                ds = sum(bool(N[k]["success_45"]) != bool(O[k]["success_45"]) for k in ks)
                de = sum([s.get("err_cm") for s in N[k]["stages"]] != [s.get("err_cm") for s in O[k]["stages"]] for k in ks)
                print(f"  reproduction RDT rerun vs the earlier rows: {len(ks)} common, success differs {ds}, stage errors differ {de}")
            for a in ("A", "RDT", "RDTX"):
                R = G[a]
                if not R:
                    continue
                pool[a].update({(t,) + k: r for k, r in R.items()})
                line = f"  {a:4s}: success {sum(bool(r['success_45']) for r in R.values())}/{len(R)}"
                if a != "A":
                    line += " | " + tip(R, "pregrasp") + "; " + tip(R, "entry")
                    if t != "ShelfPick":
                        line += "; " + press(R)
                print(line)
            for x, y in (("RDTX", "RDT"), ("RDTX", "A"), ("RDT", "A")):
                if G[x] and G[y]:
                    print(f"  {x} vs {y}: {x} only : {y} only = {mcn(G[x], G[y])}")
            if st == "match":
                WX = rows(f"{run}/tg/walk/{t}_RDTX.jsonl")
                if G["RDTX"] and WX:
                    print(f"  RDTX match vs RDTX walk-in: match only : walk only = {mcn(G['RDTX'], WX)}")
        print(f"== {st} pooled (three tasks)")
        for a, R in pool.items():
            if R:
                print(f"  {a:4s}: success {sum(bool(r['success_45']) for r in R.values())}/{len(R)}")
        for x, y in (("RDTX", "RDT"), ("RDTX", "A"), ("RDT", "A")):
            if pool[x] and pool[y]:
                print(f"  {x} vs {y}: {x} only : {y} only = {mcn(pool[x], pool[y])}")


if __name__ == "__main__":
    main(sys.argv[1])
