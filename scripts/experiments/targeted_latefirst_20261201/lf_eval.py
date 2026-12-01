"""targeted_latefirst_20261201's evaluation (registered with the pre-registration; reads rows only).

  lf_eval.py <run dir> <matchstart dir>
<run dir>/late/PianoPress_{A,RDT}.jsonl (in place at the walk's stop pose, the first command at the walk-in frame),
<run dir>/match/PianoPress_RDT.jsonl (the switch off: targeted_matchstart's match RDT rerun, for the reproduction);
<matchstart dir>/{walk,match}/PianoPress_{A,RDT}.jsonl (targeted_matchstart_20261201's rows). Pairs by (level, index).
Prints: the mechanism (first command frame vs the walk-in's, wait ticks, the pelvis drift over the wait), the reproduction
(match rerun vs matchstart's match RDT: success and stage errors differ), success (45 s) of every group, exact McNemar
late vs match and late vs walk (A and RDT), and for RDT the pregrasp tool-point miss (pred_err_tip_cm), the entry's tip z
landed - predicted, entry tip depth and target key fraction (medians).
"""

import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

T = "PianoPress"


def rows(p):
    return {(str(r["level"]), int(r["index"])): r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def mcn(a, b):
    ks = sorted(set(a) & set(b))
    x = sum(bool(a[k]["success_45"]) and not b[k]["success_45"] for k in ks)
    y = sum(bool(b[k]["success_45"]) and not a[k]["success_45"] for k in ks)
    p = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
    return f"{x}:{y} (diff {x - y:+d}, p {p:.4g}, n {len(ks)})"


def corr(r, st):
    s = next((s for s in r["stages"] if s["stage"] == st), None)
    return s, (s or {}).get("correct") or {}


def tipstats(R):
    pre, z, dep, frac = [], [], [], []
    for r in R.values():
        _, c0 = corr(r, "pregrasp")
        if c0.get("pred_err_tip_cm") is not None:
            pre.append(c0["pred_err_tip_cm"])
        e, c1 = corr(r, "entry")
        if c1.get("land_htip") and c1.get("pred_htip"):
            z.append(100 * (c1["land_htip"][2] - c1["pred_htip"][2]))
        if e and e.get("tip_depth_cm") is not None:
            dep.append(e["tip_depth_cm"])
        pr = r.get("press") or {}
        if pr.get("frac"):
            frac.append(pr["frac"][pr["target"]])
    f = lambda v: "%.2f" % np.median(v) if v else "-"  # noqa: E731
    return (f"pregrasp tip miss med {f(pre)} cm; entry tip z landed - predicted med {f(z)} cm, entry tip depth med {f(dep)} cm, "
            f"target key frac med {f(frac)}")


def main(run, ms):
    G = {("late", a): rows(f"{run}/late/{T}_{a}.jsonl") for a in ("A", "RDT")}
    G[("rerun", "RDT")] = rows(f"{run}/match/{T}_RDT.jsonl")
    for m in ("walk", "match"):
        for a in ("A", "RDT"):
            G[(m, a)] = rows(f"{ms}/{m}/{T}_{a}.jsonl")
    W, L = G[("walk", "RDT")], G[("late", "RDT")]
    print(f"== mechanism ({T})")
    if L:
        off = [corr(L[k], "pregrasp")[1]["f_cmd"] - corr(W[k], "pregrasp")[1]["f_cmd"] for k in L]
        print(f"  late RDT first command frame - walk RDT's: min {min(off)}, max {max(off)}, "
              f"counts {dict(zip(*map(np.ndarray.tolist, np.unique(off, return_counts=True))))}")
    for a in ("A", "RDT"):
        R = G[("late", a)]
        if not R:
            continue
        fw = [r["first_wait"] for r in R.values()]
        tk = [w["ticks"] for w in fw]
        dr = [100 * np.linalg.norm(np.subtract(w["root_after"][:2], w["root_before"][:2])) for w in fw]
        print(f"  late {a}: wait ticks min {min(tk)}, median {np.median(tk):.0f}, max {max(tk)}; ticks run = asked in "
              f"{sum(w['k_after'] - w['k_before'] == w['ticks'] for w in fw)}/{len(fw)}; pelvis xy drift over the wait median "
              f"{np.median(dr):.2f} cm, max {np.max(dr):.2f}")
    print("== reproduction (switch off)")
    N, O = G[("rerun", "RDT")], G[("match", "RDT")]
    if N and O:
        ks = sorted(set(N) & set(O))
        ds = sum(bool(N[k]["success_45"]) != bool(O[k]["success_45"]) for k in ks)
        de = sum([s.get("err_cm") for s in N[k]["stages"]] != [s.get("err_cm") for s in O[k]["stages"]] for k in ks)
        print(f"  match RDT rerun vs targeted_matchstart's: {len(ks)} common, success differs {ds}, stage errors differ {de}")
    print("== success (45 s)")
    for (m, a), R in G.items():
        if R:
            line = f"  {m:5s} {a:3s}: {sum(bool(r['success_45']) for r in R.values())}/{len(R)}"
            if a == "RDT":
                line += " | " + tipstats(R)
            print(line)
    print("== paired (exact McNemar)")
    for a in ("A", "RDT"):
        for m in ("match", "walk"):
            if G[("late", a)] and G[(m, a)]:
                print(f"  {a}: late only : {m} only = {mcn(G[('late', a)], G[(m, a)])}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
