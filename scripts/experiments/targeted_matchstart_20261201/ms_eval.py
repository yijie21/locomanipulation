"""targeted_matchstart_20261201's evaluation (registered with the pre-registration; reads rows only).

  ms_eval.py <run dir> <walk-in source dir>
<run dir>/{walk,match}/<task>_{A,RDT}.jsonl; <walk-in source dir>/<task>/<task>_{A,RDT}.jsonl (targeted_dex1_20261130's test
rows, whose walk ends are the matched starts). Pairs by (level, index). Prints per task:
  - alignment: the matched run's true pelvis at the stance (bel pt / yt) against the source row's (median / max cm, deg)
  - reproduction: the walk rerun against the source rows (success and stage errors differ)
  - success (45 s) of the four groups; exact McNemar match vs walk for A and for RDT
  - RDT: D's tool-point miss, landed - predicted, heading frame z (median); presses: entry tip depth, target key fraction
"""

import json
import os
import sys

import numpy as np
from scipy.stats import binomtest

TASKS = ("PianoPress", "ButtonPress", "ShelfPick")


def rows(p):
    return {(str(r["level"]), int(r["index"])): r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def mcn(a, b):
    ks = sorted(set(a) & set(b))
    x = sum(bool(a[k]["success_45"]) and not b[k]["success_45"] for k in ks)
    y = sum(bool(b[k]["success_45"]) and not a[k]["success_45"] for k in ks)
    p = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
    return f"{x}:{y} (diff {x - y:+d}, p {p:.4g}, n {len(ks)})"


def tipz(R):
    z, dep, frac = [], [], []
    for r in R.values():
        e = next((s for s in r["stages"] if s["stage"] == "entry"), None)
        c = (e or {}).get("correct") or {}
        if c.get("land_htip") and c.get("pred_htip"):
            z.append(100 * (c["land_htip"][2] - c["pred_htip"][2]))
        if e and e.get("tip_depth_cm") is not None:
            dep.append(e["tip_depth_cm"])
        pr = r.get("press") or {}
        if pr.get("frac"):
            frac.append(pr["frac"][pr["target"]])
    f = lambda v: "%.2f" % np.median(v) if v else "-"  # noqa: E731
    return f"tip z landed - predicted med {f(z)} cm, entry tip depth med {f(dep)} cm, target key frac med {f(frac)}"


def main(run, src):
    for t in TASKS:
        S = {a: rows(f"{src}/{t}/{t}_{a}.jsonl") for a in ("A", "RDT")}
        G = {(m, a): rows(f"{run}/{m}/{t}_{a}.jsonl") for m in ("walk", "match") for a in ("A", "RDT")}
        print(f"== {t}")
        for a in ("A", "RDT"):
            M = G[("match", a)]
            if M:
                d = [100 * np.linalg.norm(np.subtract(M[k]["bel"]["pt"][:2], S[a][k]["bel"]["pt"][:2])) for k in M]
                y = [abs((np.degrees(M[k]["bel"]["yt"] - S[a][k]["bel"]["yt"]) + 180.0) % 360.0 - 180.0) for k in M]
                print(f"  alignment match {a}: pelvis xy median {np.median(d):.2f} cm, max {np.max(d):.2f}; yaw median {np.median(y):.2f} deg, max {np.max(y):.2f}")
            Wk = G[("walk", a)]
            if Wk:
                ks = sorted(set(Wk) & set(S[a]))
                ds = sum(bool(Wk[k]["success_45"]) != bool(S[a][k]["success_45"]) for k in ks)
                de = sum([s.get("err_cm") for s in Wk[k]["stages"]] != [s.get("err_cm") for s in S[a][k]["stages"]] for k in ks)
                print(f"  reproduction walk {a} vs source: {len(ks)} common, success differs {ds}, stage errors differ {de}")
        for (m, a), R in G.items():
            if R:
                line = f"  {m:5s} {a:3s}: success {sum(bool(r['success_45']) for r in R.values())}/{len(R)}"
                if a == "RDT":
                    line += " | " + tipz(R)
                print(line)
        for a in ("A", "RDT"):
            if G[("match", a)] and G[("walk", a)]:
                print(f"  {a}: match only : walk only = {mcn(G[('match', a)], G[('walk', a)])}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
