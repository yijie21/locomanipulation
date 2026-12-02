"""piano_route_20261202, the registered choice of the route on the dev episodes.

    python3 pr_select.py <run dir> rank            -> prints the sweep's table, writes <run dir>/ranked.txt
    python3 pr_select.py <run dir> guard <route>   -> prints the guard's table, exit 0 = pass, 1 = fail

A "stop": the pregrasp reach ends with the tool's tip less than 1.5 cm behind the keys' front end and less than 1 cm above the key
top (as selfmodel_dex1data_20261201/dx_piano_edge.py; the pregrasp's aim is 3 s cm behind the front end and <pre> cm over the key
top, <pre> = 5, or 7 / 9 for H7 / H9). "Lost": the row has no pregrasp stage with a tip reading, or the robot fell.

rank : stops(route) = the stops over arms A, RDTX and settings walk, stance on the 15 dev episodes with the 2x keys (60 runs).
       Routes with stops <= 2 and lost <= 1, ordered by (stops, H7 H9 F02 F05 F10)  -> ranked.txt (B0 is the reference, never ranked)
guard: on the 15 dev episodes with the 1.5x keys, for each arm and setting: successes(route) >= successes(B0) - 2;
       and lost <= 1 over the route's 120 dev runs.
"""

import json
import os
import sys

import numpy as np

O = sys.argv[1].rstrip("/")
ORDER = ["H7", "H9", "F02", "F05", "F10"]
PRE = {"B0": 5.0, "H7": 7.0, "H9": 9.0, "F02": 5.0, "F05": 5.0, "F10": 5.0}
ARMS, SETS = ("A", "RDTX"), ("stance", "walk")


def rows(d, c, st, a):
    p = f"{O}/{d}/{c}_{st}_{a}/PianoPress_{a}.jsonl"
    return [json.loads(line) for line in open(p)] if os.path.exists(p) else None


def pre_stage(r):
    for s in r.get("stages") or []:
        if s["stage"] == "pregrasp" and s.get("tip_miss_cm") is not None:
            return s
    return None


def stop(r, c):
    s = pre_stage(r)
    if s is None:
        return False
    dv = np.array(s["tip_miss_cm"], float)
    k = 2.0 if str(r["level"]) == "1" else 1.5
    return bool(3 * k - dv[1] < 1.5 and dv[2] + PRE[c] < 1.0)


def lost(r):
    return pre_stage(r) is None or r.get("fell") is not None


def touched(r):
    return any(h[0] in ("pregrasp", "front") and "key" in str(h[2]) and h[3] > 0 for h in r.get("hits") or [])


def table(d, cands, n):
    tot = {}
    for c in cands:
        st_, lo_, cells = 0, 0, []
        for st in SETS:
            for a in ARMS:
                R = rows(d, c, st, a)
                if R is None or len(R) != n:
                    raise SystemExit(f"missing rows: {d} {c} {st} {a}")
                s, l = sum(stop(r, c) for r in R), sum(lost(r) for r in R)
                miss = [float(np.linalg.norm(pre_stage(r)["tip_miss_cm"])) for r in R if pre_stage(r)]
                cells.append(f"{st} {a:4s}: stops {s:2d}, success {sum(bool(r['success_45']) for r in R):2d}, lost {l}, touched a key "
                             f"{sum(touched(r) for r in R):2d}, tip miss median {np.median(miss):.2f} cm")  # fmt: skip
                st_, lo_ = st_ + s, lo_ + l
        tot[c] = (st_, lo_)
        print(f"  {c:3s} stops {st_:2d}/{4 * n}, lost {lo_} | " + " | ".join(cells))
    return tot


def main():
    mode = sys.argv[2]
    if mode == "rank":
        print("dev episodes with the 2x keys (15), per route: arms A (direct) and RDTX (D2x), settings stance and walk")
        tot = table("dev2x", ["B0", *ORDER], 15)
        ok = [c for c in ORDER if tot[c][0] <= 2 and tot[c][1] <= 1]
        ranked = sorted(ok, key=lambda c: (tot[c][0], ORDER.index(c)))
        print("ranked (stops <= 2, lost <= 1; by stops, then H7 H9 F02 F05 F10):", " ".join(ranked) if ranked else "none")
        open(f"{O}/ranked.txt", "w").write("".join(c + "\n" for c in ranked))
        return 0
    c = sys.argv[3]
    print(f"guard of {c}: dev episodes with the 1.5x keys (15)")
    t15 = table("dev15", ["B0", c], 15)
    good = True
    for st in SETS:
        for a in ARMS:
            b, n = (sum(bool(r["success_45"]) for r in rows("dev15", x, st, a)) for x in ("B0", c))
            ok = n >= b - 2
            good = good and ok
            print(f"  {st} {a}: successes B0 {b}, {c} {n} -> {'ok' if ok else 'FAIL (more than 2 lower)'}")
    lo = t15[c][1] + sum(sum(lost(r) for r in rows("dev2x", c, st, a)) for st in SETS for a in ARMS)
    print(f"  lost over the route's 120 dev runs: {lo} -> {'ok' if lo <= 1 else 'FAIL (more than 1)'}")
    good = good and lo <= 1
    print("guard:", "pass" if good else "fail")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
