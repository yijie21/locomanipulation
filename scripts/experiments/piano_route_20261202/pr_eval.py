"""piano_route_20261202: python3 pr_eval.py <run dir> > <run dir>/eval.txt   (after pr_run.sh test)

The chosen route's test rows (arms A = direct, RDTX = D2x, RDT = D2; settings stance, walk; 60 episodes) beside the old route's rows
(A: targeted_stancepick_20261130 / targeted_20261130; D2x, D2: selfmodel_dex1data_20261201). Stops as in pr_select.py.
"""

import json
import math
import sys

import numpy as np

O = sys.argv[1].rstrip("/")
W = O.rsplit("/", 1)[0]
C = open(f"{O}/chosen.txt").read().strip()
PRE = {"B0": 5.0, "H7": 7.0, "H9": 9.0, "F02": 5.0, "F05": 5.0, "F10": 5.0}
OLD = {("stance", "A"): f"{W}/targeted_stancepick_20261130/test/PianoPress/PianoPress_A.jsonl",
       ("walk", "A"): f"{W}/targeted_20261130/test_dex1/PianoPress/PianoPress_A.jsonl"}  # fmt: skip
NAME = {"A": "direct", "RDTX": "D2x", "RDT": "D2"}


def load(p):
    return {(str(r["level"]), int(r["index"])): r for r in map(json.loads, open(p))}


def pre_stage(r):
    for s in r.get("stages") or []:
        if s["stage"] == "pregrasp" and s.get("tip_miss_cm") is not None:
            return s
    return None


def stop(r, pre):
    s = pre_stage(r)
    if s is None:
        return False
    dv = np.array(s["tip_miss_cm"], float)
    k = 2.0 if str(r["level"]) == "1" else 1.5
    return bool(3 * k - dv[1] < 1.5 and dv[2] + pre < 1.0)


def sign_p(a, b):  # exact two-sided sign test on the discordant pairs
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def pair(x, y, lab):
    ks = sorted(set(x) & set(y))
    a = sum(bool(x[k]["success_45"]) and not y[k]["success_45"] for k in ks)
    b = sum(bool(y[k]["success_45"]) and not x[k]["success_45"] for k in ks)
    return f"{lab}: first only : second only = {a}:{b} (diff {a - b:+d}, p {sign_p(a, b):.4g}, n {len(ks)})", a - b, sign_p(a, b)


def main():
    print(f"chosen route: {C}")
    G, res = {}, {}
    for st in ("stance", "walk"):
        for a in NAME:
            G[st, a, "new"] = load(f"{O}/test/{C}_{st}_{a}/PianoPress_{a}.jsonl")
            G[st, a, "old"] = load(OLD.get((st, a), f"{W}/selfmodel_dex1data_20261201/tg/{st}/PianoPress_{a}.jsonl"))
    for st in ("stance", "walk"):
        print(f"\n== {st}: PianoPress, 60 test episodes; old route -> new route")
        for a in NAME:
            out = []
            for v, pre in (("old", 5.0), ("new", PRE[C])):
                R = G[st, a, v]
                big = [r for k, r in R.items() if k[0] == "1"]
                sm = [r for k, r in R.items() if k[0] == "0"]
                ns = lambda L: sum(bool(r["success_45"]) for r in L)  # noqa: E731
                z = [pre_stage(r)["tip_miss_cm"][2] for r in R.values() if pre_stage(r) and not stop(r, pre)]
                res[st, a, v] = dict(ok=ns(R.values()), stops=sum(stop(r, pre) for r in big), stops15=sum(stop(r, pre) for r in sm))
                out.append(f"{v}: success {ns(R.values()):2d}/60 (2x keys {ns(big):2d}/30, 1.5x {ns(sm):2d}/30), stops 2x {res[st, a, v]['stops']:2d} "
                           f"1.5x {res[st, a, v]['stops15']}, wrong key {sum(bool((r['press'] or {}).get('wrong')) for r in R.values()):2d}, fell "
                           f"{sum(r.get('fell') is not None for r in R.values())}, pregrasp tip z - aim median {np.median(z):+.2f} cm")  # fmt: skip
            print(f"  {NAME[a]:6s} | " + " | ".join(out))
        for x, y, lab in ((("RDTX", "new"), ("A", "new"), "D2x new vs direct new"), (("RDTX", "new"), ("RDT", "new"), "D2x new vs D2 new"),
                          (("RDTX", "new"), ("RDTX", "old"), "D2x new vs D2x old"), (("A", "new"), ("A", "old"), "direct new vs direct old"),
                          (("RDT", "new"), ("RDT", "old"), "D2 new vs D2 old")):  # fmt: skip
            s, d, p = pair(G[st, x[0], x[1]], G[st, y[0], y[1]], lab)
            res[st, lab] = (d, p)
            print("  " + s)

    r = res
    io = lambda b: "in" if b else "OUT"  # noqa: E731
    print("\n== the registered predictions")
    print(f"  PT1 stance D2x: stops (2x keys) {r['stance', 'RDTX', 'new']['stops']} (predicted <= 2): {io(r['stance', 'RDTX', 'new']['stops'] <= 2)}; "
          f"success {r['stance', 'RDTX', 'new']['ok']}/60 (predicted >= 54): {io(r['stance', 'RDTX', 'new']['ok'] >= 54)}")  # fmt: skip
    print(f"  PT2 walk D2x: stops (2x keys) {r['walk', 'RDTX', 'new']['stops']} (predicted <= 3): {io(r['walk', 'RDTX', 'new']['stops'] <= 3)}; "
          f"success {r['walk', 'RDTX', 'new']['ok']}/60 (predicted >= 50): {io(r['walk', 'RDTX', 'new']['ok'] >= 50)}")  # fmt: skip
    print(f"  PT3 direct: stance {r['stance', 'A', 'new']['ok']}/60 (predicted 0-6): {io(r['stance', 'A', 'new']['ok'] <= 6)}; "
          f"walk {r['walk', 'A', 'new']['ok']}/60 (predicted 0-4): {io(r['walk', 'A', 'new']['ok'] <= 4)}")  # fmt: skip
    print(f"  PT4 D2: stance {r['stance', 'RDT', 'new']['ok']}/60 (predicted 25-40): {io(25 <= r['stance', 'RDT', 'new']['ok'] <= 40)}; "
          f"walk {r['walk', 'RDT', 'new']['ok']}/60 (predicted 36-50): {io(36 <= r['walk', 'RDT', 'new']['ok'] <= 50)}")  # fmt: skip
    ds, dw = r["stance", "D2x new vs D2 new"][0], r["walk", "D2x new vs D2 new"][0]
    ps, pw = r["stance", "D2x new vs direct new"][1], r["walk", "D2x new vs direct new"][1]
    print(f"  PT5 D2x vs direct p: stance {ps:.3g}, walk {pw:.3g} (predicted both < 0.001): {io(ps < 0.001 and pw < 0.001)}; D2x - D2: stance {ds:+d} "
          f"(predicted >= +12): {io(ds >= 12)}, walk {dw:+d} (predicted >= +2): {io(dw >= 2)}")  # fmt: skip
    good = all(r[st, "RDTX", "new"]["stops"] <= 3 and r[st, "RDTX", "new"]["ok"] >= 50 for st in ("stance", "walk"))
    print(f"  criterion (D2x: stops <= 3 and success >= 50 in both settings): {'met' if good else 'not met'}")


if __name__ == "__main__":
    main()
