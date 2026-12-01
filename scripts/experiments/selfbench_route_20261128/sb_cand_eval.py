"""selfbench_route_20261128: the offline grasp-choice numbers from cand_check.jsonl and RD2r's rows. Read-only."""
import json, sys
from collections import defaultdict
from pathlib import Path

RD = Path(sys.argv[1])
BAND = {"1": "midlow", "2": "midhigh"}
C = defaultdict(list)
for l in open(RD / "cand_check.jsonl"):
    r = json.loads(l)
    if "skip" not in r:
        C[r["name"]].append(r)
R = {f"SelfBench_L{r['level']}_e{r['index']}": r for r in map(json.loads, open(RD / "rows/RD2r.jsonl"))}
col = lambda r, k, w: r[f"{k}_{w}"] < 0  # noqa: E731
print("episodes checked", len(C), "of", len(R), "; missing:", sorted(set(R) - set(C)))
print("\nUSED grasp in collision (voxels | truth), counts: grasp / pregrasp / front / any of the three")
for lv in "12":
    for ok in (True, False):
        ns = [n for n in C if n.split("_")[1][1] == lv and bool(R[n]["success_45"]) == ok]
        u = [C[n][0] for n in ns]
        cell = lambda w: " / ".join(str(sum(col(x, k, w) for x in u)) for k in ("grasp", "pre", "front")) + " / " + str(sum(any(col(x, k, w) for k in ("grasp", "pre", "front")) for x in u))  # noqa: E731
        print(f"{BAND[lv]:7s} RD2r {'success' if ok else 'failure'} n={len(ns):2d}: voxels {cell('vox')} | truth {cell('true')}")
print("\nRD2r FAILURES: a candidate clear (>= 0) in voxels at grasp AND pregrasp (front also required in brackets)")
tot = defaultdict(int)
for n in sorted(C):
    if R[n]["success_45"]:
        continue
    cs = C[n]
    clear = [c for c in cs if c["grasp_vox"] >= 0 and c["pre_vox"] >= 0]
    clear3 = [c for c in clear if c["front_vox"] >= 0]
    best = clear[0] if clear else None
    lv = n.split("_")[1][1]
    tot[(lv, "fail")] += 1
    if best:
        tot[(lv, "has")] += 1
        tot[(lv, "has_true_clear")] += bool(best["grasp_true"] >= 0 and best["pre_true"] >= 0)
        tot[(lv, "has3")] += bool(clear3)
        tot[(lv, "rank0")] += best["rank"] == 0
    print(n[10:], "cands", len(cs), "used(vox gr/pre)", cs[0]["grasp_vox"], cs[0]["pre_vox"], "| first clear rank", best and best["rank"], "of", len(clear), "clear;",
          "its truth gr/pre", best and (best["grasp_true"], best["pre_true"]), "score", best and best["score"], "(used", cs[0]["score"], ")")
for lv in "12":
    print(BAND[lv], {k[1]: v for k, v in tot.items() if k[0] == lv})
print("\nAGREEMENT over all checked poses (voxel collision vs truth collision, <0):")
for k in ("front", "pre", "grasp"):
    a = [(r[f"{k}_vox"] < 0, r[f"{k}_true"] < 0) for cs in C.values() for r in cs]
    cnt = lambda x, y: sum(1 for p in a if p == (x, y))  # noqa: E731
    print(f"{k:6s} n={len(a)}  vox-clear&true-clear {cnt(False, False)}  vox-coll&true-coll {cnt(True, True)}  vox-coll&true-clear {cnt(True, False)}  vox-clear&true-coll {cnt(False, True)}")
a = [(r[f"{k}_vox"], r[f"{k}_true"]) for cs in C.values() for r in cs for k in ("front", "pre", "grasp")]
import numpy as np
d = np.array([x - y for x, y in a])
print("vox - truth signed distance (cm): median %.2f, 10/90 pct %.2f/%.2f" % (np.median(d), *np.percentile(d, [10, 90])))
