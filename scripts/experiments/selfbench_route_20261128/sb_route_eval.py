"""selfbench_route_20261128: the dev numbers of the U arm (description only, no test). Read-only.

    python3 sb_route_eval.py <route_dev dir> [--base <bench_dev rows dir>]
Blocked episodes by band (block.jsonl), among RD2's failures and successes (RD2 = bench_dev/rows/RD2.jsonl; RD2r, the rerun with
--record-ref/--film, is checked equal to it), routes planned (via files), U against RD2 at 45 s by band with the paired counts,
and the right-hand finger (right_hand_index_*/middle_*) hits on the furniture ("room") in the rows' `hits`, RD2 against U, over
the blocked episodes and over the routed ones.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("rd", type=Path)
ap.add_argument("--base", type=Path, default=Path("/workspace/code/locomanipulation-selfwm/outputs/selfbench_20261127/bench_dev/rows"))
ap.add_argument("--u", default="U", help="the arm's rows file name (U, or U_w)")
ap.add_argument("--via", default="via", help="its via dir (via, or via_w)")
g = ap.parse_args()
BAND = {"0": "low", "1": "midlow", "2": "midhigh"}


def load(f):
    return {(r["level"], int(r["index"])): r for r in map(json.loads, open(f))}


RD2, RD2r, U = load(g.base / "RD2.jsonl"), load(g.rd / "rows/RD2r.jsonl"), load(g.rd / f"rows/{g.u}.jsonl")
blk = {}
for l in open(g.rd / "block.jsonl"):
    r = json.loads(l)
    lv, ix = r["name"].split("_L")[1].split("_e")
    blk[(lv, int(ix))] = r
via = {tuple(f.stem.split("_L")[1].split("_e")[:1]) + (int(f.stem.split("_e")[1]),) for f in (g.rd / g.via).glob("via_*.npz")}
via = {(a, b) for a, b in via}
keys = sorted(RD2)
s45 = lambda R, k: bool(R[k]["success_45"])  # noqa: E731
print("RD2r == RD2 (success_45):", sum(s45(RD2r, k) == s45(RD2, k) for k in keys), "of", len(keys))
FING = lambda h: h[0] in ("front", "pregrasp") and h[1].startswith(("right_hand_index", "right_hand_middle")) and h[2] == "room"  # noqa: E731
FING_ANY = lambda h: h[1].startswith("right_hand_") and h[2] == "room"  # noqa: E731


def nfing(R, k, f=FING):
    return sum(1 for h in R[k].get("hits", []) if f(h))


print("\nband   n  RD2  U | blocked  (RD2 fail/ok)  routed | U only / RD2 only")
tot = defaultdict(int)
for lv in "012":
    ks = [k for k in keys if k[0] == lv]
    b = [k for k in ks if blk.get(k, {}).get("blocked")]
    r_ = [k for k in b if k in via]
    c = dict(n=len(ks), rd2=sum(s45(RD2, k) for k in ks), u=sum(s45(U, k) for k in ks), blk=len(b),
             blk_fail=sum(not s45(RD2, k) for k in b), blk_ok=sum(s45(RD2, k) for k in b), routed=len(r_),
             uonly=sum(s45(U, k) and not s45(RD2, k) for k in ks), ronly=sum(s45(RD2, k) and not s45(U, k) for k in ks))
    for k_, v in c.items():
        tot[k_] += v
    print(f"{BAND[lv]:7s}{c['n']:3d}{c['rd2']:4d}{c['u']:4d} | {c['blk']:5d}  ({c['blk_fail']}/{c['blk_ok']})  {c['routed']:6d} | {c['uonly']} / {c['ronly']}")
c = tot
print(f"{'all':7s}{c['n']:3d}{c['rd2']:4d}{c['u']:4d} | {c['blk']:5d}  ({c['blk_fail']}/{c['blk_ok']})  {c['routed']:6d} | {c['uonly']} / {c['ronly']}")
nf = sum(1 for k in keys if not s45(RD2, k))
print(f"RD2 failures {nf}; blocked among RD2 failures {c['blk_fail']}; among RD2 successes {c['blk_ok']}")
print("\nrouted episodes: RD2 -> U (success_45, pregrasp err cm RD2 -> U, finger-room hits front/pregrasp RD2 -> U)")
for k in sorted(k for k in blk if blk[k].get("blocked") and k in via):
    pe = lambda R: next((s["err_cm"] for s in R[k]["stages"] if s["stage"] == "pregrasp"), None)  # noqa: E731
    print(k, BAND[k[0]], s45(RD2, k), "->", s45(U, k), pe(RD2), "->", pe(U), nfing(RD2, k), "->", nfing(U, k),
          "min_vox_cm", blk[k].get("min_vox_cm"), blk[k].get("stage"), blk[k].get("link"))
for name, ks in (("blocked", [k for k in keys if blk.get(k, {}).get("blocked")]), ("routed", [k for k in keys if blk.get(k, {}).get("blocked") and k in via]),
                 ("all 60", keys)):
    print(f"\n{name}: episodes with right-hand index/middle finger on the furniture in front/pregrasp: RD2 {sum(nfing(RD2, k) > 0 for k in ks)}, "
          f"U {sum(nfing(U, k) > 0 for k in ks)} of {len(ks)}; any right-hand link on furniture, any phase: RD2 {sum(nfing(RD2, k, FING_ANY) > 0 for k in ks)}, U {sum(nfing(U, k, FING_ANY) > 0 for k in ks)}")

print("\nRD2 failures with a right-hand index/middle finger on the furniture in front/pregrasp, by band (all RD2 failures / blocked ones / routed ones):")
for lv in "12":
    f = [k for k in keys if k[0] == lv and not s45(RD2, k)]
    fh = [k for k in f if nfing(RD2, k) > 0]
    print(BAND[lv], "failures", len(f), "with finger hits", len(fh), "of those blocked", sum(bool(blk.get(k, {}).get("blocked")) for k in fh),
          "routed", sum(k in via for k in fh), "| U fixes", sum(s45(U, k) for k in fh))
