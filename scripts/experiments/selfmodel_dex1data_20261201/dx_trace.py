"""Read-only traces behind selfmodel_dex1data_20261201's targeted numbers (rows of $O/tg; D2's match rows: targeted_matchstart_20261201).
usage: dx_trace.py <O>   prints (1) success recounted from the rows by each success field, (2) press outcomes per episode
(ok / shallow = the target moved but under the threshold / wrong = another key pressed / none) and their RDT -> RDTX
transitions, (3) the tip's landed-minus-predicted miss per stage (median, p90, count over 4 cm), (4) the PianoPress episodes
whose first reach (pregrasp) misses by more than 4 cm under RDTX, beside the same episodes under RDT."""
import json
import os
import sys
from collections import Counter

import numpy as np

O = sys.argv[1]
M = "/workspace/code/locomanipulation-selfwm/outputs/targeted_matchstart_20261201"
TASKS, SETS = ("PianoPress", "ButtonPress", "ShelfPick"), ("walk", "stance", "match")


def rows(st, t, arm):
    f = f"{O}/tg/{st}/{t}_{arm}.jsonl"
    if not os.path.exists(f):
        f = f"{M}/{st}/{t}_{arm}.jsonl"
    return {json.loads(x)["ep"]: json.loads(x) for x in open(f)} if os.path.exists(f) else None


def corr(r, stage):
    return next((s["correct"] for s in r["stages"] if s.get("stage") == stage and s.get("correct")), None)


def kind(r):
    if r["success_45"]:
        return "ok"
    p = r.get("press") or {}
    if p.get("wrong"):
        return "wrong"
    return "shallow" if (p.get("target_mm") or 0) > 0 else "none"


print("(1) success recounted from the rows")
for st in SETS:
    for t in TASKS:
        for arm in ("RDT", "RDTX"):
            R = rows(st, t, arm)
            if R:
                n = {k: sum(bool(r.get(k)) for r in R.values()) for k in ("success_45", "success_end", "success_official")}
                print(f"  {st:6s} {t:11s} {arm:4s}: {len(R)} rows, {n}, fell {sum(bool(r.get('fell')) for r in R.values())}")
print("(2) press outcomes (threshold: the row's press.thr_mm)")
for st in SETS:
    for t in TASKS[:2]:
        a, b = rows(st, t, "RDT"), rows(st, t, "RDTX")
        ks = sorted(set(a) & set(b))
        print(f"  {st:6s} {t:11s}: RDT {dict(Counter(kind(a[k]) for k in ks))} | RDTX {dict(Counter(kind(b[k]) for k in ks))} | "
              f"RDT -> RDTX {dict(Counter((kind(a[k]), kind(b[k])) for k in ks))}")  # fmt: skip
        for arm, R in (("RDT", a), ("RDTX", b)):
            w = [r["press"] for r in R.values() if kind(r) == "wrong"]
            if w:
                print(f"      {arm} wrong key: (key - target, phase) {dict(Counter((p['wrong']['key'] - p['target'], p['wrong']['phase']) for p in w))}")
print("(3) tip landed - predicted (heading frame), per stage")
for t in TASKS:
    for st in SETS:
        for arm in ("RDT", "RDTX"):
            R = rows(st, t, arm)
            if not R:
                continue
            ok = np.array([bool(r["success_45"]) for r in R.values()])
            for stage in ("pregrasp", "entry"):
                C = [corr(r, stage) for r in R.values()]
                e = np.array([c["pred_err_tip_cm"] if c else np.nan for c in C], float)
                d = np.array([100 * (np.array(c["land_htip"]) - np.array(c["pred_htip"])) if c else [np.nan] * 3 for c in C])
                at = np.array([c["pred_att_deg"] if c else np.nan for c in C], float)
                print(f"  {t:11s} {st:6s} {arm:4s} {stage:8s}: miss median {np.nanmedian(e):.2f} cm, p90 {np.nanpercentile(e, 90):.2f}, over 4 cm {int((e > 4).sum())} "
                      f"(of them failed {int(((e > 4) & ~ok).sum())}); median x {np.nanmedian(d[:, 0]):+.2f} y {np.nanmedian(d[:, 1]):+.2f} z {np.nanmedian(d[:, 2]):+.2f} cm; "
                      f"attitude off the prediction median {np.nanmedian(at):.1f} deg")  # fmt: skip
print("(4) PianoPress: episodes whose pregrasp misses by more than 4 cm under RDTX")
for st in SETS:
    a, b = rows(st, "PianoPress", "RDT"), rows(st, "PianoPress", "RDTX")
    big = [k for k in sorted(b) if corr(b[k], "pregrasp")["pred_err_tip_cm"] > 4]
    rest = [k for k in sorted(b) if k not in big]
    print(f"  {st}: {len(big)} episodes {big}; level 1 among them {sum(str(b[k]['level']) == '1' for k in big)}, level 1 among all {sum(str(r['level']) == '1' for r in b.values())}/{len(b)}")
    for nm, ks in (("over 4 cm", big), ("the rest", rest)):
        if not ks:
            continue
        X, Y = [corr(b[k], "pregrasp") for k in ks], [corr(a[k], "pregrasp") for k in ks]
        du = 100 * np.array([np.array(x["u"][1:4]) - np.array(y["u"][1:4]) for x, y in zip(X, Y)])
        print(f"    {nm} (n {len(ks)}): RDTX miss median {np.median([x['pred_err_tip_cm'] for x in X]):.2f} cm, attitude off {np.median([x['pred_att_deg'] for x in X]):.1f} deg, "
              f"success {sum(bool(b[k]['success_45']) for k in ks)}; the same episodes under RDT: miss median {np.median([y['pred_err_tip_cm'] for y in Y]):.2f} cm, "
              f"attitude off {np.median([y['pred_att_deg'] for y in Y]):.1f} deg, success {sum(bool(a[k]['success_45']) for k in ks)}; "
              f"command RDTX - RDT median x {np.median(du[:, 0]):+.2f} y {np.median(du[:, 1]):+.2f} z {np.median(du[:, 2]):+.2f} cm; "
              f"episodes with a pregrasp-phase hit RDTX {sum(any(h[0] == 'pregrasp' for h in b[k]['hits']) for k in ks)}, RDT {sum(any(h[0] == 'pregrasp' for h in a[k]['hits']) for k in ks)}")  # fmt: skip
