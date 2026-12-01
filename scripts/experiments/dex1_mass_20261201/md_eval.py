"""dex1_mass_20261201's evaluation (registered with the pre-registration; reads rows and logs only).

  md_eval.py <run dir>
<run dir>/{off,on}/<task>_{A,RDT}.jsonl for PianoPress, ButtonPress, ShelfPick (ScaleBFM, walk-in setting, dev 0-29);
on = TG_DEX1_MASS_MATCH=1 (the Dex1 hands at the Dex3's mass and centre of mass). Pairs by (level, index). Prints per task:
  - mechanism: the "TG_DEX1_MASS_MATCH" lines in the on / off logs; the walk's stop (bel pt) on - off (median cm)
  - RDT, per stage (pregrasp in the air, entry): the tool point's landed - predicted z (heading frame; median off / on, and
    the per-episode on - off median and how many episodes lower), the 3-D tool-point miss (pred_err_tip_cm) median off / on
  - A, per stage: tip_depth_cm (along the push) median off / on and per-episode on - off median; err_cm median off / on
  - success (45 s) off / on for A and RDT, exact McNemar on vs off
"""

import glob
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


def stage(r, st):
    return next((s for s in r["stages"] if s["stage"] == st), None)


def f(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return "%.2f" % np.median(v) if v else "-"


def main(run):
    for t in TASKS:
        G = {(c, a): rows(f"{run}/{c}/{t}_{a}.jsonl") for c in ("off", "on") for a in ("A", "RDT")}
        print(f"== {t}")
        for c in ("off", "on"):
            n = sum(open(p).read().count("TG_DEX1_MASS_MATCH: right hand") for p in glob.glob(f"{run}/{c}/logs/{t}_*.log"))
            print(f"  mechanism {c}: 'TG_DEX1_MASS_MATCH: right hand' lines in the logs {n}")
        for a in ("A", "RDT"):
            off, on = G[("off", a)], G[("on", a)]
            if not (off and on):
                continue
            ks = sorted(set(off) & set(on))
            d = [100 * np.linalg.norm(np.subtract(on[k]["bel"]["pt"][:2], off[k]["bel"]["pt"][:2])) for k in ks]
            print(f"  {a}: success off {sum(bool(off[k]['success_45']) for k in ks)}/{len(ks)}, on "
                  f"{sum(bool(on[k]['success_45']) for k in ks)}/{len(ks)}; on only : off only = {mcn(on, off)}; "
                  f"walk stop on - off median {f(d)} cm")
            for st in ("pregrasp", "entry"):
                if a == "RDT":
                    z, e = {}, {}
                    for c, R in (("off", off), ("on", on)):
                        for k in ks:
                            cc = (stage(R[k], st) or {}).get("correct") or {}
                            if cc.get("land_htip") and cc.get("pred_htip"):
                                z[(c, k)] = 100 * (cc["land_htip"][2] - cc["pred_htip"][2])
                                e[(c, k)] = cc.get("pred_err_tip_cm")
                    pk = [k for k in ks if ("off", k) in z and ("on", k) in z]
                    dz = [z[("on", k)] - z[("off", k)] for k in pk]
                    print(f"     RDT {st:8s}: tip z landed - predicted median off {f([z[('off', k)] for k in pk])}, on "
                          f"{f([z[('on', k)] for k in pk])} cm; per-episode on - off median {f(dz)} cm, lower in "
                          f"{sum(x < 0 for x in dz)}/{len(pk)}; tip miss 3-D median off {f([e[('off', k)] for k in pk])}, on "
                          f"{f([e[('on', k)] for k in pk])} cm")
                else:
                    dep = {c: {k: (stage(R[k], st) or {}).get("tip_depth_cm") for k in ks} for c, R in (("off", off), ("on", on))}
                    err = {c: [(stage(R[k], st) or {}).get("err_cm") for k in ks] for c, R in (("off", off), ("on", on))}
                    pk = [k for k in ks if dep["off"][k] is not None and dep["on"][k] is not None]
                    dd = [dep["on"][k] - dep["off"][k] for k in pk]
                    print(f"     A   {st:8s}: tip depth along the push median off {f([dep['off'][k] for k in pk])}, on "
                          f"{f([dep['on'][k] for k in pk])} cm (per-episode on - off median {f(dd)}, n {len(pk)}); palm err "
                          f"median off {f(err['off'])}, on {f(err['on'])} cm")


if __name__ == "__main__":
    main(sys.argv[1])
