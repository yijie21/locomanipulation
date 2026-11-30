"""selfmodel_unified_abl_20261130: F3S taken apart on the development episodes; the entry's numbers and flags (read only).

  python3 abl_eval.py <abl run dir>

Per task, timing (F1, C, L, P, H, S) and arm (A, U): successes at 45 s and official, the success time median, the hand's
distance to the pregrasp goal when the pregrasp stage ends (stage err_cm: after the settle or the hold, i.e. as the entry's
command goes out, less the 0.3 s hold where there is one; straight-reach episodes apart for TabletopGrasp's U), D's entry
error (U), close-phase table contacts (the first knock in the close with the table), and against F1 of the same arm and
task: successes lost / gained at 45 s and the paired success-time saving. Then the consistency checks against earlier rows
of the same episodes, and the entry's flags.
"""

import json
import statistics
import sys
from pathlib import Path

RUN = Path(sys.argv[1])
W = Path("/workspace/code/locomanipulation-selfwm/outputs")
TASKS = ("BendPickMP", "TabletopGraspMP")
TIMS = ("F1", "C", "L", "P", "H", "S")


def load(f):
    f = Path(f)
    return {(r["level"], int(r["index"])): r for r in map(json.loads, open(f))} if f.exists() else None


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def stage(r, n):
    return next((s for s in r["stages"] if s["stage"] == n), {})


def e_err(r):
    return (stage(r, "entry").get("correct") or {}).get("pred_err13_cm")


def routed(r):
    return bool((r.get("avoid") or {}).get("n_via"))


def table_close(r):
    k = r.get("knocked") or {}
    return k.get("phase") == "close" and any("table" in x for x in k.get("touch", []))


rows = {(k, tm, T): load(RUN / "rows" / f"{k}_{tm}_{T}.jsonl") for k in "AU" for tm in TIMS for T in TASKS}
flags = {}
for T in TASKS:
    print(f"== {T}")
    for k in "AU":
        base = rows[(k, "F1", T)]
        for tm in TIMS:
            R = rows[(k, tm, T)]
            if R is None:
                print(f"  {k}_{tm}: no rows")
                continue
            V = list(R.values())
            ok = [r for r in V if r.get("success_45")]
            straight = [r for r in V if not routed(r)]
            lost = [key for key in R if base and base[key].get("success_45") and not R[key].get("success_45")]
            gain = [key for key in R if base and not base[key].get("success_45") and R[key].get("success_45")]
            both = [key for key in R if base and base[key].get("success_45") and R[key].get("success_45")]
            save = med([base[key]["t_success"] - R[key]["t_success"] for key in both])
            cr = [key for key in R if R[key]["pz"] > 0 and e_err(R[key]) is not None and base and e_err(base[key]) is not None]
            dcr = med([e_err(R[key]) - e_err(base[key]) for key in cr])
            gap_s = med([stage(r, "pregrasp").get("err_cm") for r in straight])
            sk = [key for key in R if not routed(R[key]) and base and stage(R[key], "pregrasp").get("err_cm") is not None
                  and stage(base[key], "pregrasp").get("err_cm") is not None]
            dgap = med([stage(R[key], "pregrasp")["err_cm"] - stage(base[key], "pregrasp")["err_cm"] for key in sk])
            print(f"  {k}_{tm:2s} 45 s {len(ok):2d} official {sum(bool(r.get('success_official')) for r in V):2d}  t med {med([r['t_success'] for r in ok])}"
                  f"  vs F1: lost {len(lost)} gained {len(gain)}, time saved {save}"
                  f"  | gap at the entry's command (straight, n {len(straight)}) {gap_s} cm, paired vs F1 {dgap}"
                  + (f", routed {med([stage(r, 'pregrasp').get('err_cm') for r in V if routed(r)])} cm" if any(routed(r) for r in V) else "")
                  + f"  | close-table knocks {sum(table_close(r) for r in V)}"
                  + (f"  | D entry err {med([e_err(r) for r in V])} (crouch paired vs F1 {dcr}, n {len(cr)})" if k == "U" else ""))
            if tm != "F1":
                f = flags.setdefault((k, tm), [])
                if len(lost) - len(gain) >= 2:
                    f.append(f"{T}: net {len(gain) - len(lost)} at 45 s")
                if tm in ("P", "H", "S") and dgap is not None and dgap > 5:
                    f.append(f"{T}: straight gap {dgap:+.3f} cm vs F1")
                if k == "U" and dcr is not None and dcr > 0.3:
                    f.append(f"{T}: crouch D entry error {dcr:+.3f} cm")

print("== consistency with earlier rows of the same episodes (success_45, t_success, the pregrasp's S0)")
for (k, tm, T), f in ((("A", "F1", "BendPickMP"), W / "selfmodel_unified_f3_20261130/dev/rows/AF1_BendPickMP.jsonl"),
                      (("U", "F1", "BendPickMP"), W / "selfmodel_unified_f3_20261130/dev/rows/UF1_BendPickMP.jsonl"),
                      (("A", "S", "BendPickMP"), W / "selfmodel_unified_f3_20261130/dev_s/rows/AF3S_BendPickMP.jsonl"),
                      (("U", "S", "BendPickMP"), W / "selfmodel_unified_f3_20261130/dev_s/rows/UF3S_BendPickMP.jsonl"),
                      (("A", "F1", "TabletopGraspMP"), W / "simple_dev_vastgpu_20261127/uni_dev/rows/AF1.jsonl")):
    a, b = rows[(k, tm, T)], load(f)
    if a is None or b is None:
        print(f"  {k}_{tm} {T}: missing")
        continue
    key = lambda r: (r.get("success_45"), r.get("t_success"), stage(r, "pregrasp").get("S0"))  # noqa: E731
    diff = [x for x in sorted(set(a) | set(b)) if x not in a or x not in b or key(a[x]) != key(b[x])]
    print(f"  {k}_{tm} {T} vs {f.parent.parent.name}/{f.name}: {len(diff)} of {len(set(a) | set(b))} differ {diff[:8]}")

print("== flags (a change hurts an arm: net loss >= 2 at 45 s on a task; P/H/S: straight-reach gap, paired median vs F1, > +5 cm; U: crouch D entry error > +0.3 cm)")
for (k, tm), f in sorted(flags.items()):
    print(f"  {k}_{tm}: {'; '.join(f) if f else 'none'}")
