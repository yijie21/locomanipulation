"""selfmodel_unified_fastsettle_20261130: C+L+P with the settle kept, and two faster settle windows, on the development
episodes; the entry's numbers, conditions and choice (read only).

  python3 fs_eval.py <fastsettle run dir> <abl run dir>

Per task, timing (F1, CLP, W12, W5) and arm (A, U): successes at 45 s and official, success time median and max, against
F1 of the same arm and task the successes lost / gained and the paired time saving, the settle waits after the pregrasp and
after the entry (medians), the hand's distance to the pregrasp goal as the entry's command goes out (on the episodes A_F1
grasps, and on all straight reaches), close-phase table knocks, and for U D's entry error (the crouch episodes paired with
F1: median, mean, how many higher). Then F1 against abl_dev.sh's F1 rows, the four conditions per variant, and the choice.
"""

import json
import statistics
import sys
from pathlib import Path

RUN, ABL = Path(sys.argv[1]), Path(sys.argv[2])
TASKS = ("BendPickMP", "TabletopGraspMP")
TIMS = ("F1", "CLP", "W12", "W5")
VARIANTS = ("CLP", "W12", "W5")  # the settle window, largest first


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


def wait(r, n):
    return (stage(r, n).get("settle") or {}).get("wait_s")


def table_close(r):
    k = r.get("knocked") or {}
    return k.get("phase") == "close" and any("table" in x for x in k.get("touch", []))


rows = {(k, tm, T): load(RUN / "rows" / f"{k}_{tm}_{T}.jsonl") for k in "AU" for tm in TIMS for T in TASKS}
cond = {v: {} for v in VARIANTS}
for T in TASKS:
    print(f"== {T}")
    a_ok = [q for q, r in (rows[("A", "F1", T)] or {}).items() if r.get("success_45")]
    for k in "AU":
        base = rows[(k, "F1", T)]
        for tm in TIMS:
            R = rows[(k, tm, T)]
            if R is None:
                print(f"  {k}_{tm}: no rows")
                continue
            V = list(R.values())
            ok = [r for r in V if r.get("success_45")]
            lost = [q for q in R if base[q].get("success_45") and not R[q].get("success_45")]
            gain = [q for q in R if not base[q].get("success_45") and R[q].get("success_45")]
            both = [q for q in R if base[q].get("success_45") and R[q].get("success_45")]
            save = med([base[q]["t_success"] - R[q]["t_success"] for q in both])
            gap_a = med([stage(R[q], "pregrasp").get("err_cm") for q in a_ok])
            gap_s = med([stage(r, "pregrasp").get("err_cm") for r in V if not routed(r)])
            line = (f"  {k}_{tm:3s} 45 s {len(ok):2d} official {sum(bool(r.get('success_official')) for r in V):2d}  t med {med([r['t_success'] for r in ok])}"
                    f" max {max((r['t_success'] for r in ok), default=None)}  vs F1: lost {len(lost)} gained {len(gain)}, saved {save}"
                    f"  | settle pregrasp {med([wait(r, 'pregrasp') for r in V])} entry {med([wait(r, 'entry') for r in V])} s"
                    f"  | gap at the entry's command: A_F1's grasps {gap_a}, straight {gap_s} cm  | close-table knocks {sum(table_close(r) for r in V)}")
            if k == "U":
                cr = [q for q in R if R[q]["pz"] > 0 and e_err(R[q]) is not None and e_err(base[q]) is not None]
                d = [e_err(R[q]) - e_err(base[q]) for q in cr]
                crok = [R[q] for q in R if R[q]["pz"] > 0 and R[q].get("success_45")]
                line += (f"  | D entry err {med([e_err(r) for r in V])}; crouch vs F1 median {med(d)}, mean "
                         f"{round(sum(d) / len(d), 3) if d else None}, higher {sum(x > 0 for x in d)} / {len(d)}"
                         f"  | crouch: 45 s {len(crok)}, within 8 s {sum(bool(r.get('success_official')) for r in crok)}"
                         f" (max {max((r['t_success'] for r in crok), default=None)})")
                if tm in VARIANTS:
                    if T == "BendPickMP":
                        cond[tm]["ii"] = (med(d) is not None and med(d) <= 0.2, med(d))
                        cond[tm]["iv"] = (all(r.get("success_official") for r in crok) and len(crok) > 0,
                                          f"{sum(bool(r.get('success_official')) for r in crok)} / {len(crok)}")
            if tm in VARIANTS:
                c = cond[tm].setdefault("i", [True, []])
                if len(lost) - len(gain) >= 2:
                    c[0] = False
                    c[1].append(f"{k} {T} net {len(gain) - len(lost)}")
                if k == "A" and T == "TabletopGraspMP":
                    cond[tm]["iii"] = (gap_a is not None and gap_a <= 5, gap_a)
            print(line)

print("== consistency: F1 against abl_dev.sh's F1 rows (success_45, t_success, the pregrasp's S0, D's entry error)")
for k in "AU":
    for T in TASKS:
        a, b = rows[(k, "F1", T)], load(ABL / "rows" / f"{k}_F1_{T}.jsonl")
        if a is None or b is None:
            print(f"  {k}_F1 {T}: missing")
            continue
        key = lambda r: (r.get("success_45"), r.get("t_success"), stage(r, "pregrasp").get("S0"), e_err(r))  # noqa: E731
        diff = [q for q in sorted(set(a) | set(b)) if q not in a or q not in b or key(a[q]) != key(b[q])]
        print(f"  {k}_F1 {T}: {len(diff)} of {len(set(a) | set(b))} differ {diff[:8]}")

print("== conditions: (i) no arm nets -2 or worse at 45 s against F1 on a task; (ii) U BendPick crouch D entry error, paired")
print("   median vs F1 <= +0.2 cm; (iii) TabletopGrasp A: gap at the entry's command on A_F1's grasps, median <= 5 cm;")
print("   (iv) BendPick U: every crouch episode grasped at 45 s is grasped within 8 s")
choice = None
for v in VARIANTS:
    c = cond[v]
    i, ii, iii, iv = c.get("i", [None, []]), c.get("ii", (None, None)), c.get("iii", (None, None)), c.get("iv", (None, None))
    print(f"  {v}: (i) {i[0]} {i[1]}  (ii) {ii[0]} ({ii[1]})  (iii) {iii[0]} ({iii[1]})  (iv) {iv[0]} ({iv[1]})")
    if choice is None and i[0] and ii[0] and iii[0] and iv[0]:
        choice = v
print(f"  -> choice (the largest window passing all four): {choice or 'none'}")
