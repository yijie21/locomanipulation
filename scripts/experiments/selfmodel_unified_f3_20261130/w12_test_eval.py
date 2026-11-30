"""selfmodel_unified_w12_test_20261130: the registered evaluation of W12 on the four tasks' test episodes (read only).

  python3 f3s_test_eval.py <run dir> <selfmodel_unified_20261127's run dir>

Arms (rows <arm>_<task>.jsonl in <run>/rows): AF1, UF1 (F1 again from this copy), AW12, UW12 (W12). The statistics are
simplecmp's (scmp_eval.py, imported, as uni_eval.py): per layout (task, index; levels 0-2 of one index are one layout, 40
layouts) the sign test, per episode the exact McNemar test, the difference's 95 % interval from 4000 layout resamples, seed 0.

Printed, in order:
  1. consistency: AF1 and UF1 against the 2026-11-28 rows of the same name (outcome, success time, every stage's landing)
  2. success per task and arm, 45 s and official
  3. paired comparisons: MAIN UW12 vs AW12; UW12 vs UF1; AW12 vs AF1; UF1 vs AF1 (the current main table, described)
  4. no-regress at 45 s per task: UW12 vs UF1, AW12 vs AF1
  5. crouch episodes (pz > 0): D's entry error at its label, paired UW12 - UF1 (mean, median, how many higher), per task too
  6. success time medians per arm and task
  7. the entry's criteria C1-C4 and the outcome
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "selfmodel_simplecmp_20261126"))
import scmp_eval as SE  # noqa: E402

RUN, OLD = Path(sys.argv[1]), Path(sys.argv[2])
TASKS, SHORT, LIMITS = SE.TASKS, SE.SHORT, SE.LIMITS
ARMS = ("AF1", "UF1", "AW12", "UW12")
rows = {a: SE.rows_of(RUN / "rows", a) for a in ARMS}
old = {a: SE.rows_of(OLD / "rows", a) for a in ("AF1", "UF1")}
eps = [(t, e) for t in TASKS for e in range(30)]


def same(r1, r2) -> bool:
    if r1 is None or r2 is None:
        return False
    for k in ("success_45", "success_official", "t_success", "fell"):
        if r1.get(k) != r2.get(k):
            return False
    s = lambda r: [(x["stage"], x.get("err_cm"), x.get("miss")) for x in r.get("stages", [])]  # noqa: E731
    return s(r1) == s(r2)


def e_err(r):
    return (SE.stage(r, "entry").get("correct") or {}).get("pred_err13_cm")


print("== 1. consistency (this copy's F1 rows against 2026-11-28's)")
c4 = True
for a in ("AF1", "UF1"):
    diff = [k for k in eps if not same(rows[a].get(k), old[a].get(k))]
    c4 &= not diff and len(rows[a]) == 120
    print(f"  {a}: {len(rows[a])} rows, {len(diff)} differ {diff[:10]}")

print("== 2. success per task (45 s / official)")
for t in TASKS:
    print(f"  {SHORT[t]:14s}: " + ", ".join(
        f"{a} {sum(bool(rows[a].get((t, e), {}).get('success_45')) for e in range(30))} / "
        f"{sum(bool(rows[a].get((t, e), {}).get('success_official')) for e in range(30))}" for a in ARMS))
print("  all four      : " + ", ".join(
    f"{a} {sum(bool(r.get('success_45')) for r in rows[a].values())} / {sum(bool(r.get('success_official')) for r in rows[a].values())}"
    for a in ARMS))

print("== 3. paired comparisons")
rng = np.random.default_rng(0)
main = {}
for lab, col in LIMITS:
    for nm, a, b in (("MAIN UW12 vs AW12", "AW12", "UW12"), ("UW12 vs UF1", "UF1", "UW12"), ("AW12 vs AF1", "AF1", "AW12"),
                     ("UF1 vs AF1 (current)", "AF1", "UF1")):  # fmt: skip
        o = SE.paired(rows[a], rows[b], eps, col, rng)
        if nm.startswith("MAIN"):
            main[lab] = o
        print(f"  {nm:20s} {lab:8s} all four: {SE.fmt_pair(o)}")
        if nm.startswith("MAIN"):
            for t in TASKS:
                o = SE.paired(rows[a], rows[b], [x for x in eps if x[0] == t], col, rng)
                print(f"  {'':20s} {lab:8s} {SHORT[t]}: {SE.fmt_pair(o)}")

print("== 4. no-regress at 45 s per task")
c3 = True
for t in TASKS:
    n = {a: sum(bool(rows[a].get((t, e), {}).get("success_45")) for e in range(30)) for a in ARMS}
    ok = n["UW12"] >= n["UF1"] - 1 and n["AW12"] >= n["AF1"] - 1
    c3 &= ok
    print(f"  {SHORT[t]:14s}: UW12 {n['UW12']} vs UF1 {n['UF1']}, AW12 {n['AW12']} vs AF1 {n['AF1']} -> {'ok' if ok else 'REGRESS'}")

print("== 5. crouch episodes: D's entry error, UW12 - UF1 (cm)")
allk = []
for t in TASKS:
    ks = [k for k in eps if k[0] == t and k in rows["UF1"] and rows["UF1"][k]["pz"] > 0
          and e_err(rows["UF1"][k]) is not None and k in rows["UW12"] and e_err(rows["UW12"][k]) is not None]
    allk += ks
    if ks:
        d = [e_err(rows["UW12"][k]) - e_err(rows["UF1"][k]) for k in ks]
        print(f"  {SHORT[t]:14s}: n {len(d)}, mean {np.mean(d):+.3f}, median {statistics.median(d):+.3f}, higher in {sum(x > 0 for x in d)}")
d = [e_err(rows["UW12"][k]) - e_err(rows["UF1"][k]) for k in allk]
mean_d, med_d = (float(np.mean(d)), statistics.median(d)) if d else (float("nan"), float("nan"))
print(f"  all crouch    : n {len(d)}, mean {mean_d:+.3f}, median {med_d:+.3f}, higher in {sum(x > 0 for x in d)};  "
      f"UF1 median {statistics.median([e_err(rows['UF1'][k]) for k in allk]):.3f}, UW12 median {statistics.median([e_err(rows['UW12'][k]) for k in allk]):.3f}")

print("== 6. success time median (s, successes at 45 s)")
for t in TASKS:
    print(f"  {SHORT[t]:14s}: " + ", ".join(
        f"{a} {SE.med([r['t_success'] for (tt, _), r in rows[a].items() if tt == t and r.get('success_45')]):.2f}" for a in ARMS))

print("== 7. criteria")
o = main["official"]
c1 = (o["y"] - o["x"]) >= 8 and o["p_sign"] < 0.05
c2 = bool(d) and mean_d <= 0.5 and med_d <= 0.5
print(f"  C1 official UW12 - AW12 >= +8 and layout sign test p < 0.05: {c1} ({o['y'] - o['x']:+d}, p {o['p_sign']:.4g})")
print(f"  C2 crouch D entry error UW12 - UF1, mean and median <= +0.5 cm: {c2} ({mean_d:+.3f}, {med_d:+.3f})")
print(f"  C3 no task loses more than 1 at 45 s (UW12 vs UF1, AW12 vs AF1): {c3}")
print(f"  C4 AF1 and UF1 equal 2026-11-28's rows: {c4}")
if not c4:
    print("  -> STOP: find the difference before reporting any number")
elif c1 and c2 and c3:
    print("  -> ADOPT: the main table's timing becomes W12 (UW12 vs AW12), F1's row kept beside it")
else:
    print("  -> KEEP F1 in the main table; report W12 as described")
