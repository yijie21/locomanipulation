"""selfmodel_unified_20261127: the registered evaluation; read-only.

    python3 uni_eval.py --run <run dir> --main <the planner's prep bench dir> [--range <scmp_range.py json>] [--json F]

Arms (rows <arm>_<task>.jsonl in <run>/rows): A, AL (dryR), RD (R_D, --record-ref), U (the unified rule), AF and UF (A and U
with the fast timing). The statistics are simplecmp's (scmp_eval.py, imported): per layout (task, index; levels 0-2 of one
index are one layout, 40 layouts) the sign test, per episode the exact McNemar test, the success difference with a 95 %
interval from 4000 resamples of the layouts, seed 0.

Printed, in order:
  1. consistency: A against the prep run's A (main), AL against A, U against RD on the episodes U sent straight, and the
     pregrasp command state S0 of AF against A and of UF against U (the fast timing changes nothing before the first reach)
  2. the switch: per task the episodes blocked, routed, and U's route episodes; TabletopGrasp's against A's failures
  3. success per task and arm, 45 s and official
  4. the paired comparisons: main UF vs AF; U vs A; AF vs A; RD vs A; UF vs A (described, no criterion)
  5. timing: the success time's median per arm and task; the settle waits' medians (AF, UF)
  6. the gate: D's in-range share and error at the task label per task and arm (from --range), when given
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "selfmodel_simplecmp_20261126"))
import scmp_eval as SE  # noqa: E402

TASKS, SHORT, LIMITS = SE.TASKS, SE.SHORT, SE.LIMITS
ARMS = ("A", "AL", "RD", "U", "AF", "UF")
OUTCOME = ("success_45", "success_official", "t_success", "fell", "stages")


def same(r1: dict, r2: dict) -> bool:
    """Two rows of one episode agree on the outcome and on every stage's landing."""
    if r1 is None or r2 is None:
        return False
    for k in ("success_45", "success_official", "t_success", "fell"):
        if r1.get(k) != r2.get(k):
            return False
    s1 = [(s["stage"], s.get("err_cm"), s.get("miss")) for s in r1.get("stages", [])]
    s2 = [(s["stage"], s.get("err_cm"), s.get("miss")) for s in r2.get("stages", [])]
    return s1 == s2


def s0(r: dict):
    st = SE.stage(r or {}, "pregrasp")
    return st.get("S0")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--main", type=Path, required=True)
    ap.add_argument("--range", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--fast", default="", help="the fast arms' suffix: '1' reads AF1 / UF1 as AF / UF (round 2, 2026-11-28)")
    g = ap.parse_args()
    rows = {arm: SE.rows_of(g.run / "rows", arm + (g.fast if arm in ("AF", "UF") else "")) for arm in ARMS}
    if g.fast:
        print(f"(round 2: AF and UF below are the rows AF{g.fast} and UF{g.fast})")
    prep_a = SE.rows_of(g.main / "rows", "A")
    out: dict = {}
    eps = [(t, e) for t in TASKS for e in range(30)]

    print("== 1. consistency")
    for nm, X, Y in (("A = prep A", prep_a, rows["A"]), ("AL = A", rows["A"], rows["AL"])):
        k = [x for x in eps if x in X and x in Y]
        n_eq = sum(same(X[x], Y[x]) for x in k)
        print(f"  {nm}: {n_eq} / {len(k)} episodes the same")
        out[nm] = [n_eq, len(k)]
    straight = [x for x in eps if x in rows["U"] and not (rows["U"][x].get("avoid") or {}).get("n_via")]
    n_eq = sum(same(rows["RD"].get(x), rows["U"][x]) for x in straight)
    print(f"  U = RD where U went straight: {n_eq} / {len(straight)}")
    out["U = RD straight"] = [n_eq, len(straight)]
    for nm, X, Y in (("AF S0 = A S0", rows["A"], rows["AF"]), ("UF S0 = U S0", rows["U"], rows["UF"])):
        k = [x for x in eps if x in X and x in Y and s0(X[x]) is not None]
        n_eq = sum(s0(X[x]) == s0(Y[x]) for x in k)
        print(f"  {nm}: {n_eq} / {len(k)}")
        out[nm] = [n_eq, len(k)]

    print("== 2. the switch (uni_block.py)")
    blk = {}
    for t in TASKS:
        f = g.run / "block" / f"{t}.jsonl"
        if f.exists():
            for line in open(f):
                b = json.loads(line)
                blk[(t, int(b["ep"]))] = b
    routed_u = {x for x in eps if x in rows["U"] and (rows["U"][x].get("avoid") or {}).get("n_via")}
    for t in TASKS:
        bl = [e for e in range(30) if blk.get((t, e), {}).get("blocked")]
        ru = [e for e in range(30) if (t, e) in routed_u]
        print(f"  {SHORT[t]:14s}: blocked {len(bl)} {bl}; U routed {len(ru)} {ru}")
        out[f"blocked {t}"] = bl
        out[f"U routed {t}"] = ru
    ta = "TabletopGraspMP"
    a_fail = {e for e in range(30) if (ta, e) in rows["A"] and not rows["A"][(ta, e)].get("success_45")}
    bl = {e for e in range(30) if blk.get((ta, e), {}).get("blocked")}
    print(f"  TabletopGrasp: A fails (45 s) {len(a_fail)}; blocked {len(bl)}; both {len(a_fail & bl)}; "
          f"A fails not blocked {sorted(a_fail - bl)}; blocked A succeeds {sorted(bl - a_fail)}")  # fmt: skip
    mv = [blk[(ta, e)]["min_vox_cm"] for e in range(30) if blk.get((ta, e), {}).get("min_vox_cm") is not None]
    if mv:
        print(
            f"  TabletopGrasp straight reference clearance to the voxels (cm): median {np.median(mv):.2f}, min {min(mv):.2f}, max {max(mv):.2f}"
        )

    print("== 3. success per task (of 30)")
    for lab, col in LIMITS:
        print(f"  -- {lab}")
        for t in TASKS:
            parts = [
                f"{arm} {sum(bool(rows[arm].get((t, e), {}).get(col)) for e in range(30) if (t, e) in rows[arm])}"
                for arm in ARMS
                if rows[arm]
            ]
            print(f"  {SHORT[t]:14s}: " + ", ".join(parts))
        tot = [
            f"{arm} {sum(bool(r.get(col)) for r in rows[arm].values())}/{len(rows[arm])}" for arm in ARMS if rows[arm]
        ]
        print("  all four      : " + ", ".join(tot))
        out[f"success {lab}"] = {
            arm: {t: sum(bool(rows[arm].get((t, e), {}).get(col)) for e in range(30)) for t in TASKS} for arm in ARMS
        }

    print("== 4. paired comparisons")
    rng = np.random.default_rng(0)
    for lab, col in LIMITS:
        for nm, a, b in (("MAIN UF vs AF", "AF", "UF"), ("U vs A", "A", "U"), ("AF vs A", "A", "AF"), ("RD vs A", "A", "RD"),
                         ("UF vs A (described)", "A", "UF")):  # fmt: skip
            if not (rows[a] and rows[b]):
                continue
            o = SE.paired(rows[a], rows[b], eps, col, rng)
            print(f"  {nm:20s} {lab:8s} all four: {SE.fmt_pair(o)}")
            out[f"{nm} {lab} all"] = o
            o = SE.paired(rows[a], rows[b], [x for x in eps if x[0] == ta], col, rng)
            print(f"  {nm:20s} {lab:8s} TabletopGrasp: {SE.fmt_pair(o)}")
            out[f"{nm} {lab} TabletopGrasp"] = o

    print("== 5. timing (s, successful episodes, 45 s)")
    for arm in ARMS:
        if not rows[arm]:
            continue
        parts = []
        for t in TASKS:
            v = [
                r["t_success"]
                for (tt, _), r in rows[arm].items()
                if tt == t and r.get("success_45") and r.get("t_success") is not None
            ]
            parts.append(f"{SHORT[t]} {SE.med(v):.2f} (n {len(v)})")
        print(f"  {arm:3s} success time median: " + "; ".join(parts))
    for arm in ("AF", "UF"):
        w = defaultdict(list)
        for r in rows[arm].values():
            for s in r.get("stages", []):
                if s.get("settle"):
                    w[s["stage"]].append((s["settle"]["wait_s"], s["settle"]["settled"]))
        for st_, v in w.items():
            print(
                f"  {arm} {st_} settle wait median {np.median([x[0] for x in v]):.2f} s, settled {sum(x[1] for x in v)} / {len(v)}"
            )

    if g.range and g.range.exists():
        print("== 6. the gate (scmp_range.py)")
        rg = json.load(open(g.range))["sets"]
        for arm, recs in rg.items():
            for t in TASKS:
                rr = [x for x in recs if x.get("task") == t and x.get("kept", True)]
                if not rr:
                    continue
                inr = np.mean([bool(x.get("in_range")) for x in rr])
                err = SE.med([x.get("err_cm") for x in rr])
                print(
                    f"  {arm:3s} {SHORT[t]:14s}: in range {100 * inr:.1f} % of {len(rr)} reaches; D error at the label median {err:.3f} cm"
                )
    if g.json:
        g.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
