"""selfbench_20261127: the registered evaluation of a SelfBench comparison (read-only).

    python3 sb_eval.py <rows dir> <arm A> <arm B> [--json F]       e.g. sb_eval.py bench_test/rows A RD2

Per arm: success (the target 5 cm over its rest within 45 s) per band and in all, the palm's distance to the grasp at the
entry's end (median, cm), falls, episodes without a grasp. Paired, B against A: episodes B only / A only, the exact
two-sided McNemar test on them (binomial, p = 0.5), the difference with a 95 % interval from 4000 resamples of the
episodes (seed 0). Every episode is its own layout here (a room, a surface, objects and a start of its own).
"""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import numpy as np

BANDS = {"0": "low", "1": "midlow", "2": "midhigh"}


def rows(d: Path, arm: str) -> dict:
    out = {}
    for line in open(d / f"{arm}.jsonl"):
        r = json.loads(line)
        out[(r["level"], int(r["index"]))] = r
    return out


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", type=Path)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", type=Path, default=None)
    g = ap.parse_args()
    R = {arm: rows(g.rows, arm) for arm in (g.a, g.b)}
    keys = sorted(set(R[g.a]) | set(R[g.b]))
    out: dict = dict(n=len(keys), arms={})
    print(f"== episodes: {len(keys)}; {g.a} rows {len(R[g.a])}, {g.b} rows {len(R[g.b])}")
    for arm in (g.a, g.b):
        X = R[arm]
        by = defaultdict(list)
        for k, r in X.items():
            by[k[0]].append(r)
        cell = {}
        for lv in sorted(by):
            rs = by[lv]
            palm = [r["palm_cm"] for r in rs if r.get("palm_cm") is not None]
            cell[BANDS.get(lv, lv)] = dict(success=sum(bool(r["success_45"]) for r in rs), n=len(rs),
                                           palm_cm=round(st.median(palm), 2) if palm else None)  # fmt: skip
        palm = [r["palm_cm"] for r in X.values() if r.get("palm_cm") is not None]
        tot = dict(success=sum(bool(r["success_45"]) for r in X.values()), n=len(X), palm_cm=round(st.median(palm), 2) if palm else None,
                   fell=sum(r.get("fell") is not None for r in X.values()), no_grasp=sum(r.get("why") == "no grasp" for r in X.values()))  # fmt: skip
        out["arms"][arm] = dict(bands=cell, all=tot)
        print(f"  {arm:5s} all {tot['success']}/{tot['n']} ({100 * tot['success'] / max(1, tot['n']):.1f} %), palm median {tot['palm_cm']} cm, "
              f"fell {tot['fell']}, no grasp {tot['no_grasp']} | " + "; ".join(f"{b} {c['success']}/{c['n']} palm {c['palm_cm']}" for b, c in cell.items()))  # fmt: skip
    both = [k for k in keys if k in R[g.a] and k in R[g.b]]
    for lv in [None] + sorted({k[0] for k in both}):
        kk = [k for k in both if lv is None or k[0] == lv]
        sa = np.array([bool(R[g.a][k]["success_45"]) for k in kk])
        sb = np.array([bool(R[g.b][k]["success_45"]) for k in kk])
        b_only, a_only = int((sb & ~sa).sum()), int((sa & ~sb).sum())
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(kk), size=(4000, len(kk)))
        diff = (sb[idx].astype(int) - sa[idx].astype(int)).sum(1)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        name = "all" if lv is None else BANDS.get(lv, lv)
        p = mcnemar(b_only, a_only)
        out.setdefault("paired", {})[name] = dict(b_minus_a=int(sb.sum() - sa.sum()), b_only=b_only, a_only=a_only, p=p,
                                                  ci=[float(lo), float(hi)])  # fmt: skip
        print(f"  paired {g.b} vs {g.a} [{name}]: {int(sb.sum())} vs {int(sa.sum())} of {len(kk)}, difference {int(sb.sum() - sa.sum()):+d} "
              f"[{lo:+.0f}, {hi:+.0f}]; {g.b} only {b_only}, {g.a} only {a_only}, exact McNemar p {p:.4g}")  # fmt: skip
    if g.json:
        g.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
