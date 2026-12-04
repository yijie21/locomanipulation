"""Aggregate and summarize ScaleBFM Direct (A) vs SelfAim (D2x: RDTX / RDTXQ) results
across PegBox, BreakerToggle, and JengaPush (both In-Place Stance and Walk-In).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

LEVEL_LABELS = {
    "PegBox": {"0": "L0 Ø60mm (+20.5mm)", "1": "L1 Ø50mm (+15.5mm)", "2": "L2 Ø40mm (+10.5mm)"},
    "BreakerToggle": {"0": "L0 pitch 4.4cm", "1": "L1 pitch 3.6cm", "2": "L2 pitch 3.0cm"},
    "JengaPush": {"0": "L0 50x36mm (ctr)", "1": "L1 45x32mm (any)", "2": "L2 40x28mm (any)"},
}


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def summarize_arm(task: str, rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return dict(n=0)
    ok = sum(1 for r in rows if r.get("success_end"))
    fell = sum(1 for r in rows if r.get("fell") is not None)
    pre_lats, ent_lats, ent_deps, palms, degs = [], [], [], [], []
    wrong = 0
    jenga_push_ok = 0
    jenga_intact = 0
    jenga_no_collapse = 0
    for r in rows:
        st = {s["stage"]: s for s in r.get("stages", [])}
        if "pregrasp" in st and st["pregrasp"].get("tip_lat_cm") is not None:
            pre_lats.append(st["pregrasp"]["tip_lat_cm"])
        if "entry" in st and st["entry"].get("tip_lat_cm") is not None:
            ent_lats.append(st["entry"]["tip_lat_cm"])
        if "entry" in st and st["entry"].get("tip_depth_cm") is not None:
            ent_deps.append(st["entry"]["tip_depth_cm"])
        if r.get("palm_cm") is not None:
            palms.append(r["palm_cm"])
        if r.get("palm_deg") is not None:
            degs.append(r["palm_deg"])
        if r.get("press") and r["press"].get("wrong") is not None:
            wrong += 1
        if r.get("jenga"):
            j = r["jenga"]
            if j["max_push_cm"] >= 3.5:
                jenga_push_ok += 1
            if j["tower_intact"]:
                jenga_intact += 1
            if j["worst_other_dz_cm"] < 1.5:
                jenga_no_collapse += 1

    med = lambda xs: round(float(np.median(xs)), 2) if xs else None
    by_lv = defaultdict(list)
    for r in rows:
        by_lv[str(r["level"])].append(bool(r.get("success_end")))
    lv_stats = {lv: (sum(vs), len(vs)) for lv, vs in sorted(by_lv.items())}
    return dict(
        n=n, ok=ok, pct=round(100.0 * ok / n, 1), fell=fell, wrong=wrong,
        pre_lat_med=med(pre_lats), ent_lat_med=med(ent_lats), ent_dep_med=med(ent_deps),
        palm_med=med(palms), deg_med=med(degs),
        lv=lv_stats,
        jenga_push_ok=jenga_push_ok, jenga_intact=jenga_intact, jenga_no_collapse=jenga_no_collapse,
    )


def main() -> None:
    root = Path(sys.argv[1])
    for mode in ("stance", "walk"):
        mdir = root / mode
        if not mdir.exists():
            continue
        print(f"\n==================== {mode.upper()} ====================")
        for task, arms in (
            ("PegBox", ("A", "RDTX", "RDTXQ")),
            ("BreakerToggle", ("A", "RDTX")),
            ("JengaPush", ("A", "RDTX")),
        ):
            print(f"\n--- {task} ({mode}) ---")
            for arm in arms:
                rows = load_rows(mdir / f"{task}_{arm}.jsonl")
                s = summarize_arm(task, rows)
                if s["n"] == 0:
                    print(f"  {arm:6s}: MISSING")
                    continue
                extra = f"wrong={s['wrong']}"
                if task == "JengaPush":
                    extra = f"push>=3.5={s['jenga_push_ok']}/{s['n']} intact={s['jenga_intact']}/{s['n']} no_fall_tower={s['jenga_no_collapse']}/{s['n']}"
                print(
                    f"  {arm:6s}: {s['ok']:2d}/{s['n']:2d} ({s['pct']:5.1f}%) | fell={s['fell']} {extra} | "
                    f"med pre_lat={s['pre_lat_med']}cm ent_lat={s['ent_lat_med']}cm palm={s['palm_med']}cm rot={s['deg_med']}deg"
                )
                lv_str = "  ".join(
                    f"{LEVEL_LABELS[task].get(lv, lv)}: {ok}/{tot} ({100*ok/tot:.0f}%)"
                    for lv, (ok, tot) in s["lv"].items()
                )
                print(f"          {lv_str}")


if __name__ == "__main__":
    main()
