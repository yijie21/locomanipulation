"""targeted_20261130: the dev numbers raw, per task and arm, per level (ShelfPick: row x tightness; ButtonPress: diameter).

    python3 tg_summary.py [dev/<tag>]  -> prints; also writes dev/<tag>/summary.txt
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
TAG = sys.argv[1] if len(sys.argv) > 1 else "main"
D = REPO / "outputs/targeted_20261130/dev" / TAG
lines = []


def out(s: str) -> None:
    print(s)
    lines.append(s)


def group(task: str, r: dict) -> str:
    if task == "ButtonPress":
        return f"diam {(2, 3, 5)[int(r['level'])]} cm"
    if task == "ShelfPick":
        return f"row {r['level']} {'tight' if r['index'] < 5 else 'loose'}"
    if task == "PianoPress":
        return f"scale {(1.5, 2.0)[int(r['level'])]}x"
    return "all"


for task in ("PianoPress", "ButtonPress", "ShelfPick"):
    for arm in ("A", "RD"):
        f = D / f"{task}_{arm}.jsonl"
        if not f.exists():
            continue
        R = [json.loads(line) for line in open(f)]
        out(f"== {task} {arm}: {len(R)} episodes, fell {sum(r['fell'] is not None for r in R)}")
        for g in sorted({group(task, r) for r in R}):
            S = [r for r in R if group(task, r) == g]
            e = [next((s for s in r["stages"] if s["stage"] == "entry"), {}) for r in S]
            tip = [x.get("tip_lat_cm") for x in e if x.get("tip_lat_cm") is not None]
            palm = [r["palm_cm"] for r in S if r.get("palm_cm") is not None]
            extra = ""
            dep = [x.get("tip_depth_cm") for x in e if x.get("tip_depth_cm") is not None]
            if task != "ShelfPick":
                wrong = sum(r["press"]["wrong"] is not None for r in S)
                extra = f" wrong-press {wrong}, target pressed {sum(r['press']['target'] in r['press']['pressed'] for r in S)}, tip lateral median {np.median(tip):.2f} cm, tip depth miss median {np.median(dep):.2f} cm (- = short of the commanded depth)"
            out(f"  {g:14s} n {len(S):2d}  success45 {sum(r['success_45'] for r in S):2d}  success16 {sum(r['success_official'] for r in S):2d}"
                f"  palm err median {np.median(palm) if palm else float('nan'):.2f} cm{extra}")
(D / "summary.txt").write_text("\n".join(lines) + "\n")
