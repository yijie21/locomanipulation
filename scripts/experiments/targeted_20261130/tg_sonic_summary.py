"""targeted_20261130 SONIC dev: per task and size / level, success A / RD / RDT / servo, tip errors (presses) or palm error (shelf), wrong presses, falls, wall s per episode."""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[3] / "outputs/targeted_20261130/sonic_dev"


def grp(task, r):
    if task == "ButtonPress":
        return f"diam {(2, 3, 5)[int(r['level'])]} cm"
    if task == "PianoPress":
        return f"scale {(1.5, 2.0)[int(r['level'])]}x"
    return f"level {r['level']} {'tight' if r['index'] < 5 else 'loose'}"


out = []
for task in ("PianoPress", "ButtonPress", "ShelfPick"):
    rows = {arm: [json.loads(line) for line in open(D / task / f"{task}_{arm}.jsonl")] for arm in ("A", "RD", "RDT", "servo")}
    groups = sorted({grp(task, r) for r in rows["A"]})
    out.append(f"== {task}  (n episodes per arm: " + ", ".join(f"{a} {len(v)}" for a, v in rows.items()) + ")")
    for g in groups:
        cells = []
        for arm, R in rows.items():
            S = [r for r in R if grp(task, r) == g]
            en = [next((s for s in r["stages"] if s["stage"] == "entry"), {}) for r in S]
            pm = [r["palm_cm"] for r in S if r["palm_cm"] is not None]
            txt = f"{arm} {sum(r['success_end'] for r in S)}/{len(S)}"
            if task != "ShelfPick":
                lat = [x["tip_lat_cm"] for x in en if "tip_lat_cm" in x]
                dep = [x["tip_depth_cm"] for x in en if "tip_depth_cm" in x]
                txt += f" lat {np.median(lat):.1f} dep {np.median(dep):.1f} wrong {sum(r['press']['wrong'] is not None for r in S)}"
            else:
                txt += f" palm {np.median(pm):.1f}"
            txt += f" fell {sum(r['fell'] is not None for r in S)}"
            cells.append(txt)
        out.append(f"  {g:16s} " + " | ".join(cells))
    out.append("  wall s/episode median: " + ", ".join(f"{a} {np.median([r['wall_s'] for r in v]):.0f}" for a, v in rows.items()))
    out.append("  totals: " + ", ".join(f"{a} {sum(r['success_end'] for r in v)}/{len(v)}" for a, v in rows.items()))
(D / "summary.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
