"""targeted_stancepick_20261130: pick each scene's stance from the dev sweep of the DIRECT command only (read only).

  python3 sp_select.py <sweep dir> <out json>

Presses (PianoPress, ButtonPress): the smallest median 3-D fingertip miss at the end of the entry (stage tip_miss_cm), over
the 30 dev episodes. ShelfPick: the most successes at 45 s, ties by the smaller median palm miss (palm_cm). Within 0.05 cm
(presses) or equal (shelf), the stance nearer the current one wins (smaller |d stand| + |d side|).
"""
import glob, json, re, statistics, sys
from pathlib import Path
import numpy as np
SW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
BASE = {"PianoPress": (0.28, -0.05), "ButtonPress": (0.30, -0.20), "ShelfPick": (0.30, -0.20)}
table, choice = {}, {}


def fmt(x):
    return '-' if x is None else f'{x:.2f}'


for task in BASE:
    rows = []
    for d in sorted(glob.glob(str(SW / f"{task}_s*_o*"))):
        m = re.search(r"_s(-?[\d.]+)_o(-?[\d.]+)$", d)
        st, so = float(m.group(1)), float(m.group(2))
        f = Path(d) / f"{task}_A.jsonl"
        if not f.exists():
            continue
        R = [json.loads(l) for l in open(f)]
        ok = sum(bool(r.get("success_45")) for r in R)
        tip = [float(np.linalg.norm(s["tip_miss_cm"])) for r in R for s in r.get("stages", []) if s["stage"] == "entry" and s.get("tip_miss_cm") is not None]
        palm = [r["palm_cm"] for r in R if r.get("palm_cm") is not None]
        dist = abs(st - BASE[task][0]) + abs(so - BASE[task][1])
        rows.append(dict(stand=st, side=so, n=len(R), ok45=ok, tip_med=statistics.median(tip) if tip else None,
                         palm_med=statistics.median(palm) if palm else None, fell=sum(r.get("fell") is not None for r in R), dist=dist))
    table[task] = rows
    if task == "ShelfPick":
        key = lambda r: (-r["ok45"], r["palm_med"] if r["palm_med"] is not None else 1e9, r["dist"])  # noqa: E731
        best = sorted(rows, key=key)[0]
    else:
        good = [r for r in rows if r["tip_med"] is not None]
        m0 = min(r["tip_med"] for r in good)
        best = sorted([r for r in good if r["tip_med"] <= m0 + 0.05], key=lambda r: (r["dist"], r["tip_med"]))[0]
    choice[task] = dict(stand=best["stand"], side=best["side"])
    print(f"== {task} (current {BASE[task]})")
    for r in sorted(rows, key=lambda r: (r["stand"], r["side"])):
        mark = " <- chosen" if (r["stand"], r["side"]) == (best["stand"], best["side"]) else ""
        print(f"  stand {r['stand']:.2f} side {r['side']:+.2f}: A 45 s {r['ok45']:2d}/{r['n']}, fingertip miss median "
              f"{fmt(r['tip_med'])} cm, palm median "
              f"{fmt(r['palm_med'])} cm, fell {r['fell']}{mark}")
OUT.write_text(json.dumps(dict(choice=choice, table=table), indent=1))
print(json.dumps(choice))
