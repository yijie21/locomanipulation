"""selfmodel_sonic_noisefloor_20261130: the landing spread of the first reach under tiny differences (read only).

  python3 nf_eval.py <run dir>

For every controller, perturbation (J: 1 mm goal jitter; D: 0-0.18 s longer at rest), task and episode: the ten landings of
the first reach after its settle, as the stage record's miss (cm, landing minus the goal the run used). The spread of an
episode is the RMS distance of its landings to their mean (3-D); also its largest axis std and the mean miss |e|. Medians
over episodes per controller, perturbation and task, then the entry's verdict on SONIC's floor.
"""

import glob
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1])
land = defaultdict(list)  # (ctl, pert, task, level, index) -> miss vectors
bad = defaultdict(int)
for f in sorted(glob.glob(str(RUN / "rows" / "*.jsonl"))):
    m = re.match(r"(sonic|scalebfm)_([JD])(\d)_(\w+)\.jsonl", Path(f).name)
    ctl, p, k, task = m.group(1), m.group(2), int(m.group(3)), m.group(4)
    for line in open(f):
        r = json.loads(line)
        st = next((s for s in r.get("stages", []) if s["stage"] == "pregrasp"), None)
        if st is None or r.get("fell") is not None or st.get("miss") is None:
            bad[(ctl, p, task)] += 1
            continue
        land[(ctl, p, task, r["level"], int(r["index"]))].append(np.asarray(st["miss"], float))

res = defaultdict(list)
for (ctl, p, task, lv, ix), v in land.items():
    if len(v) < 8:
        continue
    V = np.array(v)
    c = V - V.mean(0)
    res[(ctl, p, task)].append(dict(rms=float(np.sqrt((c ** 2).sum(1).mean())), axis=float(c.std(0).max()),
                                    mean_miss=float(np.linalg.norm(V.mean(0))), n=len(v)))


def med(x):
    return round(statistics.median(x), 3) if x else None


summary = {}
for ctl in ("sonic", "scalebfm"):
    for p in ("J", "D"):
        allv = []
        for task in ("BendPickMP", "XMovePickTeleop"):
            e = res.get((ctl, p, task), [])
            allv += e
            print(f"{ctl:8s} {p} {task:15s} episodes {len(e):2d} (dropped rows {bad.get((ctl, p, task), 0)}): spread RMS median "
                  f"{med([x['rms'] for x in e])} cm [max {max((x['rms'] for x in e), default=None)}], largest-axis std median "
                  f"{med([x['axis'] for x in e])} cm, mean miss median {med([x['mean_miss'] for x in e])} cm")
        summary[(ctl, p)] = med([x["rms"] for x in allv])
        print(f"{ctl:8s} {p} both tasks     episodes {len(allv):2d}: spread RMS median {summary[(ctl, p)]} cm")

s = summary.get(("sonic", "D"))
print(f"\nSONIC floor (D, micro-state, both tasks, median spread): {s} cm; J: {summary.get(('sonic', 'J'))} cm; "
      f"ScaleBFM D {summary.get(('scalebfm', 'D'))}, J {summary.get(('scalebfm', 'J'))} cm")
if s is not None:
    v = ("small (<= 1.0 cm): D_S's error is mostly the model / data" if s <= 1.0 else
         "large (>= 2.5 cm): SONIC itself lands this far apart" if s >= 2.5 else "mixed (1.0-2.5 cm)")
    print(f"-> {v}")
