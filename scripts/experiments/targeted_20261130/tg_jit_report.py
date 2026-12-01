"""targeted_20261130 stance-with-jitter dev: python3 tg_jit_report.py <run dir (jit_scalebfm | jit_sonic)> -> per task / group: success A / RD / RDT, tip lateral / depth or palm error, wrong presses, falls, distinct outcomes (palm_cm, t_success) of A per group, in range and label error."""
import glob
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[3] / "outputs/targeted_20261130" / sys.argv[1]


def grp(task, r):
    if task == "ButtonPress":
        return f"diam {(2, 3, 5)[int(r['level'])]}"
    if task == "PianoPress":
        return f"scale {(1.5, 2.0)[int(r['level'])]}"
    return f"L{r['level']} {'tight' if r['index'] < 5 else 'loose'}"


for task in ("PianoPress", "ButtonPress", "ShelfPick"):
    rows = {a: [json.loads(line) for line in open(D / task / f"{task}_{a}.jsonl")] for a in ("A", "RD", "RDT")}
    print("==", task, {a: sum(r["success_end"] for r in v) for a, v in rows.items()}, "of", len(rows["A"]))
    for g in sorted({grp(task, r) for r in rows["A"]}):
        cells = []
        for a, R in rows.items():
            S = [r for r in R if grp(task, r) == g]
            en = [next((s for s in r["stages"] if s["stage"] == "entry"), {}) for r in S]
            t = f"{a} {sum(r['success_end'] for r in S)}/{len(S)}"
            if task != "ShelfPick":
                t += f" lat {np.median([x['tip_lat_cm'] for x in en]):.1f} dep {np.median([x['tip_depth_cm'] for x in en]):.1f} wr {sum(r['press']['wrong'] is not None for r in S)}"
            else:
                t += f" palm {np.median([r['palm_cm'] for r in S if r['palm_cm'] is not None]):.1f}"
            cells.append(t + f" fell {sum(r['fell'] is not None for r in S)}")
        SA = [r for r in rows["A"] if grp(task, r) == g]
        dist = len({(r["palm_cm"], r["t_success"]) for r in SA})
        print(f"  {g:14s} " + " | ".join(cells) + f" | distinct A outcomes {dist}/{len(SA)}")
    f = D / task / "range.json"
    if f.exists():
        rg = json.load(open(f))["sets"]["RD"]
        att, pos = [], []
        for fl in glob.glob(str(D / task / f"corr_{task}_RD/log/*.jsonl")):
            for line in open(fl):
                for s in json.loads(line)["stages_correct"]:
                    if s["stage"] == "entry" and "pred_att_deg" in s:
                        att.append(s["pred_att_deg"])
                        pos.append(s["pred_err_palm_cm"])
        print(f"   in range {sum(r['in_range'] for r in rg)}/{len(rg)}; label err {np.median([r['err_cm'] for r in rg]):.2f} cm; entry attitude err med/p90 {np.median(att):.1f}/{np.percentile(att, 90):.1f} deg, palm pos {np.median(pos):.2f} cm")
