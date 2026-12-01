"""selfmodel_rotcorr_20261201's evaluation (registered with the pre-registration; reads rows only).

  rc_eval.py tg <run dir> <task> <old dir>      targeted cell: <run dir>/<task>_{A,RDT,RDTQ}.jsonl (any present)
  rc_eval.py simple <run dir> <old rows dir>     SIMPLE: <run dir>/rows/{AF1,UF1,UQF1}_<task>.jsonl

Pairs are by (level, index) inside the run. Success: 45 s (success_45); SIMPLE also the official limit (success_official).
Exact McNemar: two-sided binomial test on the discordant pairs. Mechanism lines: the stage's attitude error to the goal
(err_deg, deg), the object moved during the stage (obj_cm > 1 / > 5 cm), the command's attitude change (cmd_dev_deg).
Reproduction: each arm that also ran before (<old dir>, same file names) -- episodes whose success differs, and whose
entry err_cm differs.
"""

import json
import os
import sys

import numpy as np
from scipy.stats import binomtest


def rows(p):
    return {(str(r["level"]), int(r["index"])): r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def mcn(a, b, key):
    ks = sorted(set(a) & set(b))
    x = sum(bool(a[k].get(key)) and not b[k].get(key) for k in ks)
    y = sum(bool(b[k].get(key)) and not a[k].get(key) for k in ks)
    p = binomtest(x, x + y, 0.5).pvalue if x + y else 1.0
    return f"{x}:{y} (diff {x - y:+d}, p {p:.4g}, n {len(ks)})"


def stage_stats(R):
    out = {}
    for r in R.values():
        for s in r.get("stages") or []:
            d = out.setdefault(s["stage"], dict(deg=[], cm=[], obj=[], dev=[]))
            d["deg"].append(s.get("err_deg") if s.get("err_deg") is not None else np.nan)
            d["cm"].append(s.get("err_cm") if s.get("err_cm") is not None else np.nan)
            d["obj"].append(s.get("obj_cm") or 0.0)
            c = s.get("correct") or {}
            d["dev"].append(c.get("cmd_dev_deg") if c.get("cmd_dev_deg") is not None else np.nan)
    return {k: "palm %.2f cm, att %.2f deg, moved>1cm %d, >5cm %d, cmd dev %s" % (
        np.nanmedian(v["cm"]), np.nanmedian(v["deg"]), int((np.array(v["obj"]) > 1).sum()), int((np.array(v["obj"]) > 5).sum()),
        "-" if np.all(np.isnan(v["dev"])) else "%.1f deg" % np.nanmedian(v["dev"])) for k, v in out.items()}


def repro(new, old):
    if old is None:
        return "no earlier rows"
    ks = sorted(set(new) & set(old))
    ds = sum(bool(new[k].get("success_45")) != bool(old[k].get("success_45")) for k in ks)

    def ent(r):
        return [s.get("err_cm") for s in r.get("stages") or []]

    de = sum(ent(new[k]) != ent(old[k]) for k in ks)
    return f"vs earlier rows: {len(ks)} common, success differs {ds}, stage errors differ {de}"


def press_stats(R):
    dep, frac, wrong = [], [], 0
    for r in R.values():
        e = next((s for s in r["stages"] if s["stage"] == "entry"), None)
        if e and e.get("tip_depth_cm") is not None:
            dep.append(e["tip_depth_cm"])
        pr = r.get("press") or {}
        if pr.get("frac"):
            frac.append(pr["frac"][pr["target"]])
        wrong += pr.get("wrong") is not None
    return "entry tip depth med %.2f cm, target key frac med %s, wrong presses %d" % (
        np.median(dep) if dep else np.nan, "%.2f" % np.median(frac) if frac else "-", wrong)


def tg(run, task, old):
    arms = [a for a in ("A", "RDT", "RDTQ") if os.path.exists(f"{run}/{task}_{a}.jsonl")]
    R = {a: rows(f"{run}/{task}_{a}.jsonl") for a in arms}
    print(f"== {task} ({run})")
    for a in arms:
        print(f"  {a}: success {sum(bool(r.get('success_45')) for r in R[a].values())}/{len(R[a])}; {repro(R[a], rows(f'{old}/{task}_{a}.jsonl'))}")
        for st, line in stage_stats(R[a]).items():
            print(f"     {st}: {line}")
        if task in ("PianoPress", "ButtonPress"):
            print(f"     {press_stats(R[a])}")
    for x, y in (("RDTQ", "RDT"), ("RDTQ", "A"), ("RDT", "A")):
        if x in R and y in R:
            print(f"  {x} vs {y}: {x} only : {y} only = {mcn(R[x], R[y], 'success_45')}")


def simple(run, old):
    tasks = ("XMovePickTeleop", "XMoveBendPickTeleop", "BendPickMP", "TabletopGraspMP")
    tot = {}
    for t in tasks:
        R = {a: rows(f"{run}/rows/{a}_{t}.jsonl") for a in ("AF1", "UF1", "UQF1")}
        R = {a: v for a, v in R.items() if v}
        if not R:
            continue
        print(f"== {t}")
        for a, v in R.items():
            tot.setdefault(a, {}).update({(t,) + k: r for k, r in v.items()})
            print(f"  {a}: 45 s {sum(bool(r.get('success_45')) for r in v.values())}/{len(v)}, official "
                  f"{sum(bool(r.get('success_official')) for r in v.values())}; {repro(v, rows(f'{old}/{a}_{t}.jsonl'))}")
            for st, line in stage_stats(v).items():
                print(f"     {st}: {line}")
        for x, y in (("UQF1", "UF1"), ("UQF1", "AF1"), ("UF1", "AF1")):
            if x in R and y in R:
                print(f"  {x} vs {y} (45 s): {mcn(R[x], R[y], 'success_45')}")
    print("== all tasks")
    for a, v in tot.items():
        print(f"  {a}: 45 s {sum(bool(r.get('success_45')) for r in v.values())}/{len(v)}, official {sum(bool(r.get('success_official')) for r in v.values())}")
    for x, y in (("UQF1", "UF1"), ("UQF1", "AF1"), ("UF1", "AF1")):
        if x in tot and y in tot:
            print(f"  {x} vs {y}: 45 s {mcn(tot[x], tot[y], 'success_45')}; official {mcn(tot[x], tot[y], 'success_official')}")


if __name__ == "__main__":
    if sys.argv[1] == "tg":
        tg(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        simple(sys.argv[2], sys.argv[3])
