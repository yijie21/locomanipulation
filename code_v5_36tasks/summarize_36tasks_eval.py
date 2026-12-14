from __future__ import annotations
import json, sys
from collections import defaultdict
from pathlib import Path

eval_dir = Path(sys.argv[1])
seen_keys = {}
for i in range(24):
    mf = eval_dir / ("shard_%d/metrics.json" % i)
    if mf.exists():
        for r in json.loads(mf.read_text()):
            k = (r["task_id"], int(r["scene_idx"]), str(r.get("suite", "")), int(r.get("pert_seed", 0)))
            seen_keys[k] = r
rows = list(seen_keys.values())

by_task = defaultdict(list)
by_cat = defaultdict(list)
for r in rows:
    by_task[r["task_id"]].append(r)
    by_cat[r["task_id"].split("/")[0]].append(r)

def calc(lst):
    n = len(lst)
    succ = sum(1 for x in lst if x["success"])
    falls = sum(1 for x in lst if x["outcome"] == "fall_down")
    id_l = [x for x in lst if x.get("suite") == "nominal"]
    ood_l = [x for x in lst if x.get("suite") == "perturbed"]
    id_s = sum(1 for x in id_l if x["success"])
    ood_s = sum(1 for x in ood_l if x["success"])
    return {
        "succ": succ,
        "total": n,
        "sr_pct": round(100.0 * succ / max(1, n), 2),
        "id_succ": id_s,
        "id_total": len(id_l),
        "id_sr_pct": round(100.0 * id_s / max(1, len(id_l)), 2),
        "ood_succ": ood_s,
        "ood_total": len(ood_l),
        "ood_sr_pct": round(100.0 * ood_s / max(1, len(ood_l)), 2),
        "falls": falls,
        "fall_rate_pct": round(100.0 * falls / max(1, n), 2),
    }

overall = calc(rows)
cats = {c: calc(v) for c, v in sorted(by_cat.items())}
tasks = {t: calc(v) for t, v in sorted(by_task.items())}
summary = {"overall": overall, "per_category": cats, "per_task": tasks}
out_p = eval_dir / "summary_36tasks.json"
out_p.write_text(json.dumps(summary, indent=2) + "\n")
print("=== %s (%d eps across %d tasks) ===" % (eval_dir.name, overall["total"], len(tasks)))
print("OVERALL: %.2f%% (%d/%d) | ID: %.2f%% | OOD: %.2f%% | Fall: %.2f%%" % (
    overall["sr_pct"], overall["succ"], overall["total"], overall["id_sr_pct"], overall["ood_sr_pct"], overall["fall_rate_pct"]
))
for c, d in cats.items():
    print("  %-26s: %6.2f%% (ID %5.1f%% | OOD %5.1f%% | Fall %4.1f%%)" % (
        c, d["sr_pct"], d["id_sr_pct"], d["ood_sr_pct"], d["fall_rate_pct"]
    ))
