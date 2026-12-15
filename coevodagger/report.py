"""Branch A paired official scores. Extra perturbation seeds are outside the core comparison."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from coevodagger.manifest import (ALL_SUBSET_TASKS, TARGET_TASKS, RETENTION_TASKS,
                                  build_subset_eval_jobs, job_key, load_paired_records)

BASELINES = {
    "70k": ROOT / "baselines/locoman_70k_eval_official_1080.jsonl",
    "Step 3": ROOT / "baselines/locoman_70k_step3_full36_eval_1080.jsonl",
    "Step 4 R2": ROOT / "baselines/locoman_70k_step4_r2_eval_1080.jsonl",
    "Step 4C": ROOT / "baselines/locoman_70k_step4c_clean_eval_1080.jsonl",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-md", type=Path, required=True)
    args = p.parse_args()
    paths = BASELINES.copy()
    for spec in args.candidate:
        label, path = spec.split("=", 1)
        assert label and label not in paths
        paths[label] = Path(path)

    jobs = build_subset_eval_jobs()
    runs = {}
    for label, path in paths.items():
        rows = load_paired_records(path)
        paired = []
        for job in jobs:
            row = rows[job_key(job)]
            assert all(row[k] == job[k] for k in ("job_id", "policy_seed", "stance_offset")), (label, job)
            paired.append((row["official_success"], row["fall_official"]))
        runs[label] = np.array(paired, dtype=int)

    lines = ["# CoEvoDAgger · Branch A", "",
             "360 paired episodes. ID uses nominal scenes 00–09. Nominal uses 00–19. "
             "OOD perturbs scenes 00–09. Full combines Nominal and OOD.",
             "Changes are official success differences from 70k in percentage points. "
             "Intervals use 10,000 paired episode bootstrap draws with seed 20261214.", ""]
    summary = {"episodes": len(jobs), "groups": {}}
    tid = np.array([j["task_id"] for j in jobs])
    nominal = np.array([j["suite"] == "nominal" for j in jobs])
    slices = {"ID": nominal & [j["scene_idx"] < 10 for j in jobs], "OOD": ~nominal,
              "Nominal": nominal, "Full": np.ones(len(jobs), bool)}
    for name, tasks in [("Target", TARGET_TASKS), ("Retention", RETENTION_TASKS),
                        *((t, (t,)) for t in ALL_SUBSET_TASKS)]:
        lines.extend([f"## {name}", "", "| Split | Policy | Success | SR % | Δ pp | 95% CI | W/L | Fall % |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        group = summary["groups"][name] = {}
        for split, mask in slices.items():
            idx = np.isin(tid, tasks) & mask
            n = int(idx.sum())
            results = group[split] = {}
            for label, run in runs.items():
                success, fall = run[idx].T
                diff = success - runs["70k"][idx, 0]
                losses, ties, wins = np.bincount(diff + 1, minlength=3).tolist()
                rng = np.random.default_rng(20261214)
                counts = rng.multinomial(n, np.array([losses, ties, wins]) / n, size=10000)
                lo, hi = np.percentile(100 * (counts[:, 2] - counts[:, 0]) / n, [2.5, 97.5]).round(2).tolist()
                sr, fr, delta = (round(float(v.mean()) * 100, 2) for v in (success, fall, diff))
                results[label] = dict(n=n, successes=int(success.sum()), sr_pct=sr, fall_pct=fr,
                                      delta_pp=delta, ci95_pp=[lo, hi], wins=wins, losses=losses)
                lines.append(f"| {split} | {label} | {success.sum()}/{n} | {sr:.2f} | {delta:+.2f} "
                             f"| [{lo:+.2f}, {hi:+.2f}] | {wins}/{losses} | {fr:.2f} |")
        lines.append("")
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    args.out_md.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
