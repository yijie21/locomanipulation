"""Frozen Branch A tasks and original 13-shard job numbering."""
import hashlib
import json
from pathlib import Path

import numpy as np

TARGET_TASKS = (
    "Bimanual-Coordination/task3", "Long-Horizon-Execution/task3",
    "Long-Horizon-Execution/task6", "Lower-Body-Control/task2",
    "Postural-Adaptation/task1", "Postural-Adaptation/task5",
    "Upper-Body-Manipulation/task2", "Whole-Body-Coordination/task1",
)
RETENTION_TASKS = (
    "Bimanual-Coordination/task6", "Lower-Body-Control/task1",
    "Postural-Adaptation/task4", "Upper-Body-Manipulation/task3",
)
ALL_SUBSET_TASKS = TARGET_TASKS + RETENTION_TASKS
# First job of each contiguous 20 nominal + 10 perturbed block.
FIRST_JOB = dict(zip(ALL_SUBSET_TASKS, (405, 315, 885, 1005, 765, 675, 1050, 135, 255, 915, 465, 555), strict=True))


def seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16) % (2**31)


def job_key(row):
    return row["task_id"], row["scene_idx"], row["suite"]


def build_subset_eval_jobs(extra_ood_seeds: tuple[int, ...] = ()) -> list[dict]:
    assert len(set(extra_ood_seeds)) == len(extra_ood_seeds) and 0 not in extra_ood_seeds
    jobs = []
    extra_id = 1080
    for s in (0, *extra_ood_seeds):
        for tid, start in sorted(FIRST_JOB.items(), key=lambda pair: pair[1]):
            for i in range(20 if s else 0, 30):
                scene = i % 20
                suite = "nominal" if i < 20 else (f"pert_s{s}" if s else "perturbed")
                offset = (0., 0., 0.)
                if i >= 20:
                    rng = np.random.default_rng(20261209 + scene * 97 + s * 7919)
                    if s:
                        offset = rng.uniform(-.16, .10), rng.uniform(-.15, .15), rng.uniform(-17, 17)
                    else:
                        offset = rng.choice([-.15, -.12, .09, -.14]), rng.uniform(-.14, .14), rng.uniform(-16, 16)
                jobs.append(dict(task_id=tid, category=tid.split("/")[0], scene_idx=scene, suite=suite,
                                 job_id=extra_id if s else start + i,
                                 shard_idx=(start - 45) // 90 + 1, pert_seed=s,
                                 stance_offset=[round(float(x), 6) for x in offset],
                                 policy_seed=seed("eval_official_70k", tid, scene, suite, s),
                                 in_r0_r3_720=scene < 10 and not s))
                if s:
                    extra_id += 1
    return jobs


def load_paired_records(jsonl_path, task_set=ALL_SUBSET_TASKS):
    records = {}
    with Path(jsonl_path).open() as f:
        for row in map(json.loads, f):
            if task_set is None or row["task_id"] in task_set:
                key = job_key(row)
                assert key not in records, key
                records[key] = row
    return records
