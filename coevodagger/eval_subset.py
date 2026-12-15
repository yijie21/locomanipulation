"""Blind Branch A evaluation, with an offline shard merge."""
import argparse
import json
from pathlib import Path
import random

import numpy as np

from .manifest import build_subset_eval_jobs, job_key, load_paired_records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime-ckpt", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--shard-idx", type=int)
    p.add_argument("--num-shards", type=int, default=5)
    p.add_argument("--extra-ood-seeds", type=int, nargs="+", default=())
    p.add_argument("--merge", action="store_true")
    args = p.parse_args()
    if args.num_shards < 1 or (not args.merge and
            (not args.runtime_ckpt or args.shard_idx is None or not 0 <= args.shard_idx < args.num_shards)):
        p.error("provide a runtime checkpoint and valid shard index, or --merge")
    jobs = build_subset_eval_jobs(tuple(args.extra_ood_seeds))
    shards = args.out_dir / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    rows = {}
    runtimes = set()
    for i in range(args.num_shards) if args.merge else [args.shard_idx]:
        path = shards / f"shard_{i:02d}.jsonl"
        assigned = {job_key(j): j for j in jobs[i::args.num_shards]}
        if args.merge or path.exists():
            records = load_paired_records(path, task_set=None)
            for key, row in records.items():
                runtimes.add(row["runtime_ckpt"])
                assert all(row[k] == v for k, v in assigned[key].items()), key
            if args.merge:
                assert records.keys() == assigned.keys(), path
            rows.update(records)
    if args.runtime_ckpt:
        runtimes.add(str(args.runtime_ckpt.resolve()))
    assert len(runtimes) == 1, runtimes
    if args.merge:
        assert len(rows) == len(jobs)
        dest = args.out_dir / "all_eval_results.jsonl"
        dest.write_text("".join(json.dumps(rows[job_key(j)]) + "\n" for j in jobs))
        print(dest, len(rows))
        return

    if rows.keys() == assigned.keys():
        return

    import torch
    from . import runtime_bridge as ref

    class BlindEnv(ref.LocoMan36TasksEnv):
        def reset(self, **kwargs):
            obs = super().reset(**kwargs)
            self.judge = ref.OfficialJudge(self)
            self.legacy = None
            return obs

        def step(self, action, render_obs=True):
            obs, info, done, reason = super().step(action, render_obs=render_obs)
            self.judge.update(self)
            if done and self.legacy is None:
                self.legacy = reason
            stop = (self.legacy is not None and self.judge.stop is not None) or reason == "fall_down"
            return obs, info, stop, reason

    manifold = ref.build_or_load_sonic_manifold(ref.MVP / "checkpoints/sonic_manifold_basis.npz")
    policy = ref.Gr00tPolicy(embodiment_tag=ref.EmbodimentTag.UNITREE_G1_SONIC,
                             model_path=str(args.runtime_ckpt), device="cuda:0")
    steerer = ref.Gr00tFlowSteerer(policy, manifold=manifold)
    for key, job in assigned.items():
        if key in rows:
            continue
        env = BlindEnv(task_id=job["task_id"], scene_idx=job["scene_idx"], split="eval_official", render_dual=False)
        random.seed(job["policy_seed"])
        np.random.seed(job["policy_seed"])
        torch.manual_seed(job["policy_seed"])
        ref.runner36.run_single_episode_36(
            env=env, steerer=steerer, manifold=manifold, mode="baseline", critic=None, agent=None,
            stance_offset=None if job["suite"] == "nominal" else tuple(job["stance_offset"]),
            pert_seed=job["pert_seed"])
        rows[key] = dict(**job, runtime_ckpt=str(args.runtime_ckpt.resolve()), **env.judge.summary(),
                         fall_official=env.judge.stop == "robot_fell",
                         legacy_success=env.legacy == "success", legacy_outcome=env.legacy)
        env.close()
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
        tmp.replace(path)
        print(key, rows[key]["official_stop"], flush=True)
    ref.locoman_36tasks_env._cleanup_cached_renderers_36()


if __name__ == "__main__":
    main()
