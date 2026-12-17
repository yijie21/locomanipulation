"""Sharded evaluation. Use separate output directories per checkpoint, then summarize their parent."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from coevodagger.manifest import seed as det_seed
from .features import HORIZON, LiveFeedbackBuffer
from .model import attach_execution_feedback_adapter, load_ef_adapter, sample_actions_with_ef

MODES = ("fixed10", "fixed5", "fixed20", "fixed30", "fixed40", "pr_gate_r1", "learned_gate", "hybrid_gate")


def scene_jobs(manifest, tasks, count, split):
    """Keep the final fifth of unique recordings for train_raw evaluation."""
    for task in (tasks or sorted(manifest)):
        if split == "eval_official":
            if count > 20:
                raise ValueError("Only 20 official scenes per task")
            scenes = [(i, f"scene_{i:02}") for i in range(count)]
        else:
            unique = {}
            for i, entry in enumerate(manifest[task]):
                unique.setdefault(entry["rec_name"], i)
            names = sorted(unique, key=lambda name: det_seed("split", name))
            cut = len(names) * 4 // 5
            names = names[:cut] if split == "harvest" else names[cut:]
            scenes = [(unique[name], name) for name in names[:count]]
        for idx, name in scenes:
            yield task, idx, name


def trial_seed(task, name, pert_mode, replica_idx=0):
    return det_seed(task, name, pert_mode, "replica", replica_idx) if replica_idx else det_seed(task, name, pert_mode)


def policy_query(steerer, obs, ep_seed, tick, features=None, replica_idx=0):
    suffix = ("rep", replica_idx) if replica_idx else ()
    rng = torch.Generator().manual_seed(det_seed("abs_noise", ep_seed, tick, *suffix))
    noise = torch.randn(1, HORIZON, steerer.ah.action_dim, generator=rng, dtype=steerer.dtype)
    if features is None:
        chunks, _ = steerer.sample_flow_chunks(obs, init_noise=noise)
        return chunks[0], None
    batch = {k: torch.as_tensor(v, device=steerer.device)[None] for k, v in features.items()}
    return sample_actions_with_ef(steerer, obs, batch, noise)


def plan_metrics(previous, fresh, age):
    """Project fresh motion onto progress from the immediately preceding window."""
    n = min(10, age, HORIZON - age)
    start = previous[age-n:age, :64]
    planned = (previous[age:age+n, :64] - start).ravel()
    actual = (fresh[:n, :64] - start).ravel()
    dot = actual @ planned
    alpha = dot / max(planned @ planned, 1e-8)
    norm = np.linalg.norm(planned)
    cos_p = dot / max(np.linalg.norm(actual) * norm, 1e-8)
    hands = np.abs(previous[age:age+n, 64:] - fresh[:n, 64:]).mean()
    return dict(alpha=float(alpha), cos_p=float(cos_p), hand_diff=float(hands), step_norm=float(norm / np.sqrt(n)))


class Rollout:
    def __init__(self, env, judge):
        self.judge = judge
        self.buffer = LiveFeedbackBuffer()
        self.buffer.push_obs(env)
        self.bad_ticks = 0
        self.phys_fell = False

    def advance(self, env, action):
        env.step(action, render_obs=False)
        self.buffer.push_action(action)
        self.buffer.push_obs(env)
        d, p = env.mjData, env._pelvis_id
        bad = d.xpos[p, 2] < .40 or d.xmat[p, 8] < .25
        self.bad_ticks = self.bad_ticks + 1 if bad else 0
        self.phys_fell |= self.bad_ticks >= 25
        self.judge.update(env)


def evaluate(env, run, steerer, seed, mode, use_ef, tau):
    plan, age = None, 0
    latencies, alphas, pr_resets, step_norms = [], [], [], []
    while not run.judge.stop:
        obs = env.get_gr00t_obs()
        start = perf_counter()
        features = run.buffer.get_features(plan, age) if use_ef else None
        fresh, pred = policy_query(steerer, obs, seed, env.step_50hz, features)
        latencies.append((perf_counter() - start) * 1000)
        retain = False
        if plan is not None and age < HORIZON:
            m = plan_metrics(plan, fresh, age)
            alphas.append(m["alpha"])
            pr_reset = m["step_norm"] > .05 and m["alpha"] < .5
            pr_resets.append(pr_reset)
            step_norms.append(m["step_norm"])
            retain = (mode == "pr_gate_r1" and pr_reset) or (
                mode == "learned_gate" and pred > tau) or (
                mode == "hybrid_gate" and ((pr_reset and pred > -tau) or pred > tau))
        if not retain:
            plan, age = fresh, 0
        n = int(mode[5:]) if mode.startswith("fixed") else min(10, HORIZON - age)
        for action in plan[age:age+n]:
            run.advance(env, action)
            age += 1
            if run.judge.stop:
                break
    return dict(official_success=run.judge.stop == "success", official_stop=run.judge.stop,
                completed_steps=run.judge.completed_steps, phys_fell=run.phys_fell,
                policy_calls=len(latencies), mean_inf_ms=float(np.mean(latencies)),
                alpha_mean=float(np.mean(alphas)) if alphas else None,
                pr_reset_frac=float(np.mean(pr_resets)) if pr_resets else None,
                step_norm_mean=float(np.mean(step_norms)) if step_norms else None,
                reset_frac=float(np.mean(np.array(alphas) < .5)) if alphas else None)


def summarize(root):
    groups = defaultdict(dict)
    for path in sorted(root.rglob("eval_*.jsonl")):
        for row in map(json.loads, path.read_text().splitlines()):
            key = tuple(row[k] for k in ("task_id", "rec_name", "split", "pert_mode", "init_protocol", "seed"))
            policy = (row["exec_mode"], row["runtime_ckpt"], row["ef_adapter_dir"], row["tau"])
            if key in groups[policy]:
                raise ValueError(f"Duplicate trial {policy} {key}")
            groups[policy][key] = row
    if not groups:
        raise ValueError("No evaluation records")
    base = min(groups, key=lambda p: (p[0] != "fixed10", bool(p[2]), p[1]))
    keys = sorted(groups[base])
    tasks = np.array([k[0] for k in keys])
    rng = np.random.default_rng(0)
    for policy, rows in groups.items():
        if rows.keys() != groups[base].keys():
            raise ValueError(f"Unpaired trials for {policy}")
        print(policy, "reference" if policy == base else "vs", base, "n", len(keys))
        for metric in ("official_success", "phys_fell"):
            values = np.array([int(rows[k][metric]) for k in keys])
            diff = values - [int(groups[base][k][metric]) for k in keys]
            rates = {t: values[tasks == t].mean().item() for t in sorted(set(tasks.tolist()))}
            deltas = [diff[tasks == t].mean() for t in rates]
            samples = [rng.choice(diff, (100, len(diff))).mean(1) for _ in range(50)]
            worst = min(deltas) if metric == "official_success" else max(deltas)
            print(metric, rates, "mean", values.mean(), "delta", diff.mean(), "worst-task delta", worst,
                  "paired 95% CI", np.quantile(samples, [.025, .975]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime-ckpt")
    p.add_argument("--ef-adapter-dir")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--split", choices=("train_raw", "eval_official"), default="eval_official")
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--num-scenes", type=int, default=20)
    p.add_argument("--pert-mode", choices=("nom", "pert_seed0", "pert_seed2", "extra_ood"), default="nom")
    p.add_argument("--exec-mode", choices=MODES, default="fixed10")
    p.add_argument("--init-protocol", choices=("standard30", "official_cal40"), default="standard30")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--replica-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--tau", type=float, default=0.)
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    if a.replica_idx < 0:
        p.error("--replica-idx must be nonnegative")
    if a.summarize:
        return summarize(a.out_dir)
    if not a.runtime_ckpt or not 0 <= a.shard_idx < a.num_shards or a.num_scenes < 1:
        p.error("Provide --runtime-ckpt and valid shard and scene counts")
    if a.exec_mode in ("learned_gate", "hybrid_gate") and not a.ef_adapter_dir:
        p.error(f"{a.exec_mode} requires --ef-adapter-dir")
    from coevodagger import runtime_bridge as ref

    manifest = ref.locoman_36tasks_env.get_disjoint_36_manifest()
    jobs = list(scene_jobs(manifest, a.tasks, a.num_scenes, a.split))
    policy = ref.Gr00tPolicy(embodiment_tag=ref.EmbodimentTag.UNITREE_G1_SONIC,
                             model_path=a.runtime_ckpt, device="cuda:0")
    steerer = ref.Gr00tFlowSteerer(policy)
    if a.ef_adapter_dir:
        attach_execution_feedback_adapter(steerer.ah, load_ef_adapter(a.ef_adapter_dir, steerer.device))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    rep = f"_rep{a.replica_idx:02}" if a.replica_idx else ""
    path = a.out_dir / f"eval_{a.split}_{a.pert_mode}_{a.init_protocol}_{a.exec_mode}{rep}_{a.shard_idx:02}.jsonl"
    with path.open("x") as out:
        for task, idx, name in jobs[a.shard_idx::a.num_shards]:
            env = ref.LocoMan36TasksEnv(task, scene_idx=idx, split=a.split)
            if a.init_protocol == "official_cal40":
                import mujoco
                from eval.sync_eval_mujoco.paths import dataset_standing_pose
                from scipy.spatial.transform import Rotation
                pose = dataset_standing_pose()["settled"]
                d = env.mjData
                if env._custom_init_qpos is not None:
                    d.qpos[:len(env._custom_init_qpos)] = env._custom_init_qpos
                mujoco.mj_forward(env.mjModel, d)
                yaw = Rotation.from_quat(d.qpos[3:7], scalar_first=True).as_euler("xyz")[2]
                d.qpos[2] = d.geom("floor").xpos[2] + pose["height_m"]
                d.qpos[3:7] = Rotation.from_euler("xyz", [*pose["roll_pitch_rad"], yaw]).as_quat(scalar_first=True)
                for joint, angle in pose["joints"].items():
                    d.joint(joint).qpos[0] = angle
                env._custom_init_qpos = d.qpos.copy()
            pert = {"pert_seed0": 0, "pert_seed2": 2, "extra_ood": 3}
            offset = None if a.pert_mode == "nom" else ref.deterministic_stance_perturbation(idx, pert[a.pert_mode])
            env.reset(stance_offset_xy_yaw=offset, settle_ticks=30 if a.init_protocol == "standard30" else 40)
            seed = trial_seed(task, name, a.pert_mode, a.replica_idx)
            result = evaluate(env, Rollout(env, ref.OfficialJudge(env)), steerer, seed, a.exec_mode,
                              bool(a.ef_adapter_dir), a.tau)
            row = dict(task_id=task, scene_idx=idx, rec_name=name, seed=seed, split=a.split, replica_idx=a.replica_idx,
                       pert_mode=a.pert_mode, init_protocol=a.init_protocol, exec_mode=a.exec_mode,
                       runtime_ckpt=a.runtime_ckpt, ef_adapter_dir=a.ef_adapter_dir, tau=a.tau, **result)
            print(json.dumps(row), file=out, flush=True)
            env.close()


if __name__ == "__main__":
    main()
