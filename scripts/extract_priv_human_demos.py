"""Align official human actions and relabel clean placements after replay."""

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from priv_features import (
    ALL_TASKS,
    RETAIL_TASKS,
    TASK_INDEX,
    TASKS,
    build_state46_indices,
    compute_priv_obs80,
    environment,
    live_frame,
    verify_official_success,
)

OFFSETS = [(0, 0, 0), (0, 0, -0.1), (0, 0, 0.1), (0.04, 0, 0), (-0.04, 0, 0), (0, 0.04, 0), (0, -0.04, 0)]
RETAIL_OFFSETS = [
    (0, 0, 0),
    (0.02, 0, 0),
    (-0.02, 0, 0),
    (0, 0.02, 0),
    (0, -0.02, 0),
    (0.04, 0, 0),
    (-0.04, 0, 0),
    (0, 0.04, 0),
    (0, -0.04, 0),
    (0, 0, -0.08),
    (0, 0, 0.08),
]


def detect_single_hand_grasp(actions: np.ndarray, min_tick: int = 50) -> tuple[int, str] | None:
    best = None
    for side, sl in (("left", slice(64, 71)), ("right", slice(71, 78))):
        norm = np.linalg.norm(actions[:, sl] - actions[0, sl], axis=1)
        for k in range(min_tick, len(norm)):
            if norm[k] >= 1.4 and norm[k - 1] < 1.4:
                if best is None or k < best[0]:
                    best = (k, side)
                break
    return best


def hindsight_goal(
    fell,
    max_lift,
    dist_moved,
    won,
    goal,
    box_final,
    up_cos,
    half_z,
    *,
    box_bottom_z=None,
    box_center_z=None,
    min_lift: float = 0.08,
    min_dist: float = 0.4,
    require_upright: bool = True,
):
    if fell or max_lift < min_lift or dist_moved < min_dist:
        return None
    if won:
        return goal["pos"], goal["surface_z"]
    bottom_z = float(box_final[2]) if box_bottom_z is None else float(box_bottom_z)
    center_z = bottom_z + float(half_z) if box_center_z is None else float(box_center_z)
    if bottom_z >= goal["surface_z"] - 0.12 and (not require_upright or up_cos >= 0.85):
        return np.array([box_final[0], box_final[1], center_z], dtype=np.float64), max(0.0, bottom_z)
    return None


def extract(job):
    from probe_route_b_human_retarget import apply_root_se2_to_qpos_qvel, detect_grasp_onset, fell, se2_grasp_start_pose

    from locomani.bench.humanoiddojo.math_utils import quat_to_mat

    args, task, idx = job
    with np.load(args.raw_demos_dir / f"human_demos_{task}.npz") as data:
        actions = data[f"ep_{idx:03d}_actions"]
    if actions.ndim != 2 or actions.shape[1] != 78 or not np.isfinite(actions).all():
        raise ValueError(f"Invalid actions for {task} demo {idx}")
    env = environment(task, args.eval_config, 3500)
    env.reset(spatial_seed=0)
    import mujoco as mj
    from formal_scoring import LiveScorer

    view = env.view
    start, initial, goal = view.pelvis(), view.target(), view.goal()
    half_z = (initial["aabb_hi"][2] - initial["aabb_lo"][2]) / 2
    indices = build_state46_indices(env.adapter.names, env.adapter.qa)
    palms = []
    for action in actions[:3500]:
        palms.append([view.wrist(side)["palm"] for side in ("left", "right")])
        progress = env.step_50hz(action)
        if fell(view.pelvis()) or progress["success"]:
            break
    left, right = np.asarray(palms).transpose(1, 0, 2)
    if task in RETAIL_TASKS and (hit := detect_single_hand_grasp(actions[: len(left)])):
        grasp, side = hit
        anchor = (left if side == "left" else right)[grasp, :2]
    else:
        grasp = detect_grasp_onset(left, right, initial["pos"])
        dl = np.linalg.norm(left[grasp] - initial["pos"])
        dr = np.linalg.norm(right[grasp] - initial["pos"])
        if abs(dl - dr) > 0.12:
            anchor = left[grasp, :2] if dl < dr else right[grasp, :2]
        else:
            anchor = (left[grasp, :2] + right[grasp, :2]) / 2
    min_lift, min_dist = (0.04, 0.25) if task in RETAIL_TASKS else (0.08, 0.4)
    offsets = RETAIL_OFFSETS if task in RETAIL_TASKS else OFFSETS
    jitter = np.array([0.03, 0.03, 0.05] if task in RETAIL_TASKS else [0.06, 0.06, 0.08])

    def replay(pose):
        env.reset(spatial_seed=0)
        data = env.data
        apply_root_se2_to_qpos_qvel(data.qpos, data.qvel, env.adapter.rootqa, env.adapter.rootva, pose[:2], pose[2])
        data.qacc_warmstart.fill(0)
        mj.mj_forward(env.model, data)
        old = env.stage_observer
        old.stream.close()
        stage = Path(tempfile.mkdtemp(dir=env._temp_dir.name))
        env.stage_observer = LiveScorer(env.env, env._paths["scoring_dir"], stage, identity=old.identity)
        frames = []
        prev = None
        fallen = False
        for action in actions[:3500]:
            frame = live_frame(env, indices, prev)
            frames.append(frame)
            prev = frame["box_pos"]
            try:
                progress = env.step_50hz(action)
            except RuntimeError as exc:
                if "Simulation reset detected" not in str(exc):
                    raise
                fallen = True
                break
            fallen = fell(view.pelvis())
            if fallen or progress["success"]:
                break
        won, score = (False, 0.0) if fallen else verify_official_success(env)
        box = view.target()
        lift = max(box["lift_m"], max(f["box_lift_m"] for f in frames))
        moved = np.linalg.norm(box["pos"] - initial["pos"])
        up = quat_to_mat(box["quat"])[2, 2]
        label = hindsight_goal(
            fallen,
            lift,
            moved,
            won,
            goal,
            box["pos"],
            up,
            half_z,
            min_lift=min_lift,
            min_dist=min_dist,
            require_upright=task not in ("R03", "R04"),
            box_bottom_z=float(box["aabb_lo"][2]),
            box_center_z=float(0.5 * (box["aabb_lo"][2] + box["aabb_hi"][2])),
        )
        rank = (not fallen and lift >= min_lift and moved >= min_dist, label is not None, lift, moved)
        return rank, frames, label, won, score

    best = None
    for dx, dy, dyaw in offsets:
        pose = np.array(se2_grasp_start_pose(start["pos"][:2], start["yaw"], anchor, initial["pos"][:2], dyaw))
        pose[:2] += (dx, dy)
        trial = replay(pose)
        if trial[3] or best is None or trial[0] > best[0]:
            best, center = trial, pose
        if trial[3]:
            break
    rng = np.random.default_rng([args.seed, TASK_INDEX[task], idx])
    kept = []
    for rep in range(args.perturb_repeats + 1):
        result = best if rep == 0 else replay(center + rng.uniform(-1, 1, 3) * jitter)
        _, frames, label, won, score = result
        if label is None:
            continue
        obs = np.stack([compute_priv_obs80(**f, task=task, goal_pos=label[0], goal_surface_z=label[1]) for f in frames])
        kept.append(
            dict(task=task, demo_idx=idx, rep=rep, won=won, score=score, priv_obs=obs, actions=actions[: len(obs)])
        )
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-demos-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(TASKS))
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--perturb-repeats", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-config")
    p.add_argument("--max-demos-per-task", type=int, default=50)
    args = p.parse_args()
    from locomani.bench.humanoiddojo.config import HumanoidDojoConfig

    args.eval_config = args.eval_config or HumanoidDojoConfig.eval_config
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    counts = {}
    for task in args.tasks:
        path = args.raw_demos_dir / f"human_demos_{task}.npz"
        n_avail = 50
        if path.exists():
            with np.load(path) as data:
                n_avail = sum(k.startswith("ep_") and k.endswith("_actions") for k in data.files)
        counts[task] = min(n_avail, args.max_demos_per_task)
        jobs.extend((args, task, i) for i in range(counts[task]))
    with ProcessPoolExecutor(args.workers) as pool:
        episodes = [ep for batch in pool.map(extract, jobs) for ep in batch]
    summary = {}
    for task in args.tasks:
        rows = [ep for ep in episodes if ep["task"] == task]
        summary[task] = dict(
            demos=counts[task],
            kept=len(rows),
            won=sum(ep["won"] for ep in rows),
            frames=sum(len(ep["actions"]) for ep in rows),
        )
    (args.out_dir / "extract_summary.json").write_text(json.dumps(summary, indent=2))
    if not episodes:
        raise ValueError("No clean placements retained")
    lengths = np.array([len(ep["actions"]) for ep in episodes])
    np.savez_compressed(
        args.out_dir / "priv_demos_dataset.npz",
        ep_starts=lengths.cumsum() - lengths,
        ep_lengths=lengths,
        ep_tasks=[ep["task"] for ep in episodes],
        ep_won=[ep["won"] for ep in episodes],
        ep_demo_idx=[ep["demo_idx"] for ep in episodes],
        ep_rep=[ep["rep"] for ep in episodes],
        ep_score=[ep["score"] for ep in episodes],
        priv_obs=np.concatenate([ep["priv_obs"] for ep in episodes]),
        actions=np.concatenate([ep["actions"] for ep in episodes], dtype=np.float32),
    )


if __name__ == "__main__":
    main()
