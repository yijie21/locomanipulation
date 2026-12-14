"""Estimate 40-tick SONIC residuals from body-frame displacements in train_raw."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
# The runner caps ONNX Runtime threads for the CPU decoder.
from agent_guided_36tasks_runner import LocoMan36TasksEnv
from locoman_36tasks_env import _cleanup_cached_renderers_36
from sonic_latent_manifold import fsq_project_np, make_smooth_taper

root = Path(__file__).resolve().parent
mvp = root.parent
base = mvp / "datasets/locoman_36tasks_base"
tasks = {"Lower-Body-Control": "1345", "Whole-Body-Coordination": "126",
         "Bimanual-Coordination": "123", "Long-Horizon-Execution": "234", "Postural-Adaptation": "15"}


def pose(env):
    px, py, _, w, x, y, z = env.mjData.qpos[:7]
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w*y - z*x), -1, 1)))
    return px, py, yaw, pitch


def displacement(a, b):
    x, y, yaw, _ = a
    dx, dy = b[0] - x, b[1] - y
    c, s = np.cos(yaw), np.sin(yaw)
    return c*dx + s*dy, -s*dx + c*dy, (np.degrees(b[2] - yaw) + 180) % 360 - 180


episodes = defaultdict(list)
for ep in map(json.loads, (base / "meta/episodes.jsonl").read_text().splitlines()):
    episodes[ep["task_id"]].append(ep["episode_index"])
samples = defaultdict(list)
for category, numbers in tasks.items():
    for num in numbers:
        tid = f"{category}/task{num}"
        env = LocoMan36TasksEnv(tid, scene_idx=0, split="train_raw", render_dual=False)
        ids = episodes[tid]
        for i in np.linspace(0, len(ids)-1, 6, dtype=int):
            eid = ids[i]
            table = pq.read_table(base / f"data/chunk-{eid//1000:03d}/episode_{eid:06d}.parquet",
                                  columns=["action.motion_token", "action.left_hand_close", "action.right_hand_close"])
            actions = np.hstack([np.stack(col.to_numpy()) for col in table.columns]).astype(np.float32)
            env.reset(settle_ticks=20)
            poses = []
            for action in actions:
                env.step(action, render_obs=False)
                if env.check_fall()[0]:
                    break
                poses.append(pose(env))
            for t in range(8, len(poses)-39, 8):
                if abs(poses[t+38][3] - poses[t][3]) >= 7.5:
                    continue
                dx, dy, yaw = displacement(poses[t], poses[t+38])
                delta = actions[t:t+40, :64] - actions[t-1, :64]
                if dx >= .11 and abs(dy) < .08 and abs(yaw) < 10:
                    samples["step_fwd"].append(delta / max(1, dx/.14))
                if dx <= -.06 and abs(yaw) < 12:
                    samples["step_back"].append(delta / max(1, -dx/.10))
                if abs(dy) >= .055 and abs(yaw) < 12:
                    samples["step_left" if dy > 0 else "step_right"].append(delta)
                if abs(yaw) >= 11:
                    samples["turn_left" if yaw > 0 else "turn_right"].append(delta / max(1, abs(yaw)/15))
        env.close()
        print(tid, {k: len(v) for k, v in samples.items()})

basis = dict(np.load(mvp / "rsi_70k_step2_20261214/wholebody_empirical_basis.npz"))
eq = np.load(mvp / "checkpoints/sonic_manifold_basis.npz")["z_eq"]
taper = make_smooth_taper(40, ramp_in=4, ramp_out=6)
env = LocoMan36TasksEnv("Postural-Adaptation/task6", scene_idx=0, split="train_raw", render_dual=False)
env.reset(settle_ticks=20)
snap = env.take_snapshot()
# Averaging opposite gait phases can cancel motion. Select a real window
# closest to the commanded displacement after tapering and quantization.
targets = {"step_fwd": (.14, 0, 0), "step_back": (-.10, 0, 0),
           "step_left": (0, .09, 0), "step_right": (0, -.09, 0),
           "turn_left": (0, 0, 15), "turn_right": (0, 0, -15)}
for mode, target in targets.items():
    pool = samples[mode]
    assert len(pool) >= 8, mode
    best_error = np.inf
    for i in np.linspace(0, len(pool)-1, min(48, len(pool)), dtype=int):
        psi = (pool[i] * taper).astype(np.float32)
        env.restore_snapshot(snap)
        start = pose(env)
        for token in fsq_project_np(eq + psi):
            env.step(np.r_[token, 0., 0.], render_obs=False)
            if env.check_fall()[0]:
                break
        else:
            delta = np.array(displacement(start, pose(env)))
            error = np.linalg.norm((delta - target) / [.13, .08, 15])
            if delta @ target > 0 and error < best_error:
                best_error, best_delta = error, delta
                basis["psi_" + mode] = psi
    assert np.isfinite(best_error), mode
    print(mode, "dx=%.6f dy=%.6f dyaw=%.6f fell=False" % tuple(best_delta))
env.close()
_cleanup_cached_renderers_36()
np.savez_compressed(root / "wholebody_empirical_basis_v2.npz", **basis)
