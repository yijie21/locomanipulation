import argparse
from collections import deque
from dataclasses import dataclass
import hashlib
from pathlib import Path
import pickle
import random

import mujoco as mj
import numpy as np
import torch

from .manifest import seed

SPEC = mj.mjtState.mjSTATE_INTEGRATION.value


@dataclass
class FullSnapshot:
    env_snap: object
    mj_integration: np.ndarray
    judge: object
    prop_hist: list[np.ndarray]
    act_queue: list[np.ndarray]
    query_idx: int
    tick: int
    rng_py: tuple
    rng_np: tuple
    rng_torch_cpu: torch.Tensor
    rng_torch_cuda: list[torch.Tensor] | None
    hist_limit: int | None
    queue_limit: int | None


def integration(env):
    state = np.empty(mj.mj_stateSize(env.mjModel, SPEC))
    mj.mj_getState(env.mjModel, env.mjData, state, SPEC)
    return state


def capture_snapshot(env, judge, prop_hist, act_queue, query_idx, tick):
    return FullSnapshot(env.take_snapshot(), integration(env), judge.clone(),
                        [a.copy() for a in prop_hist], [a.copy() for a in act_queue], query_idx, tick,
                        random.getstate(), np.random.get_state(), torch.get_rng_state(),
                        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                        getattr(prop_hist, "maxlen", None), getattr(act_queue, "maxlen", None))


def restore_snapshot(env, snap):
    env.restore_snapshot(snap.env_snap)
    mj.mj_setState(env.mjModel, env.mjData, snap.mj_integration, SPEC)
    mj.mj_forward(env.mjModel, env.mjData)
    env._last_obs = env.get_gr00t_obs()
    random.setstate(snap.rng_py)
    np.random.set_state(snap.rng_np)
    torch.set_rng_state(snap.rng_torch_cpu)
    if snap.rng_torch_cuda is not None:
        torch.cuda.set_rng_state_all(snap.rng_torch_cuda)
    hist = deque((a.copy() for a in snap.prop_hist), maxlen=snap.hist_limit)
    queue = deque((a.copy() for a in snap.act_queue), maxlen=snap.queue_limit)
    return snap.judge.clone(), hist, queue, snap.query_idx, snap.tick


def state_hash(env):
    c = env.sonic_ctrl
    state = (c._last_action, c._frame_index, c._control_tick_count, c._last_inference_index,
             c._cached_motor_command, env.step_50hz, env.last_lhc, env.last_rhc)
    return hashlib.sha256(integration(env).tobytes() + pickle.dumps(state, protocol=4)).hexdigest()


def det_diffusion_noise(ep_seed, query_idx, shape, stream="student", device="cpu", dtype=None):
    generator = torch.Generator().manual_seed(seed(ep_seed, stream, query_idx))
    return torch.randn(shape, generator=generator, dtype=dtype).to(device)


def verify_end_to_end_replay(env, init_snap, actions66, judge_cls, expected_hashes=None,
                             expected_qpos=None, qpos_tol=1e-5, render_obs=True):
    assert init_snap.tick == 0
    for expected in (expected_hashes, expected_qpos):
        if expected is not None:
            assert len(expected) == len(actions66)
    restore_snapshot(env, init_snap)
    judge = judge_cls(env)
    exact, error = True, 0.
    for i, action in enumerate(actions66):
        env.step(action, render_obs=render_obs)
        judge.update(env)
        if expected_hashes is not None:
            exact &= state_hash(env) == expected_hashes[i]
        if expected_qpos is not None:
            error = float(np.maximum(error, np.abs(env.mjData.qpos - expected_qpos[i]).max()))
    return dict(ok=judge.stop == "success" and exact and error <= qpos_tol,
                exact_hash_match=exact if expected_hashes is not None else None,
                max_qpos_err=error, judge_stop=judge.stop, frames=len(actions66))


if __name__ == "__main__":
    from .runtime_bridge import LocoMan36TasksEnv, OfficialJudge, deterministic_stance_perturbation

    p = argparse.ArgumentParser()
    p.add_argument("rescue", type=Path)
    item = pickle.loads(p.parse_args().rescue.read_bytes())
    env = LocoMan36TasksEnv(item["task_id"], scene_idx=item["scene_idx"], split="train_raw", render_dual=False)
    offset = None if item["suite"] == "nominal" else deterministic_stance_perturbation(item["scene_idx"], item["pert_seed"])
    env.reset(stance_offset_xy_yaw=offset, settle_ticks=30)
    initial = capture_snapshot(env, OfficialJudge(env), [], [], 0, 0)
    actions = [np.r_[f["motion_token"], f["lhc"], f["rhc"]] for f in item["rec_frames"]]
    hashes, poses = [], []
    for action in actions:
        env.step(action)
        hashes.append(state_hash(env))
        poses.append(env.mjData.qpos.copy())
    result = verify_end_to_end_replay(env, initial, actions, OfficialJudge, hashes, poses)
    env.close()
    print(result)
    assert result["ok"]
