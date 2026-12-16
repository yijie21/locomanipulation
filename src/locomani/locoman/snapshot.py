"""Deterministic episode snapshots, state hashes and per-query diffusion noise (legacy `coevodagger/det_snapshot.py`).

A `FullSnapshot` holds the env snapshot (MuJoCo state plus the SONIC controller's `get_state()`), MuJoCo's full
integration state, a judge clone, the rollout's proprioceptive history and action queue, the query and tick
counters and the Python / NumPy / Torch RNG states. Restoring it and replaying the same actions reproduces the
episode bit for bit (`replay_actions`); `state_hash` checks that. Querying a vision policy again after a restore does
not: EGL renders differ by a few grey levels between renderer instances (the first frame of a fresh renderer most), and
GR00T's actions follow them, so a run that has to reach a recorded state replays that run's actions.
"""

from __future__ import annotations

import hashlib
import random
from collections import deque
from dataclasses import dataclass

import numpy as np

from locomani.locoman.manifest import seed


def _spec():
    import mujoco

    return mujoco.mjtState.mjSTATE_INTEGRATION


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
    rng_torch_cpu: object | None
    rng_torch_cuda: list | None
    hist_limit: int | None
    queue_limit: int | None


def integration(env) -> np.ndarray:
    import mujoco

    state = np.empty(mujoco.mj_stateSize(env.mjModel, _spec()))
    mujoco.mj_getState(env.mjModel, env.mjData, state, _spec())
    return state


def _torch_states():
    try:
        import torch
    except ImportError:
        return None, None
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return torch.get_rng_state(), cuda


def capture_snapshot(env, judge, prop_hist, act_queue, query_idx: int, tick: int) -> FullSnapshot:
    cpu, cuda = _torch_states()
    return FullSnapshot(
        env.take_snapshot(),
        integration(env),
        judge.clone(),
        [a.copy() for a in prop_hist],
        [a.copy() for a in act_queue],
        query_idx,
        tick,
        random.getstate(),
        np.random.get_state(),
        cpu,
        cuda,
        getattr(prop_hist, "maxlen", None),
        getattr(act_queue, "maxlen", None),
    )


def restore_snapshot(env, snap: FullSnapshot):
    """Restore env, RNGs and rollout buffers; returns (judge clone, prop history, action queue, query_idx, tick)."""
    import mujoco

    env.restore_snapshot(snap.env_snap)
    mujoco.mj_setState(env.mjModel, env.mjData, snap.mj_integration, _spec())
    mujoco.mj_forward(env.mjModel, env.mjData)
    env._last_obs = env.get_gr00t_obs()
    random.setstate(snap.rng_py)
    np.random.set_state(snap.rng_np)
    if snap.rng_torch_cpu is not None:
        import torch

        torch.set_rng_state(snap.rng_torch_cpu)
        if snap.rng_torch_cuda is not None:
            torch.cuda.set_rng_state_all(snap.rng_torch_cuda)
    hist = deque((a.copy() for a in snap.prop_hist), maxlen=snap.hist_limit)
    queue = deque((a.copy() for a in snap.act_queue), maxlen=snap.queue_limit)
    return snap.judge.clone(), hist, queue, snap.query_idx, snap.tick


def replay_actions(env, snap: FullSnapshot, actions) -> str:
    """Restore `snap`, step the env through `actions` without rendering and return the `state_hash` there."""
    restore_snapshot(env, snap)
    for a in actions:
        env.step(np.asarray(a, dtype=np.float32), render_obs=False)
    return state_hash(env)


def state_hash(env) -> str:
    """sha256 of MuJoCo's integration state, the SONIC controller state, the last command and the env counters."""
    c = env.sonic_ctrl.get_state()
    h = hashlib.sha256(integration(env).tobytes())
    h.update(np.ascontiguousarray(c["history"], dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(c["last_action"], dtype=np.float64).tobytes())
    cmd = env.last_cmd
    if cmd is not None:
        for arr in (cmd.q_target, cmd.dq_target, cmd.kp, cmd.kd, cmd.tau_ff):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    h.update(np.array([env.step_50hz], dtype=np.int64).tobytes())
    h.update(np.array([env.last_lhc, env.last_rhc], dtype=np.float64).tobytes())
    return h.hexdigest()


def det_diffusion_noise(ep_seed, query_idx, shape, stream="student", device="cpu", dtype=None):
    """Initial flow-matching noise for one policy query, a pure function of (episode seed, stream, query)."""
    import torch

    generator = torch.Generator().manual_seed(seed(ep_seed, stream, query_idx))
    return torch.randn(shape, generator=generator, dtype=dtype).to(device)


def verify_end_to_end_replay(
    env,
    init_snap,
    actions66,
    judge_cls,
    expected_hashes=None,
    expected_qpos=None,
    qpos_tol=1e-5,
    render_obs=True,
    require_success=True,
):
    """Replay `actions66` from a tick-0 snapshot and compare hashes / qpos with the recorded run.

    `ok` needs every hash to match, qpos within `qpos_tol` and, with `require_success` (the legacy rule), the judge
    to end on "success".
    """
    if init_snap.tick != 0:
        raise ValueError("replay starts from a tick-0 snapshot")
    for expected in (expected_hashes, expected_qpos):
        if expected is not None and len(expected) != len(actions66):
            raise ValueError("expected hashes / qpos must have one entry per action")
    restore_snapshot(env, init_snap)
    judge = judge_cls(env)
    exact, error = True, 0.0
    for i, action in enumerate(actions66):
        env.step(action, render_obs=render_obs)
        judge.update(env)
        if expected_hashes is not None:
            exact &= state_hash(env) == expected_hashes[i]
        if expected_qpos is not None:
            error = float(np.maximum(error, np.abs(env.mjData.qpos - expected_qpos[i]).max()))
    success_ok = judge.stop == "success" or not require_success
    return dict(
        ok=success_ok and exact and error <= qpos_tol,
        exact_hash_match=exact if expected_hashes is not None else None,
        max_qpos_err=error,
        judge_stop=judge.stop,
        frames=len(actions66),
    )
