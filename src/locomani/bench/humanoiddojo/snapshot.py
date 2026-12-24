"""Lossless full-state snapshotting and bit-exact replay verification for HumanoidDojo-Main."""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FullSnapshot:
    """Complete MuJoCo + SONIC controller + adapter + observer state at a 50 Hz tick boundary."""

    tick: int
    scored_step: int
    mj_state: np.ndarray        # mjSTATE_INTEGRATION full integration vector
    sim_time: float
    hand_targets: np.ndarray    # (14,) Dex3 targets in SonicAdapter
    controller_history: list[Any]
    controller_last_action: np.ndarray
    controller_policy_ticks: int
    controller_prev_time: float | None
    observer_state: Any         # deepcopy of live StageObserver / judge state (if attached)
    state_sha256: str


def hash_state(mj_state: np.ndarray, hand_targets: np.ndarray, last_action: np.ndarray) -> str:
    """Deterministic SHA-256 fingerprint of the simulator + controller boundary state."""
    h = hashlib.sha256()
    h.update(np.asarray(mj_state, dtype=np.float64).tobytes())
    h.update(np.asarray(hand_targets, dtype=np.float64).tobytes())
    h.update(np.asarray(last_action, dtype=np.float64).tobytes())
    return h.hexdigest()


def capture_snapshot(env: Any) -> FullSnapshot:
    """Capture a complete restorable snapshot of `HumanoidDojoEnv` (or compatible mock env)."""
    if hasattr(env, "capture_snapshot_dict"):
        d = env.capture_snapshot_dict()
        sha = hash_state(d["mj_state"], d["hand_targets"], d["controller_last_action"])
        return FullSnapshot(
            tick=int(d["tick"]),
            scored_step=int(d["scored_step"]),
            mj_state=np.asarray(d["mj_state"], dtype=np.float64).copy(),
            sim_time=float(d["sim_time"]),
            hand_targets=np.asarray(d["hand_targets"], dtype=np.float64).copy(),
            controller_history=copy.deepcopy(d["controller_history"]),
            controller_last_action=np.asarray(d["controller_last_action"], dtype=np.float64).copy(),
            controller_policy_ticks=int(d["controller_policy_ticks"]),
            controller_prev_time=d["controller_prev_time"],
            observer_state=copy.deepcopy(d.get("observer_state")),
            state_sha256=sha,
        )
    import mujoco as mj

    spec = mj.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mj.mj_stateSize(env.model, spec), dtype=np.float64)
    mj.mj_getState(env.model, env.data, buf, spec)
    hand_targets = np.asarray(env.adapter.hand_targets, dtype=np.float64).copy()
    last_action = np.asarray(env.controller.last_action, dtype=np.float64).copy()
    sha = hash_state(buf, hand_targets, last_action)
    return FullSnapshot(
        tick=int(env.tick),
        scored_step=int(env.scored_step),
        mj_state=buf,
        sim_time=float(env.data.time),
        hand_targets=hand_targets,
        controller_history=copy.deepcopy(list(env.controller.history)),
        controller_last_action=last_action,
        controller_policy_ticks=int(env.controller.policy_ticks),
        controller_prev_time=env.controller.previous_time,
        observer_state=copy.deepcopy(env.export_observer_state()),
        state_sha256=sha,
    )


def restore_snapshot(env: Any, snap: FullSnapshot) -> None:
    """Restore `HumanoidDojoEnv` (or compatible mock env) bit-exactly to `snap`."""
    if hasattr(env, "restore_snapshot_dict"):
        env.restore_snapshot_dict(
            {
                "tick": snap.tick,
                "scored_step": snap.scored_step,
                "mj_state": snap.mj_state.copy(),
                "sim_time": snap.sim_time,
                "hand_targets": snap.hand_targets.copy(),
                "controller_history": copy.deepcopy(snap.controller_history),
                "controller_last_action": snap.controller_last_action.copy(),
                "controller_policy_ticks": snap.controller_policy_ticks,
                "controller_prev_time": snap.controller_prev_time,
                "observer_state": copy.deepcopy(snap.observer_state),
            }
        )
        return
    import mujoco as mj

    spec = mj.mjtState.mjSTATE_INTEGRATION
    mj.mj_setState(env.model, env.data, snap.mj_state, spec)
    env.data.time = float(snap.sim_time)
    warm = env.data.qacc_warmstart.copy()
    mj.mj_forward(env.model, env.data)
    env.data.qacc_warmstart[:] = warm
    env.adapter.hand_targets[:] = snap.hand_targets
    env.adapter.last_command = None
    env.controller.history.clear()
    env.controller.history.extend(copy.deepcopy(snap.controller_history))
    env.controller.last_action[:] = snap.controller_last_action
    env.controller.policy_ticks = int(snap.controller_policy_ticks)
    env.controller.previous_time = snap.controller_prev_time
    env.tick = int(snap.tick)
    env.scored_step = int(snap.scored_step)
    env.restore_observer_state(copy.deepcopy(snap.observer_state))


def replay_actions(env: Any, start_snap: FullSnapshot, actions: np.ndarray, *, expected_sha: str | None = None) -> FullSnapshot:
    """Restore `start_snap`, replay `actions` (T, 78), and verify final state hash if given."""
    restore_snapshot(env, start_snap)
    acts = np.asarray(actions, dtype=np.float32)
    for idx in range(len(acts)):
        env.step_50hz(acts[idx])
    end_snap = capture_snapshot(env)
    if expected_sha is not None and end_snap.state_sha256 != expected_sha:
        raise RuntimeError(
            f"Prefix replay diverged at tick {end_snap.tick}: got {end_snap.state_sha256[:12]}, expected {expected_sha[:12]}"
        )
    return end_snap
