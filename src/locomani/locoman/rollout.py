"""Student rollouts: `run_student` runs a policy closed loop until the judge stops (legacy `collect_episode.rollout`).

Every `exec_steps` ticks (when the action queue is empty; by default the env config's `exec_steps`,
`student_exec_steps`) the policy is queried once with the current observation and deterministic noise `det_diffusion_noise(seed(ep_seed, start_tick), query_idx, policy.noise_shape, stream)`;
the first `exec_steps` actions of the 40-tick chunk are executed. The judge's `stop` ends the episode (the env's
own `done` is recorded as `legacy_outcome` but does not stop it), as in the legacy collection and evaluation.

The returned record holds per-tick actions and chunk indices, the judge outcome, and per query the tick, stage and
monitor state; when the policy returns `features`, each query also keeps the risk predictor's inputs (`vis_tokens`,
the 16 x 154 proprioceptive history `prop_hist`, the 40 x 66 `action_chunk`). `record["carry"]` is the loop state
(judge, history, queue, query index, tick, noise stream seed) for `snapshot.capture_snapshot` and a later `start=`.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from locomani.locoman.manifest import seed
from locomani.locoman.snapshot import det_diffusion_noise, restore_snapshot, state_hash

PROP_HIST = 16  # risk.PROP_HIST
DEFAULT_EXEC_STEPS = 10  # LocomanConfig.exec_steps's default


def student_exec_steps(env) -> int:
    """The student's ticks per policy query: the env's `LocomanConfig.exec_steps` (the default for an env without one)."""
    return int(getattr(getattr(env, "cfg", None), "exec_steps", DEFAULT_EXEC_STEPS))


def initial_history(env) -> deque:
    return deque([env.get_zero_oracle_50hz_vec()] * PROP_HIST, maxlen=PROP_HIST)


def run_student(
    env,
    judge,
    policy,
    *,
    ep_seed: int,
    max_ticks: int | None = None,
    exec_steps: int | None = None,
    start=None,
    record: bool = True,
    monitor=None,
    stream: str = "student",
    hashes: bool = False,
) -> dict:
    """Run `policy` on `env` from its current state (after `reset`, with `judge` built on it) or from `start`.

    `start` is a `snapshot.FullSnapshot` (restored; its judge, history, queue and counters replace `judge`, pass
    None; noise restarts from `seed(ep_seed, snapshot tick)`, the legacy Monte Carlo rule) or the `carry` of an
    earlier call (continued in place with the same noise stream).
    `max_ticks` caps the ticks of this call (stop "max_ticks"). `hashes=True` records `state_hash` after each tick.
    """
    exec_steps = student_exec_steps(env) if exec_steps is None else int(exec_steps)
    if not 1 <= exec_steps <= 40:
        raise ValueError("exec_steps must be in 1..40")
    if start is None:
        if judge is None:
            raise ValueError("pass the judge built after env.reset(), or a start snapshot / carry")
        history, queue, query_idx, tick = initial_history(env), deque(), 0, int(env.step_50hz)
        stream_seed = seed(ep_seed, tick)
    elif isinstance(start, dict):  # the carry of an earlier call: continue in place
        judge, history, queue = start["judge"], start["history"], start["queue"]
        query_idx, tick, stream_seed = start["query_idx"], start["tick"], start["stream_seed"]
    else:
        judge, history, queue, query_idx, tick = restore_snapshot(env, start)
        stream_seed = seed(ep_seed, tick)
    start_tick = tick
    obs = env._last_obs if env._last_obs is not None else env.get_gr00t_obs()
    max_steps = int(env.spec["max_steps_50hz"])

    actions, chunk_idx, tick_hashes, queries = [], [], [], []
    physical = {"alert": False, "reason": None}
    alert_tick = alert_reason = legacy_outcome = None
    ticks = 0
    while judge.stop is None and (max_ticks is None or ticks < max_ticks):
        if not queue:
            noise = det_diffusion_noise(stream_seed, query_idx, policy.noise_shape, stream)
            chunk = np.asarray(policy.chunk(obs, noise), dtype=np.float32)
            if chunk.shape != (40, 66) or not np.isfinite(chunk).all():
                raise ValueError(f"policy returned an invalid chunk {chunk.shape}")
            if record:
                row = {
                    "query_idx": query_idx,
                    "tick": tick,
                    "tick_frac": tick / max_steps,
                    "stage": judge.completed_steps,
                    "total_stages": judge.total_steps,
                    "phys_alert": bool(physical["alert"]),
                    "phys_reason": physical["reason"],
                }
                feats = policy.features(obs, chunk)
                if feats is not None:
                    row.update(feats)
                    row["prop_hist"] = np.stack(history).astype(np.float32)
                    row["action_chunk"] = chunk.copy()
                queries.append(row)
            queue.extend(chunk[:exec_steps])
            query_idx += 1
        action = queue.popleft()
        new_obs, _info, done, outcome = env.step(action, render_obs=not queue)
        if new_obs is not None:
            obs = new_obs
        judge.update(env)
        tick += 1
        ticks += 1
        history.append(env.get_zero_oracle_50hz_vec())
        if done and legacy_outcome is None:
            legacy_outcome = outcome
        if record:
            actions.append(np.asarray(action, dtype=np.float32))
            chunk_idx.append(query_idx - 1)
        if hashes:
            tick_hashes.append(state_hash(env))
        if monitor is not None:
            physical = monitor.update(env, judge)
            if physical["alert"] and alert_tick is None:
                alert_tick, alert_reason = tick, physical["reason"]

    return {
        "task_id": env.task_id,
        "split": env.split,
        "scene_idx": env.scene_idx,
        "ep_seed": int(ep_seed),
        "stream": stream,
        "start_tick": start_tick,
        "end_tick": tick,
        "ticks": ticks,
        "stop": judge.stop or "max_ticks",
        "stop_step": judge.stop_step,
        "judge": judge.summary(),
        "legacy_outcome": legacy_outcome,
        "alert_tick": alert_tick,
        "alert_reason": alert_reason,
        "actions": np.stack(actions) if actions else np.zeros((0, 66), np.float32),
        "chunk_idx": np.asarray(chunk_idx, dtype=np.int64),
        "queries": queries,
        "hashes": tick_hashes,
        "carry": {
            "judge": judge,
            "history": history,
            "queue": queue,
            "query_idx": query_idx,
            "tick": tick,
            "stream_seed": stream_seed,
        },
    }
