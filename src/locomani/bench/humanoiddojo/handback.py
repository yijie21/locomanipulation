"""Takeover root discovery, teacher execution, zero-loophole handback, and real learn_loss scoring.

Fixes locoman-henry P0 Bug #3 (0-tick false-rescue loophole):
  - When `teacher_ticks == 0` (e.g., empty seed handing back immediately), NO crossfade runs and the
    student continues with the EXACT original student noise stream (`student_query_idx`), guaranteeing
    identical trajectory continuation and 0% false rescues.
  - Real `learn_loss` is measured on sampled/fallback teacher chunks via `policy.learn_loss`.
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from locomani.bench.humanoiddojo.config import ACTION_DIM, ACTION_HORIZON, TeacherConfig
from locomani.bench.humanoiddojo.intent import IntentSelector
from locomani.bench.humanoiddojo.math_utils import det_sample_seed, taper_action
from locomani.bench.humanoiddojo.motor import HumanoidDojoMotor
from locomani.bench.humanoiddojo.snapshot import FullSnapshot, capture_snapshot, replay_actions, restore_snapshot

STUDENT, REPAIR, HANDBACK, RECOVERY, FALLBACK = 0, 1, 2, 3, 4
STUDENT_STREAM = "student"
POST_HANDBACK_STREAM = "post_handback"


@dataclass
class Root:
    """Stored student failure root with exact snapshot and prefix actions for bit-exact replay."""

    public_task: str
    pool: str
    pool_index: int
    spatial_seed: int
    ep_seed: int
    tick: int
    student_query_idx: int
    snapshot: FullSnapshot
    start_snapshot: FullSnapshot
    prefix_actions: np.ndarray  # (tick, 78) float32
    student_outcome: str
    student_steps: int
    info: dict = field(default_factory=dict)


@dataclass
class TakeoverResult:
    success: bool
    official_score: float
    outcome: str
    fell: bool
    takeover_tick: int
    handback_tick: int | None
    end_tick: int
    tier: str  # "A", "B", or "none"
    teacher_ticks: int
    fallback_ticks: int
    sampled_ticks: int
    segments: list[tuple[int, int, int]]
    marks: dict[str, int]
    notes: list[str]
    actions: np.ndarray  # (T_from_takeover, 78)
    controller_ids: np.ndarray  # (T_from_takeover,) int32
    error: str | None = None
    handback_reason: str = ""
    learn_loss: float | None = None
    ledger: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)


class HandbackSignal(BaseException):
    def __init__(self, reason: str = ""):
        super().__init__(reason)
        self.reason = reason


class EpisodeOverSignal(BaseException):
    def __init__(self, reason: str = ""):
        super().__init__(reason)
        self.reason = reason


class BudgetSpentSignal(BaseException):
    pass


def _is_fell(env: Any, cfg: TeacherConfig) -> bool:
    p = env.view.pelvis()
    return float(p["pos"][2]) < cfg.fall_pelvis_m or float(p["up_cos"]) < cfg.fall_up_cos


def _select_root_index(snaps: list[tuple[int, int, FullSnapshot]], alert_tick: int | None, end_tick: int, cfg: TeacherConfig) -> int:
    trigger = alert_tick if alert_tick is not None else end_tick
    target = max(cfg.root_min_tick, min(trigger - cfg.root_rewind, max(0, end_tick - cfg.root_min_tail)))
    chosen = 0
    for i, (t, _, _) in enumerate(snaps):
        if t <= target:
            chosen = i
    return chosen


def find_root(
    env: Any,
    policy: Any,
    cfg: TeacherConfig,
    *,
    pool: str,
    pool_index: int,
    spatial_seed: int,
    ep_seed: int,
    exec_steps: int = 10,
    max_ticks: int = 9000,
) -> Root | None:
    """Roll out student from reset with deterministic seeds; return `Root` on failure, `None` on success."""
    env.reset(spatial_seed)
    start_snap = capture_snapshot(env)
    snaps: list[tuple[int, int, FullSnapshot]] = [(0, 0, start_snap)]
    prefix_actions: list[np.ndarray] = []
    best_score, last_gain_tick = -1.0, 0
    alert_tick: int | None = None
    outcome = "timeout"
    q_idx = 0

    while env.tick < max_ticks:
        rgb, state = env.render_ego_rgb(), env.state43()
        seed = det_sample_seed(ep_seed, STUDENT_STREAM, q_idx)
        chunk = np.asarray(policy.predict(rgb, state, env.instruction, seed), dtype=np.float32)
        q_idx += 1
        for k in range(min(exec_steps, max_ticks - env.tick)):
            act = chunk[k]
            prog = env.step_50hz(act)
            prefix_actions.append(act.copy())
            score = float(prog.get("score", 0.0))
            if score > best_score + 1e-6:
                best_score, last_gain_tick = score, env.tick
            if prog.get("success"):
                return None
            if _is_fell(env, cfg):
                alert_tick = alert_tick if alert_tick is not None else env.tick
                outcome = "fell"
                break
            if alert_tick is None and (env.tick - last_gain_tick) >= cfg.stall_ticks:
                alert_tick = env.tick
        if outcome == "fell":
            break
        snaps.append((env.tick, q_idx, capture_snapshot(env)))

    idx = _select_root_index(snaps, alert_tick, env.tick, cfg)
    r_tick, r_qidx, r_snap = snaps[idx]
    pref = np.stack(prefix_actions[:r_tick], axis=0) if r_tick > 0 else np.zeros((0, ACTION_DIM), dtype=np.float32)
    return Root(
        public_task=env.public_task, pool=pool, pool_index=pool_index, spatial_seed=spatial_seed,
        ep_seed=ep_seed, tick=r_tick, student_query_idx=r_qidx, snapshot=r_snap, start_snapshot=start_snap,
        prefix_actions=pref, student_outcome=outcome, student_steps=env.tick,
        info={"alert_tick": alert_tick, "best_score": best_score},
    )


class Facade:
    """Sandboxed `env` exposed to RSI teacher skill packages."""

    def __init__(self, env: Any, motor: HumanoidDojoMotor, K: dict, marks: dict, notes: list[str], t0: int):
        self._env = env
        self.K = dict(K)
        self.task = env.public_task
        self.instruction = env.instruction
        self.me = motor
        self.view = env.view
        self._marks = marks
        self._notes = notes
        self._t0 = t0

    @property
    def tick(self) -> int:
        return int(self._env.tick)

    @property
    def t(self) -> int:
        return int(self._env.tick - self._t0)

    def handback(self, reason: str = "") -> None:
        raise HandbackSignal(str(reason))

    def mark(self, name: str) -> None:
        self._marks[str(name)] = self.tick

    def note(self, text: str) -> None:
        if len(self._notes) < 50:
            self._notes.append(str(text)[:500])


def _compress_segments(cids: list[int], start_tick: int) -> list[tuple[int, int, int]]:
    if not cids:
        return [(STUDENT, 0, start_tick)] if start_tick > 0 else []
    segs: list[tuple[int, int, int]] = [(STUDENT, 0, start_tick)] if start_tick > 0 else []
    cur, seg_t0 = cids[0], start_tick
    for i, c in enumerate(cids[1:], start=1):
        if c != cur:
            segs.append((cur, seg_t0, start_tick + i))
            cur, seg_t0 = c, start_tick + i
    segs.append((cur, seg_t0, start_tick + len(cids)))
    return segs


def _measure_learn_loss(policy: Any, teacher_obs_acts: list[tuple[np.ndarray, np.ndarray, str, np.ndarray]], ep_seed: int) -> float | None:
    if policy is None or not hasattr(policy, "learn_loss") or not teacher_obs_acts:
        return None
    losses = [
        float(policy.learn_loss(rgb, st, prompt, chunk16, seed=det_sample_seed(ep_seed, "learn", i)))
        for i, (rgb, st, prompt, chunk16) in enumerate(teacher_obs_acts)
    ]
    return float(np.mean(losses)) if losses else None


def _run_post_handback(
    env: Any,
    policy: Any,
    root: Root,
    cfg: TeacherConfig,
    *,
    teacher_ticks: int,
    last_teacher_act: np.ndarray | None,
    root_student_chunk: np.ndarray | None,
    actions_log: list[np.ndarray],
    cids: list[int],
    exec_steps: int,
    max_ticks: int,
) -> tuple[str, bool]:
    """Continue student rollout after handback. Strictly preserves student noise stream when teacher_ticks == 0."""
    zero_tick = teacher_ticks == 0
    q_idx = root.student_query_idx if zero_tick else 0
    stream = STUDENT_STREAM if zero_tick else POST_HANDBACK_STREAM
    post_ticks = 0
    outcome, fell = "timeout", False

    while env.tick < max_ticks and policy is not None:
        if zero_tick and q_idx == root.student_query_idx and root_student_chunk is not None:
            chunk = root_student_chunk
        else:
            seed = det_sample_seed(root.ep_seed, stream, q_idx)
            chunk = np.asarray(policy.predict(env.render_ego_rgb(), env.state43(), env.instruction, seed), dtype=np.float32)
        q_idx += 1
        for k in range(min(exec_steps, max_ticks - env.tick)):
            act = chunk[k].copy()
            if not zero_tick and post_ticks < cfg.taper_ticks and last_teacher_act is not None:
                act = taper_action(last_teacher_act, act, post_ticks, cfg.taper_ticks, snap=cfg.snap_fsq_grid)
            prog = env.step_50hz(act)
            actions_log.append(act)
            cids.append(HANDBACK if (not zero_tick and post_ticks < cfg.handback_label_ticks) else STUDENT)
            post_ticks += 1
            if prog.get("success"):
                return "success", False
            if _is_fell(env, cfg):
                return "fell", True
    return outcome, fell


class _TakeoverSession:
    """Mutable episode state for `run_takeover` (keeps teacher_step concise and self-contained)."""

    def __init__(self, env: Any, root: Root, cfg: TeacherConfig, root_chunk: np.ndarray | None, max_ticks: int):
        self.env, self.root, self.cfg = env, root, cfg
        self.root_chunk, self.max_ticks = root_chunk, max_ticks
        self.actions_log: list[np.ndarray] = []
        self.cids: list[int] = []
        self.obs_for_learn: list[tuple[np.ndarray, np.ndarray, str, int]] = []
        self.teacher_ticks = self.fallback_ticks = self.sampled_ticks = 0
        self.last_teacher_act: np.ndarray | None = None
        self.outcome, self.fell = "timeout", False

    def step(self, act78: np.ndarray, is_fallback: bool) -> None:
        if self.teacher_ticks >= self.cfg.max_teacher_ticks:
            raise BudgetSpentSignal()
        if self.teacher_ticks % ACTION_HORIZON == 0:
            self.obs_for_learn.append((self.env.render_ego_rgb(), self.env.state43(), self.env.instruction, len(self.actions_log)))
        exec_act = act78.copy()
        if self.teacher_ticks < self.cfg.taper_ticks and self.root_chunk is not None:
            src = self.root_chunk[min(self.teacher_ticks, ACTION_HORIZON - 1)]
            exec_act = taper_action(src, exec_act, self.teacher_ticks, self.cfg.taper_ticks, snap=self.cfg.snap_fsq_grid)
        prog = self.env.step_50hz(exec_act)
        self.actions_log.append(exec_act)
        self.cids.append(FALLBACK if is_fallback else REPAIR)
        self.teacher_ticks += 1
        self.fallback_ticks += int(is_fallback)
        self.sampled_ticks += int(not is_fallback)
        self.last_teacher_act = exec_act
        if prog.get("success"):
            self.outcome = "success"
            raise EpisodeOverSignal("success")
        if _is_fell(self.env, self.cfg):
            self.fell, self.outcome = True, "fell"
            raise EpisodeOverSignal("fell")
        if self.env.tick >= self.max_ticks:
            self.outcome = "timeout"
            raise EpisodeOverSignal("timeout")


def _restore_to_root(env: Any, root: Root) -> None:
    """Restore simulator, MjModel spatial layout, and StageObserver to `root` bit-exactly."""
    need_reset = (
        getattr(env, "_spatial_seed", root.spatial_seed) != root.spatial_seed
        or (getattr(env, "stage_observer", None) is not None and root.snapshot.observer_state is None)
    )
    if need_reset:
        env.reset(root.spatial_seed)
        replay_actions(env, root.start_snapshot, root.prefix_actions)
        mid = capture_snapshot(env)
        if mid.state_sha256 != root.snapshot.state_sha256:
            nq = int(env.model.nq) if hasattr(env, "model") else len(mid.mj_state)
            q_diff = float(np.max(np.abs(mid.mj_state[1 : 1 + nq] - root.snapshot.mj_state[1 : 1 + nq])))
            if q_diff > 0.05:
                raise RuntimeError(
                    f"Prefix replay diverged at tick {root.tick}: max_qpos_diff={q_diff:.6f} "
                    f"(got {mid.state_sha256[:12]}, expected {root.snapshot.state_sha256[:12]})"
                )
        restore_snapshot(env, root.snapshot)
    else:
        restore_snapshot(env, root.snapshot)


def run_takeover(
    env: Any,
    policy: Any,
    planner: Any,
    run_package: Callable[[Facade], Any],
    root: Root,
    cfg: TeacherConfig,
    *,
    K: dict | None = None,
    exec_steps: int = 10,
    max_ticks: int = 9000,
    ik_solver: Any = None,
) -> TakeoverResult:
    """Restore `root`, execute teacher package, hand back cleanly (0-tick safe), and score learn_loss."""
    _restore_to_root(env, root)
    if ik_solver is None and hasattr(env, "make_ik"):
        ik_solver = env.make_ik()
    marks, notes = {"takeover": env.tick}, []
    root_chunk = None
    if policy is not None:
        r_seed = det_sample_seed(root.ep_seed, STUDENT_STREAM, root.student_query_idx)
        root_chunk = np.asarray(policy.predict(env.render_ego_rgb(), env.state43(), env.instruction, r_seed), dtype=np.float32)

    sess = _TakeoverSession(env, root, cfg, root_chunk, max_ticks)
    selector = IntentSelector(
        policy, cfg, obs_fn=lambda: (env.render_ego_rgb(), env.state43(), env.instruction), ep_seed=root.ep_seed
    )
    motor = HumanoidDojoMotor(env, planner, cfg, step_cb=sess.step, intent=selector, ik_solver=ik_solver)
    facade = Facade(env, motor, K or {}, marks, notes, root.tick)

    ended_in_teacher, error, handback_tick, handback_reason = False, None, None, ""
    try:
        run_package(facade)
        handback_reason = "implicit"
    except HandbackSignal as hb:
        handback_reason = f"explicit: {hb.reason}" if hb.reason else "explicit"
    except BudgetSpentSignal:
        handback_reason = "budget"
    except EpisodeOverSignal:
        ended_in_teacher, handback_reason = True, "episode_end"
    except Exception as exc:
        ended_in_teacher, sess.outcome, handback_reason = True, "error", "error"
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"

    if not ended_in_teacher and error is None:
        handback_tick = env.tick
        marks["handback"] = handback_tick
        sess.outcome, sess.fell = _run_post_handback(
            env, policy, root, cfg, teacher_ticks=sess.teacher_ticks, last_teacher_act=sess.last_teacher_act,
            root_student_chunk=root_chunk, actions_log=sess.actions_log, cids=sess.cids,
            exec_steps=exec_steps, max_ticks=max_ticks,
        )

    cids = [RECOVERY if (ended_in_teacher and sess.teacher_ticks > 0 and error is None and c == REPAIR) else c for c in sess.cids]
    acts_arr = np.stack(sess.actions_log, axis=0) if sess.actions_log else np.zeros((0, ACTION_DIM), dtype=np.float32)
    prog_final = env.view.progress()
    success = bool(prog_final.get("success", False)) and error is None and not sess.fell
    tier = "none" if (error is not None or sess.teacher_ticks == 0) else ("B" if ended_in_teacher else "A")
    learn_samples = [
        (rgb, st, prompt, acts_arr[i0 : i0 + ACTION_HORIZON])
        for rgb, st, prompt, i0 in sess.obs_for_learn[:4]
        if i0 + ACTION_HORIZON <= len(acts_arr)
    ]
    return TakeoverResult(
        success=success, official_score=float(prog_final.get("score", 0.0)), outcome=sess.outcome, fell=sess.fell,
        takeover_tick=root.tick, handback_tick=handback_tick, end_tick=env.tick, tier=tier,
        teacher_ticks=sess.teacher_ticks, fallback_ticks=sess.fallback_ticks, sampled_ticks=sess.sampled_ticks,
        segments=_compress_segments(cids, root.tick), marks=marks, notes=notes,
        actions=acts_arr, controller_ids=np.asarray(cids, dtype=np.int32), error=error,
        handback_reason=handback_reason, learn_loss=_measure_learn_loss(policy, learn_samples, root.ep_seed),
        ledger=selector.ledger, calls=motor.calls,
    )
