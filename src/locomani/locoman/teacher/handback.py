"""Takeover and handback: the root of a student failure, the teacher's control, the handback and the row's labels.

`find_root(env, judge, policy, ...)` runs the student from reset with the rollout's deterministic noise
(`det_diffusion_noise(seed(ep_seed, 0), query, ..., "student")`, as `rollout.run_student`) and a snapshot at every
query. A success returns None. Otherwise the takeover root is chosen by `risk.select_takeover_root` over the query
records (risk model given) or by the privileged rule: the first physical-monitor alert or the first stall of the
judge's progress (`stall_ticks` without a new stage or a higher normalized score), whichever comes first (the episode
end when neither), minus `root_rewind` ticks, at least `root_min_tick`, and at least `root_min_tail` ticks before the
end (else end - `root_rewind`); the root is the last query snapshot at or before that tick. The root keeps the
student's actions up to it (`prefix_actions`): a fresh student query from the start would not retrace them exactly
(snapshot module doc).

`run_takeover(env, judge, policy, run_package, root, cfg, mode=...)` restores the root (its snapshot carries the judge
clone; the `judge` argument is used only when the root has no snapshot judge) and runs `run_package(facade)`:

  * the first `taper_ticks` teacher ticks crossfade from the student's root chunk (the chunk `run_student` would
    sample from the root) into the teacher's actions;
  * the package hands back by `facade.handback`, by returning, or when the teacher budget (`max_teacher_ticks`) runs
    out (a forced handback); an exception in the package ends the episode with `error` and success False;
  * mode "full": the student continues from the handback tick with noise `seed(ep_seed, handback tick)`; the first
    `taper_ticks` ticks crossfade from the motor's held reference into the student's actions; the first
    `handback_label_ticks` student ticks are labelled handback; after `handback_grace` ticks the student is stopped
    on a physical alert ("phys_alert"; not while the judge is `settling`, judge module doc) or, with a risk model, on
    risk >= max(risk_hi, start risk + risk_jump) ("risk_stop"). mode "screen": the episode stops at the handback point
    with `screen` filled.

Tier: "B" when the episode ended while the teacher had control, "A" when the package handed back after at least one
teacher tick, "none" otherwise (no teacher tick, or an error). Segment controllers: 0 student, 1 teacher repair
(tier A), 2 handback, 3 teacher recovery (tier B), 4 fallback tokens; segments cover the episode from tick 0.
"""

from __future__ import annotations

import traceback
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from locomani.locoman.teacher.config import TeacherConfig
from locomani.locoman.teacher.intent import taper

STUDENT, REPAIR, HANDBACK, RECOVERY, FALLBACK = 0, 1, 2, 3, 4
MODES = ("full", "screen")


@dataclass
class Root:
    task: str
    scene_idx: int
    split: str
    ep_seed: int
    tick: int
    snapshot: object  # snapshot.FullSnapshot at a query boundary
    student_outcome: str
    student_steps: int
    info: dict = field(default_factory=dict)  # how the root was chosen
    # the student's actions from find_root's start tick to the root, (tick - start, 66) float32: replaying them from
    # the start snapshot reaches the root's state exactly (snapshot.replay_actions); None in roots made before them
    prefix_actions: np.ndarray | None = None


@dataclass
class TakeoverResult:
    success: bool
    outcome: str  # the judge's stop, or "screen", "risk_stop", "phys_alert", "error"
    fell: bool
    takeover_tick: int
    handback_tick: int | None
    end_tick: int
    tier: str  # "A", "B" or "none"
    teacher_ticks: int
    fallback_ticks: int
    sampled_ticks: int
    segments: list  # [(controller_id, t0, t1)], episode ticks
    marks: dict
    notes: list
    alerts: list
    screen: dict | None
    actions: np.ndarray | None  # (T, 66) float32 from takeover to end
    error: str | None = None
    handback_reason: str = ""  # "explicit: ...", "implicit", "budget", "episode_end", "error"
    masks: np.ndarray | None = None  # (T, 66) supervision mask (blocks), aligned with actions
    labels: list = field(default_factory=list)  # per action: teacher / fallback / handback / student
    ledger: list = field(default_factory=list)  # intent decisions
    calls: list = field(default_factory=list)  # the motor's primitive and block calls
    package_return: dict | None = None
    learn_loss: float | None = None
    judge_summary: dict = field(default_factory=dict)  # the judge's `summary()` at the episode's end


class Handback(BaseException):  # BaseException: a package's `except Exception` must not swallow it
    def __init__(self, reason: str = ""):
        super().__init__(reason)
        self.reason = reason


class EpisodeOver(BaseException):
    pass


class BudgetSpent(BaseException):
    pass


class Session:
    """One takeover's stepper: taper, env step, judge, monitor and per-tick records."""

    def __init__(self, env, judge, monitor, cfg: TeacherConfig, *, tick: int, root_actions=None, history=None):
        self.env, self.judge, self.monitor, self.cfg = env, judge, monitor, cfg
        self.t = 0
        self.tick = int(tick)
        self.root_actions = root_actions
        self.history = history
        self.actions: list[np.ndarray] = []
        self.labels: list[str] = []
        self.masks: list[np.ndarray] = []
        self.marks: dict = {}
        self.notes: list[str] = []
        self.alerts: list[dict] = []
        self.tilt_max = 0.0
        self.fresh = True
        self.phys = {"alert": False, "reason": None}
        self.last_reason = None

    def obs(self):
        if not self.fresh:
            self.env._last_obs = self.env.get_gr00t_obs()
            self.fresh = True
        return self.env._last_obs

    def request_handback(self, reason: str):
        raise Handback(reason)

    def _advance(self, action, label: str, mask=None) -> None:
        env = self.env
        a = np.asarray(action, dtype=np.float32).reshape(66)
        _obs, info, _done, _out = env.step(a, render_obs=False)
        self.fresh = False
        self.judge.update(env)
        self.phys = self.monitor.update(env, self.judge)
        if self.history is not None:
            self.history.append(env.get_zero_oracle_50hz_vec())
        self.actions.append(a)
        self.labels.append(label)
        self.masks.append(np.ones(66, np.float32) if mask is None else np.asarray(mask, np.float32))
        self.tick += 1
        self.tilt_max = max(self.tilt_max, float(info["pelvis_tilt_deg"]))
        reason = self.phys["reason"]
        if reason is not None and reason != self.last_reason:
            self.alerts.append(dict(tick=self.tick, reason=reason, phase=label))
        self.last_reason = reason

    def step(self, action, kind: str, mask=None) -> None:
        """One teacher tick (`kind`: sampled, fallback or block). Raises BudgetSpent past the budget and EpisodeOver
        when the judge stops."""
        if self.judge.stop is not None:
            raise EpisodeOver()
        if self.t >= self.cfg.max_teacher_ticks:
            raise BudgetSpent()
        a = np.asarray(action, dtype=np.float32)
        if self.root_actions is not None and self.t < min(self.cfg.taper_ticks, len(self.root_actions)):
            a = taper(self.root_actions[self.t], a, self.t, self.cfg.taper_ticks)
        self._advance(a, "fallback" if kind == "fallback" else "teacher", mask)
        self.t += 1
        if self.judge.stop is not None:
            raise EpisodeOver()


def segments_of(labels, takeover_tick: int, tier: str) -> list:
    teacher_id = RECOVERY if tier == "B" else REPAIR
    ids = {"teacher": teacher_id, "fallback": FALLBACK, "handback": HANDBACK, "student": STUDENT}
    out = [[STUDENT, 0, int(takeover_tick)]] if takeover_tick > 0 else []
    for i, lab in enumerate(labels):
        c, t = ids[lab], takeover_tick + i
        if out and out[-1][0] == c and out[-1][2] == t:
            out[-1][2] = t + 1
        else:
            out.append([c, t, t + 1])
    return [tuple(s) for s in out]


def _student_root_actions(env, policy, root, queue, query_idx: int, n: int):
    """The first n actions `run_student` would execute from the root (its queue, then its next chunk)."""
    from locomani.locoman.manifest import seed
    from locomani.locoman.snapshot import det_diffusion_noise

    acts = [np.asarray(a, np.float32) for a in list(queue)[:n]]
    if len(acts) < n:
        noise = det_diffusion_noise(seed(root.ep_seed, root.tick), query_idx, policy.noise_shape, "student")
        obs = env._last_obs if env._last_obs is not None else env.get_gr00t_obs()
        chunk = np.asarray(policy.chunk(obs, noise), dtype=np.float32)
        acts += list(chunk[: n - len(acts)])
    return np.stack(acts) if acts else None


def _verifier(env, cfg):
    """Roll a sample and the intended actions out from a snapshot; compare where the pelvis and wrists end up."""
    from locomani.locoman.snapshot import integration

    def check(sample, intended):
        import mujoco

        snap, integ, obs = env.take_snapshot(), integration(env), env._last_obs
        ends = []
        for acts in (sample, intended):
            for a in acts:
                env.step(np.asarray(a, np.float32), render_obs=False)
            d = env.mjData
            ends.append(np.stack([d.xpos[env._pelvis_id], d.xpos[env._lw_id], d.xpos[env._rw_id]]).copy())
            env.restore_snapshot(snap)
            mujoco.mj_setState(env.mjModel, env.mjData, integ, mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(env.mjModel, env.mjData)
            env._last_obs = obs
        gap = float(np.linalg.norm(ends[0] - ends[1], axis=1).max())
        return dict(ok=gap <= cfg.verify_tol, gap_m=gap)

    return check


def run_takeover(env, judge, policy, run_package, root, cfg: TeacherConfig | None = None, *, mode: str = "full",
                 risk=None, planner=None, K: dict | None = None) -> TakeoverResult:  # fmt: skip
    """Restore `root`, run the package from there, hand back, finish ("full") or screen ("screen"). Module doc."""
    from locomani.locoman.manifest import seed
    from locomani.locoman.monitor import PhysicalMonitor, has_valid_progress
    from locomani.locoman.snapshot import det_diffusion_noise, restore_snapshot
    from locomani.locoman.teacher import screen as SC
    from locomani.locoman.teacher.blocks import Blocks
    from locomani.locoman.teacher.facade import Facade, TruthView
    from locomani.locoman.teacher.intent import IntentSelector
    from locomani.locoman.teacher.motor import LocomanMotor

    cfg = cfg or TeacherConfig()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    j, hist, queue, query_idx, tick = restore_snapshot(env, root.snapshot)
    judge = j if j is not None else judge
    takeover = int(tick)
    monitor = PhysicalMonitor(env)
    start_phys = monitor.update(env, judge)
    start = SC.state_of(env, judge)
    root_actions = (
        _student_root_actions(env, policy, root, queue, query_idx, cfg.taper_ticks) if cfg.taper_ticks else None
    )
    session = Session(env, judge, monitor, cfg, tick=takeover, root_actions=root_actions, history=hist)
    intent = IntentSelector(policy, cfg, obs=session.obs, ep_seed=seed(root.ep_seed, takeover, "teacher"),
                            verifier=_verifier(env, cfg) if cfg.verify_rollout else None)  # fmt: skip
    error = package_return = None
    reason = ""
    motor = None
    try:
        motor = LocomanMotor(env, intent, cfg, step=session.step, planner=planner)
        view = TruthView(env, lambda: session.judge, motor)
        blocks = Blocks(motor, intent, planner=planner)
        facade = Facade(session, motor, view, blocks, task=root.task, instruction=str(env.spec.get("prompt", "")), K=K)
        ret = run_package(facade)
        package_return = ret if isinstance(ret, dict) else None
        reason = "implicit"
    except Handback as h:
        reason = f"explicit: {h.reason}" if h.reason else "explicit"
    except BudgetSpent:
        reason = "budget"
    except EpisodeOver:
        reason = "episode_end"
    except Exception:  # noqa: BLE001 - a package error ends the episode as a row with `error`
        error = traceback.format_exc()[-2000:]
        reason = "error"
    teacher_ticks = session.t
    if error is not None:
        tier = "none"
    elif reason == "episode_end":
        tier = "B" if teacher_ticks > 0 else "none"
    else:
        tier = "A" if teacher_ticks > 0 else "none"
    handback_tick = session.tick if tier == "A" or (tier == "none" and error is None and judge.stop is None) else None

    end = SC.state_of(env, judge)
    valid = has_valid_progress(start_phys["metrics"], session.phys["metrics"]) if teacher_ticks else None
    fell_now = bool(env.check_fall()[0]) or judge.stop == "robot_fell"
    screen = SC.level1(
        start, end, alerts=session.alerts, tilt_max_deg=session.tilt_max, fell=fell_now, valid_progress=valid
    )
    screen["handback_reason"] = reason
    noise_seed = seed(root.ep_seed, session.tick)
    if risk is not None and judge.stop is None and error is None:
        try:
            noise = det_diffusion_noise(noise_seed, 0, policy.noise_shape, "student")
            screen.update(SC.level2(env, judge, policy, risk, hist, noise=noise))
        except Exception as exc:  # noqa: BLE001 - level 2 is advisory
            screen["level2_error"] = repr(exc)[:200]

    outcome = judge.stop
    if error is not None:
        outcome = "error"
    elif judge.stop is None and handback_tick is not None:
        if mode == "screen":
            outcome = "screen"
        else:
            outcome = _student_after(env, judge, policy, session, motor, cfg, risk, hist, noise_seed)
    elif judge.stop is None:
        outcome = "screen" if mode == "screen" else "max_ticks"

    labels = session.labels
    actions = np.stack(session.actions) if session.actions else None
    masks = np.stack(session.masks) if session.masks else None
    return TakeoverResult(
        success=judge.stop == "success" and error is None,
        outcome=str(outcome),
        fell=judge.stop == "robot_fell" or bool(env.check_fall()[0]),
        takeover_tick=takeover,
        handback_tick=handback_tick,
        end_tick=int(session.tick),
        tier=tier,
        teacher_ticks=teacher_ticks,
        fallback_ticks=sum(lab == "fallback" for lab in labels),
        sampled_ticks=sum(lab == "teacher" for lab in labels),
        segments=segments_of(labels, takeover, tier),
        marks=dict(session.marks),
        notes=list(session.notes),
        alerts=list(session.alerts),
        screen=screen,
        actions=actions,
        error=error,
        handback_reason=reason,
        masks=masks,
        labels=list(labels),
        ledger=list(intent.ledger),
        calls=list(motor.calls) if motor is not None else [],
        package_return=package_return,
        judge_summary=dict(judge.summary()) if hasattr(judge, "summary") else {},
    )


def _student_after(env, judge, policy, session, motor, cfg, risk, hist, stream_seed) -> str:
    """The student from the handback tick to the episode end (or a grace stop); returns the outcome."""
    from locomani.locoman.rollout import student_exec_steps
    from locomani.locoman.snapshot import det_diffusion_noise

    exec_steps = student_exec_steps(env)
    queue: deque = deque()
    query = 0
    k = 0
    start_risk = None
    max_steps = float(env.spec["max_steps_50hz"])
    while judge.stop is None:
        if not queue:
            obs = session.obs()
            noise = det_diffusion_noise(stream_seed, query, policy.noise_shape, "student")
            chunk = np.asarray(policy.chunk(obs, noise), dtype=np.float32)
            if chunk.shape != (40, 66) or not np.isfinite(chunk).all():
                raise ValueError(f"policy returned an invalid chunk {chunk.shape}")
            if risk is not None:
                feats = policy.features(obs, chunk)
                if feats and "vis_tokens" in feats:
                    r = float(risk.predict_risk(feats["vis_tokens"], np.stack(hist).astype(np.float32), chunk,
                                                judge.completed_steps, judge.total_steps, session.tick / max_steps))  # fmt: skip
                    start_risk = r if start_risk is None else start_risk
                    if k >= cfg.handback_grace and r >= max(cfg.risk_hi, start_risk + cfg.risk_jump):
                        return "risk_stop"
            queue.extend(chunk[:exec_steps])
            query += 1
        a = queue.popleft()
        if k < cfg.taper_ticks and motor is not None:  # from the motor's held reference into the student
            a = taper(motor.live_action(ahead=k), a, k, cfg.taper_ticks)
        label = "handback" if k < cfg.handback_label_ticks else "student"
        session._advance(a, label)
        k += 1
        settling = bool(getattr(judge, "settling", False))  # a box set down low reads as dropped: let the judge decide
        if judge.stop is None and k >= cfg.handback_grace and session.phys["alert"] and not settling:
            return "phys_alert"
    return judge.stop


def find_root(env, judge, policy, *, task: str, scene_idx: int, split: str, ep_seed: int, risk=None,
              cfg: TeacherConfig | None = None, observe=None) -> Root | None:  # fmt: skip
    """The student's failure from reset and its takeover root, or None when the student succeeds. Module doc.
    `observe(env, judge)`, when given, is called after every tick of the student's run (the solo mode's failure
    tracker); it changes nothing here."""
    from locomani.locoman.judge import judge_class
    from locomani.locoman.manifest import seed
    from locomani.locoman.monitor import PhysicalMonitor
    from locomani.locoman.rollout import initial_history, student_exec_steps
    from locomani.locoman.snapshot import capture_snapshot, det_diffusion_noise

    cfg = cfg or TeacherConfig()
    exec_steps = student_exec_steps(env)
    if judge is None or env.step_50hz != 0:
        env.reset()
        judge = judge_class(env)(env)
    monitor = PhysicalMonitor(env)
    hist = initial_history(env)
    queue: deque = deque()
    query, tick = 0, int(env.step_50hz)
    stream_seed = seed(ep_seed, tick)
    snaps: dict[int, object] = {}
    records: list[dict] = []
    phys = {"alert": False, "reason": None}
    alert = stall = None
    best, best_tick = (judge.completed_steps, float(judge.r.get("normalized_score", 0.0))), tick
    start_tick = tick
    actions: list[np.ndarray] = []
    max_steps = float(env.spec["max_steps_50hz"])
    while judge.stop is None:
        if not queue:
            snaps[tick] = capture_snapshot(env, judge, hist, queue, query, tick)
            obs = env._last_obs if env._last_obs is not None else env.get_gr00t_obs()
            noise = det_diffusion_noise(stream_seed, query, policy.noise_shape, "student")
            chunk = np.asarray(policy.chunk(obs, noise), dtype=np.float32)
            rec = dict(tick=tick, phys_alert=bool(phys["alert"]), risk=0.0)
            if risk is not None:
                feats = policy.features(obs, chunk)
                if feats and "vis_tokens" in feats:
                    rec["risk"] = float(risk.predict_risk(feats["vis_tokens"], np.stack(hist).astype(np.float32), chunk,
                                                          judge.completed_steps, judge.total_steps, tick / max_steps))  # fmt: skip
            records.append(rec)
            queue.extend(chunk[:exec_steps])
            query += 1
        a = queue.popleft()
        actions.append(np.asarray(a, dtype=np.float32))
        env.step(a, render_obs=not queue)
        judge.update(env)
        tick += 1
        hist.append(env.get_zero_oracle_50hz_vec())
        phys = monitor.update(env, judge)
        if observe is not None:
            observe(env, judge)
        if phys["alert"] and alert is None:
            alert = (tick, phys["reason"])
        prog = (judge.completed_steps, float(judge.r.get("normalized_score", 0.0)))
        if prog > best:
            best, best_tick = prog, tick
        if stall is None and tick - best_tick >= cfg.stall_ticks:
            stall = tick
    if judge.stop == "success":
        return None
    end = tick
    info: dict = dict(
        end_tick=end, alert=None if alert is None else dict(tick=alert[0], reason=alert[1]), stall_tick=stall
    )
    if risk is not None:
        idx, rinfo = risk.select_takeover_root(records, risk_hi=cfg.risk_hi, min_tick=cfg.root_min_tick,
                                               risk_jump=cfg.risk_jump, rewind_ticks=cfg.root_rewind,
                                               min_tail=cfg.root_min_tail, end_tick=end)  # fmt: skip
        want = int(records[idx]["tick"])
        info.update(rule="risk", **{k: v for k, v in rinfo.items()})
    else:
        triggers = [t for t in (alert[0] if alert else None, stall) if t is not None]
        t_alert = min(triggers) if triggers else end
        want = max(t_alert - cfg.root_rewind, cfg.root_min_tick)
        rule = "alert" if alert and t_alert == alert[0] else "stall" if stall == t_alert else "terminal"
        if end - want < cfg.root_min_tail:
            want, rule = max(cfg.root_min_tick, end - cfg.root_rewind), rule + "+tail_guard"
        info.update(rule=rule, t_alert=t_alert)
    root_tick = max((t for t in snaps if t <= want), default=min(snaps))
    info["want_tick"] = want
    prefix = actions[: root_tick - start_tick]
    prefix_actions = np.stack(prefix) if prefix else np.zeros((0, 66), np.float32)
    return Root(
        task=task,
        scene_idx=int(scene_idx),
        split=str(split),
        ep_seed=int(ep_seed),
        tick=int(root_tick),
        snapshot=snaps[root_tick],
        student_outcome=str(judge.stop),
        student_steps=int(end),
        info=info,
        prefix_actions=prefix_actions,
    )
