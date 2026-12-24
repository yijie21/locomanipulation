"""The solo takeover: the teacher finishes the episode itself from the root of a student failure. Nothing is handed back.

`find_root(env, judge, policy, ...)` is the handback mode's `find_root` (the same student run from reset, the same root)
with a `FailureTracker` watching every tick: the root's `info["failure"]` is the record of how the student failed
(failure.py: the class and the object's events).

`run_solo(env, judge, policy, run_package, root, cfg, mode=..., failure=...)` restores the root (its snapshot carries
the judge clone) and runs `run_package(facade)`:

  * the first `taper_ticks` ticks crossfade from the student's root chunk into the teacher's actions (one student
    query, as in the handback mode; a root whose queue still holds that many actions asks nothing);
  * every teacher token is encoded from the motor's own reference: the student is not sampled. The four blocks stay
    (`env.blocks`: they execute a student sample), their ticks counted apart (`block_ticks`);
  * the package ends by returning ("returned"), when the teacher budget (`max_teacher_ticks`) is spent ("budget"),
    when the judge stops the episode ("episode_end": success, a fall, the task's failure or the official episode
    clock) or by raising ("error": success False);
  * mode "full": after "returned" or "budget" the harness keeps the motor's reference (`motor.tick()`, no new plan;
    the hands as they are) until the judge stops: the strict judge needs the object at rest for a second after the
    package's last move, and the clock ends an episode that never gets there. Those ticks are labelled "hold".
    mode "screen": the episode stops where the package ended, with `screen` filled (level 1).

The result is a `SoloResult`, a `TakeoverResult` (so the bed's row, the harvest and the dataset read it as they read a
handback takeover) in which `handback_tick` is always None, `tier` is "B" when the package ran at least one tick and
did not raise (else "none"), `teacher_ticks` counts the package's ticks (encoded + block; hold ticks apart),
`sampled_ticks` the block ticks, `fallback_ticks` 0 (nothing is sampled, so nothing falls back) and
`handback_reason` holds how the package ended. Segments: (student, 0, takeover) and (recovery, takeover, end): every
frame from the takeover on is the teacher's, hold included, with one controller id, so the dataset weighs them alike
and cuts no chunk between them. `teacher_failure` classes the teacher's own part the way the student's failure is
classed (from the takeover tick on; empty on a success).
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field

import numpy as np

from locomani.locoman.solo.failure import FailureTracker
from locomani.locoman.teacher import handback as HB
from locomani.locoman.teacher.config import TeacherConfig
from locomani.locoman.teacher.handback import RECOVERY, STUDENT, BudgetSpent, EpisodeOver, Root, Session, TakeoverResult
from locomani.locoman.teacher.intent import taper

MODES = ("full", "screen")
ENDS = ("returned", "budget", "episode_end", "error")
LABELS = ("teacher", "block", "hold")


@dataclass
class SoloResult(TakeoverResult):
    end: str = ""  # how the package ended: one of ENDS
    return_tick: int | None = None  # the episode tick at which the package ended
    block_ticks: int = 0  # package ticks executed by a block (a student sample)
    hold_ticks: int = 0  # ticks the harness held after the package ended
    student_failure: dict = field(default_factory=dict)  # failure.py's record of the student's failing run
    teacher_failure: dict = field(default_factory=dict)  # the same record of the teacher's part; {} on a success


class SoloSession(Session):
    """A takeover's stepper without a handback: package ticks ("teacher", "block") and the harness's hold ticks."""

    def __init__(self, env, judge, monitor, cfg: TeacherConfig, *, tick: int, root_actions=None, history=None):
        super().__init__(env, judge, monitor, cfg, tick=tick, root_actions=root_actions, history=history)
        self.holding = False
        self.package_ticks = 0
        self.tracker = FailureTracker(env)

    def _advance(self, action, label: str, mask=None) -> None:
        super()._advance(action, label, mask)
        self.tracker.update(self.env, self.judge)

    def step(self, action, kind: str, mask=None) -> None:
        """One tick. Raises EpisodeOver when the judge stops and, for a package tick, BudgetSpent past the budget."""
        if self.judge.stop is not None:
            raise EpisodeOver()
        if not self.holding and self.package_ticks >= self.cfg.max_teacher_ticks:
            raise BudgetSpent()
        a = np.asarray(action, dtype=np.float32)
        if self.root_actions is not None and self.t < min(self.cfg.taper_ticks, len(self.root_actions)):
            a = taper(self.root_actions[self.t], a, self.t, self.cfg.taper_ticks)
        self._advance(a, "hold" if self.holding else "block" if kind == "block" else "teacher", mask)
        self.t += 1
        self.package_ticks += not self.holding
        if self.judge.stop is not None:
            raise EpisodeOver()


class _Watch:
    """find_root's observer: a FailureTracker built at the first tick (after the env's reset)."""

    def __init__(self) -> None:
        self.tracker: FailureTracker | None = None

    def __call__(self, env, judge) -> None:
        if self.tracker is None:
            self.tracker = FailureTracker(env)
        self.tracker.update(env, judge)


def find_root(env, judge, policy, *, task: str, scene_idx: int, split: str, ep_seed: int, risk=None,
              cfg: TeacherConfig | None = None) -> Root | None:  # fmt: skip
    """The handback mode's `find_root` (same student run, same root), the root's `info["failure"]` the record of how
    the student failed. None when the student succeeds."""
    watch = _Watch()
    root = HB.find_root(env, judge, policy, task=task, scene_idx=scene_idx, split=split, ep_seed=ep_seed, risk=risk,
                        cfg=cfg, observe=watch)  # fmt: skip
    if root is not None and watch.tracker is not None:
        root.info["failure"] = watch.tracker.record(env)
    return root


def run_solo(env, judge, policy, run_package, root, cfg: TeacherConfig | None = None, *, mode: str = "full",
             failure: dict | None = None, risk=None, planner=None, K: dict | None = None) -> SoloResult:  # fmt: skip
    """Restore `root`, run the package to its end, hold until the judge stops ("full") or stop there ("screen").
    `failure`: the student's failure record for `env.view.failure()` (default: the root's `info["failure"]`). `risk`
    is accepted for the handback mode's signature and not used. Module doc."""
    from locomani.locoman.manifest import seed
    from locomani.locoman.monitor import PhysicalMonitor, has_valid_progress
    from locomani.locoman.snapshot import restore_snapshot
    from locomani.locoman.solo.facade import SoloFacade, SoloView
    from locomani.locoman.teacher import screen as SC
    from locomani.locoman.teacher.blocks import Blocks
    from locomani.locoman.teacher.intent import IntentSelector
    from locomani.locoman.teacher.motor import LocomanMotor

    cfg = cfg or TeacherConfig()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    j, hist, queue, query_idx, tick = restore_snapshot(env, root.snapshot)
    judge = j if j is not None else judge
    takeover = int(tick)
    student_failure = dict(failure if failure is not None else (root.info or {}).get("failure") or {})
    monitor = PhysicalMonitor(env)
    start_phys = monitor.update(env, judge)
    start = SC.state_of(env, judge)
    root_actions = (
        HB._student_root_actions(env, policy, root, queue, query_idx, cfg.taper_ticks) if cfg.taper_ticks else None
    )
    session = SoloSession(env, judge, monitor, cfg, tick=takeover, root_actions=root_actions, history=hist)
    # the blocks' sampler: it asks the student only when a block is called
    intent = IntentSelector(policy, cfg, obs=session.obs, ep_seed=seed(root.ep_seed, takeover, "teacher"))
    error = package_return = None
    end = ""
    motor = None
    try:
        motor = LocomanMotor(env, None, cfg, step=session.step, planner=planner)  # no intent: every token is encoded
        view = SoloView(env, lambda: session.judge, motor, failure=student_failure, contacts=session.tracker.contacts)
        blocks = Blocks(motor, intent, planner=planner)
        instruction = str(env.spec.get("prompt", ""))
        facade = SoloFacade(session, motor, view, blocks, task=root.task, instruction=instruction, K=K)
        ret = run_package(facade)
        package_return = ret if isinstance(ret, dict) else None
        end = "returned"
    except BudgetSpent:
        end = "budget"
    except EpisodeOver:
        end = "episode_end"
    except Exception:  # noqa: BLE001 - a package error ends the episode as a row with `error`
        error = traceback.format_exc()[-2000:]
        end = "error"
    return_tick = int(session.tick)

    state = SC.state_of(env, judge)
    valid = has_valid_progress(start_phys["metrics"], session.phys["metrics"]) if session.t else None
    fell_now = bool(env.check_fall()[0]) or judge.stop == "robot_fell"
    screen = SC.level1(
        start, state, alerts=session.alerts, tilt_max_deg=session.tilt_max, fell=fell_now, valid_progress=valid
    )
    screen["end"] = end

    if error is None and judge.stop is None and mode == "full" and motor is not None:
        session.holding = True
        try:
            while True:
                motor.tick()
        except EpisodeOver:
            pass
        except Exception:  # noqa: BLE001 - the hold is the harness's: its failure is the row's error too
            error = traceback.format_exc()[-2000:]

    outcome = judge.stop
    if error is not None:
        outcome = "error"
    elif judge.stop is None:
        outcome = "screen" if mode == "screen" else "max_ticks"
    labels = session.labels
    success = judge.stop == "success" and error is None
    package_ticks = int(session.package_ticks)
    return SoloResult(
        success=success,
        outcome=str(outcome),
        fell=judge.stop == "robot_fell" or bool(env.check_fall()[0]),
        takeover_tick=takeover,
        handback_tick=None,
        end_tick=int(session.tick),
        tier="B" if package_ticks > 0 and error is None else "none",
        teacher_ticks=package_ticks,
        fallback_ticks=0,
        sampled_ticks=sum(lab == "block" for lab in labels),
        segments=segments_of(takeover, int(session.tick)),
        marks=dict(session.marks),
        notes=list(session.notes),
        alerts=list(session.alerts),
        screen=screen,
        actions=np.stack(session.actions) if session.actions else None,
        error=error,
        handback_reason=end,
        masks=np.stack(session.masks) if session.masks else None,
        labels=list(labels),
        ledger=list(intent.ledger),
        calls=list(motor.calls) if motor is not None else [],
        package_return=package_return,
        judge_summary=dict(judge.summary()) if hasattr(judge, "summary") else {},
        end=end,
        return_tick=return_tick,
        block_ticks=sum(lab == "block" for lab in labels),
        hold_ticks=sum(lab == "hold" for lab in labels),
        student_failure=student_failure,
        teacher_failure={} if success else session.tracker.record(env),
    )


def segments_of(takeover_tick: int, end_tick: int) -> list:
    """The episode's controller segments: the student to the takeover, the teacher (recovery) from there to the end."""
    out = [(STUDENT, 0, int(takeover_tick))] if takeover_tick > 0 else []
    if end_tick > takeover_tick:
        out.append((RECOVERY, int(takeover_tick), int(end_tick)))
    return out
