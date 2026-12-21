"""Takeover plumbing without physics: segments, Root pickling, the session's taper, budget and episode end (pure)."""

import pickle

import numpy as np
import pytest

from locomani.locoman.teacher import Root, TakeoverResult, TeacherConfig
from locomani.locoman.teacher.handback import (
    FALLBACK,
    HANDBACK,
    RECOVERY,
    REPAIR,
    STUDENT,
    BudgetSpent,
    EpisodeOver,
    Handback,
    Session,
    _student_after,
    segments_of,
)


def test_segments_cover_the_episode_from_tick_zero():
    labels = ["teacher"] * 3 + ["fallback"] * 2 + ["teacher"] + ["handback"] * 2 + ["student"] * 4
    segs = segments_of(labels, 10, "A")
    assert segs == [(STUDENT, 0, 10), (REPAIR, 10, 13), (FALLBACK, 13, 15), (REPAIR, 15, 16), (HANDBACK, 16, 18),
                    (STUDENT, 18, 22)]  # fmt: skip
    assert segments_of(["teacher"] * 2, 5, "B") == [(STUDENT, 0, 5), (RECOVERY, 5, 7)]
    assert segments_of(["handback"], 0, "none") == [(HANDBACK, 0, 1)]
    assert (STUDENT, REPAIR, HANDBACK, RECOVERY, FALLBACK) == (0, 1, 2, 3, 4)


def test_root_pickles_and_result_fields():
    r = Root("Stub/lift_box", 0, "stub", 7, 50, {"any": np.zeros(3)}, "timeout", 1000, {"rule": "alert"})
    back = pickle.loads(pickle.dumps(r))
    assert (back.task, back.tick, back.info) == ("Stub/lift_box", 50, {"rule": "alert"})
    names = set(TakeoverResult.__dataclass_fields__)
    assert {"success", "outcome", "fell", "takeover_tick", "handback_tick", "end_tick", "tier", "teacher_ticks",
            "fallback_ticks", "sampled_ticks", "segments", "marks", "notes", "alerts", "screen", "actions",
            "error", "judge_summary"} <= names  # fmt: skip


def test_control_exceptions_escape_except_exception():
    for exc in (Handback("x"), EpisodeOver(), BudgetSpent()):
        with pytest.raises(BaseException):
            try:
                raise exc
            except Exception:  # a package's broad handler must not swallow them
                pytest.fail("caught by except Exception")


class FakeEnv:
    def __init__(self):
        self.sent = []

    def step(self, a, render_obs=False):
        self.sent.append(np.array(a))
        return None, {"pelvis_tilt_deg": 1.0}, False, None

    def get_zero_oracle_50hz_vec(self):
        return np.zeros(3)


class FakeJudge:
    def __init__(self, stop_at=None):
        self.stop, self.n, self.stop_at = None, 0, stop_at

    def update(self, env):
        self.n += 1
        if self.stop_at is not None and self.n >= self.stop_at:
            self.stop = "success"


class FakeMonitor:
    def __init__(self, alert_at=None):
        self.n, self.alert_at = 0, alert_at

    def update(self, env, judge):
        self.n += 1
        hit = self.alert_at is not None and self.n >= self.alert_at
        return {"alert": hit, "reason": "fall_risk" if hit else None}


def session(cfg=None, judge=None, monitor=None, root=None):
    return Session(FakeEnv(), judge or FakeJudge(), monitor or FakeMonitor(), cfg or TeacherConfig(), tick=100,
                   root_actions=root, history=[])  # fmt: skip


def test_taper_from_the_student_then_labels():
    root = np.zeros((10, 66), np.float32)
    s = session(root=root)
    target = np.r_[np.full(64, 0.5), 1.0, 1.0].astype(np.float32)
    for k in range(7):
        s.step(target, "fallback" if k == 6 else "sampled")
    sent = s.env.sent
    assert sent[0][64] == pytest.approx(1 / 6) and sent[4][64] == pytest.approx(5 / 6)
    assert np.allclose(sent[5], target) and s.tick == 107 and s.t == 7
    assert s.labels == ["teacher"] * 6 + ["fallback"] and len(s.history) == 7


def test_budget_episode_end_and_alerts():
    s = session(cfg=TeacherConfig(max_teacher_ticks=3))
    for _ in range(3):
        s.step(np.zeros(66), "sampled")
    with pytest.raises(BudgetSpent):
        s.step(np.zeros(66), "sampled")
    s = session(judge=FakeJudge(stop_at=2), monitor=FakeMonitor(alert_at=1))
    s.step(np.zeros(66), "sampled")
    with pytest.raises(EpisodeOver):
        s.step(np.zeros(66), "sampled")
    assert s.alerts == [{"tick": 101, "reason": "fall_risk", "phase": "teacher"}]  # deduplicated by reason
    with pytest.raises(Handback):
        s.request_handback("done")


class ChunkPolicy:
    noise_shape = (1, 2)

    def chunk(self, obs, noise):
        return np.zeros((40, 66), np.float32)


def after_handback(judge, alert_at):
    env = FakeEnv()
    env.spec, env._last_obs = {"max_steps_50hz": 1000}, {}
    env.cfg = type("Cfg", (), {"exec_steps": 10})()
    cfg = TeacherConfig(handback_grace=5, taper_ticks=0)
    s = Session(env, judge, FakeMonitor(alert_at=alert_at), cfg, tick=100, history=[])
    s.obs = lambda: {}
    return _student_after(env, judge, ChunkPolicy(), s, None, cfg, None, [], 7), s


def test_a_physical_alert_does_not_stop_the_student_while_the_judge_is_settling():
    out, s = after_handback(FakeJudge(stop_at=40), alert_at=8)
    assert out == "phys_alert" and len(s.actions) == 8  # the alert, after the grace: the student is stopped
    judge = FakeJudge(stop_at=40)
    judge.settling = True  # a placed judge after the official success: a box set down low reads as dropped
    out, s = after_handback(judge, alert_at=8)
    assert out == "success" and len(s.actions) == 40 and s.alerts[0]["reason"] == "fall_risk"
