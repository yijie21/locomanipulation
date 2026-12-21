"""find_root and run_takeover on the stub scene with a standing FakePolicy (needs onnxruntime and the SONIC files)."""

import dataclasses
import pickle

import numpy as np
import pytest

from locomani.locoman.config import LocomanConfig

pytest.importorskip("onnxruntime")
CFG = LocomanConfig()
pytestmark = pytest.mark.skipif(bool(CFG.problems()), reason="SONIC files or the official LocoMan repo missing")
TASK = "Stub/lift_box"


@pytest.fixture(scope="module")
def setup():
    from locomani.locoman import manifest
    from locomani.locoman.env import LocomanEnv
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.policy import FakePolicy
    from locomani.locoman.teacher import TeacherConfig, find_root

    env = LocomanEnv(CFG, TASK, split="stub", render=False)
    student = FakePolicy.standing(env.sonic_ctrl, noise_scale=0.02)
    tc = TeacherConfig()
    env.reset()
    root = find_root(env, StubJudge(env), student, task=TASK, scene_idx=0, split="stub",
                     ep_seed=manifest.seed("test_teacher", 0), cfg=tc)  # fmt: skip
    yield env, student, tc, root
    env.close()


def take(setup, package, mode="full", **overrides):
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.teacher import run_takeover

    env, student, tc, root = setup
    cfg = dataclasses.replace(tc, **overrides)
    env.reset()
    return run_takeover(env, StubJudge(env), student, package, root, cfg, mode=mode)


def test_root_rule_and_pickling(setup):
    _env, _student, tc, root = setup
    assert root is not None and root.student_outcome in ("timeout", "task_failure", "robot_fell")
    assert tc.root_min_tick <= root.tick <= root.student_steps - tc.root_min_tail
    assert root.info["rule"] in ("alert", "stall", "end")
    assert pickle.loads(pickle.dumps(root)).tick == root.tick


def test_the_root_prefix_replays_to_the_root_state(setup):
    from collections import deque

    from locomani.locoman.judge import StubJudge
    from locomani.locoman.rollout import initial_history
    from locomani.locoman.snapshot import capture_snapshot, replay_actions, restore_snapshot, state_hash

    env, _student, _tc, root = setup
    assert root.prefix_actions.shape == (root.tick, 66) and root.prefix_actions.dtype == np.float32
    env.reset()
    s0 = capture_snapshot(env, StubJudge(env), initial_history(env), deque(), 0, 0)
    h = replay_actions(env, s0, root.prefix_actions)
    restore_snapshot(env, root.snapshot)
    assert state_hash(env) == h


def test_arms_home_lowers_raised_arms_and_opens_the_hands(setup):
    """Arms raised 0.40 m ahead with the hands closed (how a student leaves them): back to the planner's standing arms."""
    from locomani.locoman.teacher.motor import LocomanMotor, rot_z

    env, _student, tc, _root = setup
    env.reset()
    me = LocomanMotor(env, None, tc)
    home = np.asarray(me.pe.default_angles[15:], float)
    p, rz = me.pelvis()[0], rot_z(me.yaw())
    assert me.reach("both", [p + rz @ np.array([0.40, s * 0.22, 0.22]) for s in (1.0, -1.0)], None).ok
    me.grip("both")
    raised = float(np.abs(me.joints()[15:] - home).max())
    out = me.arms_home()
    assert raised > 0.5 and out.ok, (raised, out.why)
    assert float(np.abs(me.joints()[15:] - home).max()) <= tc.motor.arms_home_tol
    assert out.info["swing_deg"] > 30.0 and out.info["waist_err_deg"] < 5.0
    assert max(env.hand_closure()) < 0.1
    assert not out.info["fell"] and out.info["tilt_max_deg"] < 10.0 and out.t1 - out.t0 < 150
    assert me.walk_to(me.pelvis()[0][:2] + rz[:2, 0] * 0.3, me.yaw()).ok  # and a walk starts from it


def test_a_turned_reach_from_palms_at_the_chest_is_solved_as_from_standing_arms(setup):
    """Palms pulled back to the chest by a free reach (elbows past a right angle), then a reach with a palm rotation:
    `folded_start`, the palms get there and the robot stands. The same reach from hanging arms does not set it."""
    from locomani.locoman.teacher.motor import ELBOWS, LocomanMotor, rot_z

    env, _student, tc, _root = setup
    outs = {}
    for start in ("hanging", "tucked"):
        env.reset()
        me = LocomanMotor(env, None, tc)
        p, rz = me.pelvis()[0], rot_z(me.yaw())
        if start == "tucked":
            assert me.reach("both", [p + rz @ np.array([0.12, s * 0.26, 0.20]) for s in (1.0, -1.0)], None).ok
            assert float(me.joints()[ELBOWS].max()) < np.radians(5.0)
        outs[start] = me.reach("both", [p + rz @ np.array([0.36, s * 0.32, 0.17]) for s in (1.0, -1.0)], (rz, rz))
    assert outs["hanging"].info["folded_start"] is False and outs["tucked"].info["folded_start"] is True
    for out in outs.values():
        assert out.ok and not out.info["fell"] and out.info["tilt_max_deg"] < 15.0, (out.why, out.info)


def test_a_reach_without_a_settle_ends_with_its_last_leg(setup):
    """`reach(settle=0)`: no wait for the palms and no correction; the default waits `reach_settle_s` at most."""
    from locomani.locoman.teacher.motor import FPS, LocomanMotor, rot_z

    env, _student, tc, _root = setup
    took = {}
    for settle in (0.0, None):
        env.reset()
        me = LocomanMotor(env, None, tc)
        p, rz = me.pelvis()[0], rot_z(me.yaw())
        out = me.reach("both", [p + rz @ np.array([0.40, s * 0.22, 0.22]) for s in (1.0, -1.0)], None, settle=settle)
        took[settle] = out.t1 - out.t0
        assert out.info["corrections"] == 0 if settle == 0.0 else out.ok
    assert 15 <= took[None] - took[0.0] <= int(FPS * tc.motor.reach_settle_s) + 10, took


def test_immediate_handback_is_tier_none(setup):
    res = take(setup, lambda env: env.handback("nothing to do"))
    t = setup[3].tick
    assert (res.tier, res.teacher_ticks, res.handback_tick, res.takeover_tick) == ("none", 0, t, t)
    assert res.handback_reason == "explicit: nothing to do"
    assert res.segments[0] == (0, 0, t) and res.segments[1][0] == 2 and res.end_tick > t


def test_implicit_handback_labels_and_screen_mode(setup):
    def hold(env):
        env.mark("start")
        env.me.hold(0.5)
        env.note("held")
        return {"held": True}

    res = take(setup, hold)
    t = setup[3].tick
    assert (res.tier, res.handback_reason, res.teacher_ticks, res.handback_tick) == ("A", "implicit", 25, t + 25)
    assert res.segments[1][1:] == (t, t + 25) and res.segments[1][0] in (1, 4)
    assert res.segments[2] == (2, t + 25, t + 25 + 40) or res.end_tick < t + 25 + 40
    assert res.marks == {"start": t} and res.notes == ["held"] and res.package_return == {"held": True}
    assert res.actions.shape == (res.end_tick - t, 66) and res.actions.dtype == np.float32
    scr = take(setup, hold, mode="screen")
    assert scr.outcome == "screen" and scr.end_tick == t + 25 and scr.screen["ticks"] == 25
    assert np.array_equal(scr.actions, res.actions[:25])  # deterministic from the same root


def test_budget_and_error(setup):
    res = take(setup, lambda env: env.me.hold(5.0), max_teacher_ticks=30)
    assert (res.handback_reason, res.teacher_ticks, res.tier) == ("budget", 30, "A")

    def broken(env):
        env.me.hold(0.1)
        raise RuntimeError("broken package")

    res = take(setup, broken)
    assert res.tier == "none" and res.outcome == "error" and not res.success and "broken package" in res.error
