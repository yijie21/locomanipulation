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
