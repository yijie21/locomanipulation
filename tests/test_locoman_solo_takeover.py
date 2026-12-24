"""The solo mode's find_root and run_solo on the stub scene with a standing FakePolicy (needs onnxruntime and SONIC)."""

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
    from locomani.locoman import manifest, solo
    from locomani.locoman.env import LocomanEnv
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.policy import FakePolicy

    env = LocomanEnv(CFG, TASK, split="stub", render=False)
    student = FakePolicy.standing(env.sonic_ctrl, noise_scale=0.02)
    tc = solo.TeacherConfig()
    env.reset()
    root = solo.find_root(env, StubJudge(env), student, task=TASK, scene_idx=0, split="stub",
                          ep_seed=manifest.seed("test_solo", 0), cfg=tc)  # fmt: skip
    yield env, student, tc, root
    env.close()


def take(setup, package, mode="full", **kw):
    from locomani.locoman import solo
    from locomani.locoman.judge import StubJudge

    env, student, tc, root = setup
    overrides = {k: kw.pop(k) for k in list(kw) if k in {f.name for f in dataclasses.fields(tc)}}
    env.reset()
    return solo.run_solo(env, StubJudge(env), student, package, root, dataclasses.replace(tc, **overrides), mode=mode,
                         **kw)  # fmt: skip


def test_the_root_is_the_handback_root_with_the_students_failure(setup):
    from locomani.locoman import manifest, solo
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.teacher import find_root

    env, student, tc, root = setup
    assert root is not None and tc.root_min_tick <= root.tick <= root.student_steps - tc.root_min_tail
    record = root.info["failure"]
    assert record["class"] == "never_lifted" and record["class"] in solo.CLASSES  # a standing student lifts nothing
    assert record["lifted"] is False and record["fell"] is False and record["end_tick"] == root.student_steps
    assert pickle.loads(pickle.dumps(root)).info["failure"] == record
    env.reset()
    old = find_root(env, StubJudge(env), student, task=TASK, scene_idx=0, split="stub",
                    ep_seed=manifest.seed("test_solo", 0), cfg=tc)  # fmt: skip
    assert (old.tick, old.student_outcome, old.student_steps) == (root.tick, root.student_outcome, root.student_steps)
    assert "failure" not in old.info and np.array_equal(old.prefix_actions, root.prefix_actions)


def test_a_package_that_returns_at_once_is_held_to_the_clock(setup):
    res = take(setup, lambda env: {})
    t = setup[3].tick
    assert (res.end, res.tier, res.teacher_ticks, res.return_tick, res.takeover_tick) == ("returned", "none", 0, t, t)
    assert res.handback_tick is None and res.handback_reason == "returned" and not res.success
    assert res.outcome == "timeout" and res.hold_ticks == res.end_tick - t > 0 and set(res.labels) == {"hold"}
    assert res.segments == [(0, 0, t), (3, t, res.end_tick)]
    assert res.actions.shape == (res.end_tick - t, 66) and res.actions.dtype == np.float32
    assert res.student_failure["class"] == "never_lifted" and res.teacher_failure["class"] == "never_lifted"
    assert (res.fallback_ticks, res.sampled_ticks, res.block_ticks, res.ledger) == (0, 0, 0, [])


def test_a_package_reads_the_privileged_view_and_has_no_handback(setup):
    seen = {}

    def look(env):
        v = env.view
        seen.update(obstacles=v.obstacles(radius=2.0), contacts=v.contacts(), checks=v.checks(), failure=v.failure(),
                    handback=hasattr(env, "handback"), t=env.t, tick=env.tick, task=env.task, K=env.K)  # fmt: skip
        v.failure()["class"] = "changed"  # a copy: the next read is the record again
        seen["again"] = v.failure()["class"]
        env.mark("start")
        env.me.hold(0.5)
        env.note("held")
        return {"held": True}

    res = take(setup, look, K={"a": 1})
    t = setup[3].tick
    assert (res.end, res.tier, res.teacher_ticks, res.return_tick) == ("returned", "B", 25, t + 25)
    assert res.labels[:25] == ["teacher"] * 25 and set(res.labels[25:]) == {"hold"} and res.hold_ticks > 0
    assert res.marks == {"start": t} and res.notes == ["held"] and res.package_return == {"held": True}
    assert seen["handback"] is False and (seen["t"], seen["tick"], seen["task"], seen["K"]) == (0, t, TASK, {"a": 1})
    assert seen["failure"]["class"] == seen["again"] == "never_lifted"
    assert seen["checks"] is None  # the stub scene is judged by the official check alone
    names = {o["body"] for o in seen["obstacles"]}
    assert seen["obstacles"] and not any("pelvis" in n or "link" in n for n in names), names
    first = seen["obstacles"][0]
    assert set(first) == {"name", "body", "kind", "center", "half_extent", "rot", "fixed", "dist"}
    assert [o["dist"] for o in seen["obstacles"]] == sorted(o["dist"] for o in seen["obstacles"])
    assert set(seen["contacts"]) == {"hands", "robot", "support", "on", "robot_touches"}
    assert seen["contacts"]["hands"] == {"left": False, "right": False} and seen["contacts"]["support"] is True

    scr = take(setup, look, mode="screen", K={"a": 1})
    assert (scr.outcome, scr.end, scr.end_tick, scr.hold_ticks) == ("screen", "returned", t + 25, 0)
    assert scr.screen["ticks"] == 25 and scr.screen["end"] == "returned"
    assert np.array_equal(scr.actions, res.actions[:25])  # deterministic from the same root


def test_the_budget_ends_the_package_and_the_harness_holds(setup):
    res = take(setup, lambda env: env.me.hold(5.0), max_teacher_ticks=30)
    assert (res.end, res.teacher_ticks, res.tier, res.return_tick) == ("budget", 30, "B", setup[3].tick + 30)
    assert res.hold_ticks == res.end_tick - res.return_tick > 0 and res.outcome == "timeout"


def test_a_package_error_is_the_rows_error_and_nothing_is_held(setup):
    def broken(env):
        env.me.hold(0.1)
        raise RuntimeError("broken package")

    res = take(setup, broken)
    assert (res.end, res.tier, res.outcome, res.success, res.hold_ticks) == ("error", "none", "error", False, 0)
    assert "broken package" in res.error and res.teacher_ticks == 5


def test_the_failure_record_given_by_the_caller_wins_and_a_bad_mode_is_refused(setup):
    seen = {}
    res = take(setup, lambda env: seen.update(f=env.view.failure()), mode="screen", failure={"class": "dropped"})
    assert seen["f"] == {"class": "dropped"} and res.student_failure == {"class": "dropped"}
    with pytest.raises(ValueError, match="mode must be"):
        take(setup, lambda env: {}, mode="half")


def test_the_strict_evaluations_rollout_records_how_the_student_failed(setup):
    """solo.evaluate's rollout and row fields on a real env: the tracker rides the student's run as its monitor."""
    from locomani.locoman import manifest
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.solo import CLASSES
    from locomani.locoman.solo import evaluate as sev

    env, student, _tc, root = setup
    env.reset()
    judge = StubJudge(env)
    result = sev.tracked_rollout(env, judge, student, ep_seed=manifest.seed("test_solo", 0))
    assert result["failure"]["class"] in CLASSES and result["failure"]["end_tick"] == result["ticks"]
    assert result["failure"] == root.info["failure"]  # the same student, seed and scene as the root's run
    extra = sev.row_extra(env, judge, result)
    assert extra["strict_success"] is False and extra["official_task_success"] is False
    assert extra["failure_class"] == "never_lifted" and extra["failure"] is not result["failure"]
    with pytest.raises(ValueError, match="stub"):
        sev.strict_judge(env)  # the strict judge places objects of LocoMan's scenes; the stub scene has none
