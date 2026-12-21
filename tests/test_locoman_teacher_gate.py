"""The teacher gate (Q17 B): rescue rate, the tier-B and fallback tallies, learnability, sign test, verdict (pure)."""

import pytest

from locomani.locoman.teacher import TeacherConfig, gate


def row(i, success=True, teacher=100, fallback=0, tier="A", error=None, task="T/a", loss=None):
    return dict(id=f"{task}/S/{i}", task=task, success=success, teacher_ticks=teacher, fallback_ticks=fallback,
                tier=tier, error=error, learn_loss=loss)  # fmt: skip


def test_rescue_needs_success_teacher_ticks_and_no_error():
    assert gate.is_rescue(row(0))
    assert not gate.is_rescue(row(0, success=False))
    assert not gate.is_rescue(row(0, teacher=0))
    assert not gate.is_rescue(row(0, error="boom"))
    assert gate.rescue_rate([row(0), row(1, success=False)])["rate"] == 0.5


def test_tier_b_share_is_a_tally_of_the_rescues():
    rows = [row(0, tier="B"), row(1), row(2), row(3, tier="B", success=False)]
    tb = gate.tier_b_share(rows)
    assert tb == dict(rescues=3, tier_b=1, share=pytest.approx(1 / 3))  # no cap, no `ok`
    assert gate.tier_b_share([row(0, success=False)])["share"] == 0.0


def test_fallback_share_is_a_tally_over_every_task():
    rows = [row(0, fallback=10), row(1, fallback=90, task="Bimanual-Coordination/task2")]
    fb = gate.fallback_share(rows)
    assert fb == dict(teacher_ticks=200, fallback_ticks=100, share=pytest.approx(0.5))  # no cap, no exempt task
    assert gate.fallback_share([row(0, teacher=0)])["share"] == 0.0


def test_sign_test():
    assert gate.sign_test_p(0, 0) == 1.0
    assert gate.sign_test_p(4, 0) == pytest.approx(1 / 16)
    assert gate.sign_test_p(5, 1) == pytest.approx(7 / 64)
    assert gate.sign_test_p(0, 3) == 1.0


def test_learnability_passes_unmeasured_and_within_tolerance():
    assert gate.learnability([row(0)], None, 0.05)["ok"]
    assert gate.learnability([row(0, loss=1.04)], [row(0, loss=1.0)], 0.05)["ok"]
    assert not gate.learnability([row(0, loss=1.10)], [row(0, loss=1.0)], 0.05)["ok"]


def test_verdict_paired_and_alone():
    cfg = TeacherConfig()
    cand = [row(i) for i in range(5)]
    inc = [row(i, success=False) for i in range(5)]
    v = gate.verdict(cand, inc, cfg)
    assert v["paired"]["wins"] == 5 and v["pass"], v["reasons"]
    v = gate.verdict(cand[:3], inc[:3], cfg)
    assert not v["pass"] and "sign test" in v["reasons"][0]
    assert gate.verdict(cand, None, cfg)["pass"]
    assert gate.verdict([row(0, success=False)], None, cfg)["reasons"] == ["no rescue"]
    # whole-episode takeovers on fallback tokens alone are rescues like any other (both caps dropped 2026-12-21)
    whole = [row(i, tier="B", teacher=800, fallback=800) for i in range(5)]
    v = gate.verdict(whole, inc, cfg)
    assert v["pass"] and v["reasons"] == []
    assert (v["tier_b"]["share"], v["fallback"]["share"]) == (1.0, 1.0)
    # the learnability rule is the one left beside the wins
    v = gate.verdict([row(i, loss=1.2) for i in range(5)], [row(i, success=False, loss=1.0) for i in range(5)], cfg)
    assert not v["pass"] and any("learn_loss" in r for r in v["reasons"])


def test_rows_may_be_objects():
    class R:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    assert gate.rescue_rate([R(**row(0)), R(**row(1, success=False))])["rescued"] == 1
