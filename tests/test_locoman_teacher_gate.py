"""The teacher gate (Q17 B): rescue rate, caps, exemptions, learnability, sign test, verdict (pure)."""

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


def test_task_of_reads_the_id_when_task_is_missing():
    assert gate.task_of({"id": "Bimanual-Coordination/task2/S/3"}) == "Bimanual-Coordination/task2"
    assert gate.task_of({"id": "x/P/1", "task": "given"}) == "given"


def test_tier_b_cap():
    rows = [row(0, tier="B"), row(1), row(2), row(3, tier="B", success=False)]
    tb = gate.tier_b_share(rows, 0.30)
    assert (tb["rescues"], tb["tier_b"]) == (3, 1) and not tb["ok"]
    assert gate.tier_b_share(rows[1:], 0.30)["ok"]


def test_fallback_cap_excludes_exempt_tasks():
    rows = [row(0, fallback=10), row(1, fallback=90, task="Bimanual-Coordination/task2")]
    fb = gate.fallback_share(rows, 0.20, ("Bimanual-Coordination/task2",))
    assert fb["share"] == pytest.approx(0.10) and fb["exempt_rows"] == 1 and fb["ok"]
    assert not gate.fallback_share(rows, 0.20, ())["ok"]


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
    bad = [row(i, fallback=50) for i in range(5)]
    v = gate.verdict(bad, inc, cfg)
    assert not v["pass"] and any("fallback" in r for r in v["reasons"])


def test_rows_may_be_objects():
    class R:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    assert gate.rescue_rate([R(**row(0)), R(**row(1, success=False))])["rescued"] == 1
