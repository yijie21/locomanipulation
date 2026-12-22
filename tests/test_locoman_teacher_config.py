"""TeacherConfig / MotorConfig: contract defaults, round trip, dotted overrides, validation (pure)."""

import pytest

from locomani.locoman.teacher import MotorConfig, TeacherConfig


def test_contract_defaults():
    c = TeacherConfig()
    assert (c.n_samples, c.decide_every, c.verify_rollout, c.replan_every) == (4, 10, False, 25)
    assert (c.max_teacher_ticks, c.handback_grace, c.handback_label_ticks, c.taper_ticks) == (2000, 80, 40, 5)
    assert c.max_teacher_ticks >= 1950  # no episode of bc1, bc3, bc6 (1000, 1950, 850 ticks) outlasts the budget
    assert (c.gate_learn_tol, c.gate_sign_p) == (0.05, 0.10)
    assert 0.0 < c.intent_tol < 1.0
    assert isinstance(c.motor, MotorConfig) and c.motor.squat == "ik"


def test_round_trip_and_file(tmp_path):
    c = TeacherConfig().with_overrides(["intent_tol=0.12", "motor.walk_speed=0.3", "motor.squat=planner"])
    assert (c.intent_tol, c.motor.walk_speed, c.motor.squat) == (0.12, 0.3, "planner")
    assert TeacherConfig.from_dict(c.to_dict()) == c
    path = tmp_path / "teacher.json"
    c.dump(path)
    assert TeacherConfig.load(path) == c
    assert TeacherConfig().to_dict() != c.to_dict()


def test_the_dropped_caps_are_not_fields():
    """The tier-B and fallback caps and the exempt tasks left the config on 2026-12-21: a file or an override that
    still names one is refused, never silently ignored."""
    for name in ("tier_b_cap", "fallback_cap", "exempt_tasks"):
        assert not hasattr(TeacherConfig(), name)
        with pytest.raises(Exception):
            TeacherConfig.from_dict({**TeacherConfig().to_dict(), name: 0.3})
    with pytest.raises(Exception):
        TeacherConfig().with_overrides(["tier_b_cap=0.3"])


def test_invalid_values_raise():
    with pytest.raises(Exception):
        TeacherConfig().with_overrides(["motor.squat=sideways"])
    with pytest.raises(ValueError):
        TeacherConfig(n_samples=0)
    with pytest.raises(ValueError):
        TeacherConfig(max_teacher_ticks=0)
    with pytest.raises(ValueError):
        TeacherConfig(taper_ticks=-1)
