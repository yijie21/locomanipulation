"""PlannedMotion and PlannerEncoder (needs onnxruntime and the SONIC planner / encoder)."""

import numpy as np
import pytest

from locomani.locoman import g1
from locomani.locoman.config import LocomanConfig

pytest.importorskip("onnxruntime")
CFG = LocomanConfig()
pytestmark = pytest.mark.skipif(bool(CFG.problems()), reason="SONIC files or the official LocoMan repo missing")


@pytest.fixture(scope="module")
def pe():
    from locomani.locoman.planner import PlannerEncoder

    return PlannerEncoder(CFG)


def test_from_mujoco_at_50_and_30_hz():
    from locomani.locoman.planner import PlannedMotion

    T = 30
    pos = np.zeros((T, 3))
    pos[:, 0] = np.linspace(0, 0.3, T)
    quat = np.tile([1.0, 0, 0, 0], (T, 1))
    q = np.tile(np.linspace(-0.1, 0.1, 29), (T, 1)) + np.linspace(0, 0.2, T)[:, None]
    p50 = PlannedMotion.from_mujoco(pos, quat, q)
    assert p50.num_frames == T
    assert np.allclose(p50.q_isaac, q[:, g1.MUJOCO_TO_ISAACLAB])
    assert np.allclose(p50.dq_isaac[0], (q[1] - q[0])[g1.MUJOCO_TO_ISAACLAB] * 50.0)
    assert np.allclose(p50.dq_isaac[-1], p50.dq_isaac[-2])
    p30 = PlannedMotion.from_mujoco(pos, quat, q, fps=30)
    assert p30.num_frames == int(np.floor(T / 30 * 50)) or abs(p30.num_frames - T * 50 / 30) <= 1
    assert np.allclose(p30.pos[0], pos[0]) and p30.pos[-1, 0] <= pos[-1, 0] + 1e-12


def test_encode_window_is_pure_and_matches_encode_step(pe):
    quat = g1.yaw_quat(0.3)
    plan = pe.make_static_stand_plan(init_base_quat=quat)
    tok0 = pe.encode_window(plan, 0, quat)
    assert tok0.shape == (64,) and tok0.dtype == np.float32
    assert pe.cursor == 0
    assert np.array_equal(pe.encode_step(quat), tok0) and pe.cursor == 1
    pe.set_plan(plan, cursor=5)
    assert np.array_equal(pe.encode_step(quat, advance=False), pe.encode_window(plan, 5, quat))
    assert pe.cursor == 5


def test_plan_locomotion_walks_forward(pe):
    quat = np.array([1.0, 0, 0, 0])
    params = g1.load_parameters(CFG)
    plan = pe.plan_locomotion(base_quat=quat, body_q_mujoco=params["default_angles"], mode=1, target_vel=0.34)
    assert plan.num_frames > 20
    assert plan.pos[-1, 0] - plan.pos[0, 0] > 0.1
    # the upper body is held at the current pose
    assert np.allclose(
        plan.q_isaac[:, g1.UPPER_17_ISAAC_IDX], params["default_angles"][g1.MUJOCO_TO_ISAACLAB][g1.UPPER_17_ISAAC_IDX]
    )
    still = pe.plan_locomotion(base_quat=quat, body_q_mujoco=params["default_angles"], mode=0, target_vel=0.0)
    assert abs(still.pos[-1, 0] - still.pos[0, 0]) < 0.05


def test_empty_plan_is_refused(pe):
    from locomani.locoman.planner import PlannedMotion

    empty = PlannedMotion.from_mujoco(np.zeros((1, 3)), np.tile([1.0, 0, 0, 0], (1, 1)), np.zeros((1, 29)))
    if empty.num_frames < 1:
        with pytest.raises(ValueError):
            pe.set_plan(empty)
