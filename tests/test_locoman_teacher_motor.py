"""Motor helpers (pure) and the whole-body IK built on the stub scene's own model (needs mujoco and scipy)."""

import numpy as np
import pytest

from locomani.locoman.teacher import MotorConfig
from locomani.locoman.teacher import motor as M
from locomani.locoman.teacher.screen import level1


def test_angle_and_rotation_helpers():
    assert M.wrap(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    assert M.minjerk(0.0) == 0.0 and M.minjerk(1.0) == 1.0 and M.minjerk(0.5) == pytest.approx(0.5)
    yaw = 0.7
    q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    assert M.yaw_of(q) == pytest.approx(yaw)
    assert np.allclose(M.mat_of(q), M.rot_z(yaw))
    assert np.allclose(M.expmap([0.0, 0.0, yaw]), M.rot_z(yaw))
    assert np.allclose(M.rot_y(0.3) @ M.rot_y(-0.3), np.eye(3))
    assert M.sides_of("both") == ("left", "right") and M.sides_of("left") == ("left",)
    with pytest.raises(ValueError):
        M.sides_of("middle")


def test_ramp_and_outcome():
    r = M.Ramp(0.0, 1.0, 10, 20)
    assert (r(5), r(10), r(15), r(20), r(30)) == (0.0, 0.0, 0.5, 1.0, 1.0)
    assert M.Ramp(0.3)(100) == 0.3
    ok, info = M.Outcome(True, info={"a": 1})
    assert ok and info == {"a": 1}


def test_level1_screen_score():
    start = dict(stage=0, score=0.0, object=np.zeros(3), tilt_deg=1.0, tick=50)
    end = dict(stage=1, score=0.25, object=np.array([0.0, 0.0, 0.05]), tilt_deg=2.0, tick=150)
    out = level1(start, end, alerts=[], tilt_max_deg=5.0, fell=False, valid_progress=True)
    assert out["level1"] == pytest.approx(1 + 0.25 + 0.25) and out["object_dz_m"] == 0.05 and out["ticks"] == 100
    bad = level1(start, end, alerts=[{"reason": "fall_risk"}], tilt_max_deg=5.0, fell=False, valid_progress=True)
    assert bad["level1"] == 0.0 and bad["alert_reasons"] == ["fall_risk"]


@pytest.fixture(scope="module")
def stub_ik():
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    from locomani.locoman import stub_scene
    from locomani.locoman.config import LocomanConfig

    cfg = LocomanConfig()
    xml, official = cfg.path("stub_robot_xml"), cfg.path("official_root")
    if not xml.exists() or not official.exists():
        pytest.skip("stub robot MJCF or the official LocoMan repo missing")
    scene = stub_scene.StubScene()
    model = mujoco.MjModel.from_xml_string(stub_scene.build_stub_xml(xml, scene))
    ik = M.make_envik(model)
    ik.data.qpos[:] = stub_scene.initial_qpos(model, scene, official_root=official)
    mujoco.mj_forward(model, ik.data)
    return ik


def test_envik_indices_and_palm_offset(stub_ik):
    assert len(stub_ik.jids) == 29 and stub_ik.base_qadr == 0
    off = M.palm_offset(stub_ik.model, stub_ik.data)
    assert 0.05 < off[0] < 0.16 and off[1] == 0.0


def test_whole_body_ik_reaches_forward_and_up(stub_ik):
    from locomani.primitives.whole_body_ik import WholeBodyIK

    q = stub_ik.data.qpos.copy()
    b = stub_ik.base_qadr
    mc = MotorConfig()
    state = dict(joints=q[stub_ik.qadr], pelvis=dict(pos=q[b : b + 3], quat=q[b + 3 : b + 7]))
    solver = WholeBodyIK(stub_ik, state, mc, tool_offset=tuple(M.palm_offset(stub_ik.model, stub_ik.data)),
                         knee_max=mc.knee_max, pelvis_forward_max=mc.pelvis_forward_max, jacobian="analytic")  # fmt: skip
    start = solver.tools(solver.initial)
    target = start + np.array([[0.15, 0.0, 0.15], [0.15, 0.0, 0.15]])
    pose = solver.solve(target, [M.rot_z(0.0)] * 2, hand_rotation_weight=mc.rotation_weight)
    assert max(pose.hand_errors) < 0.02
