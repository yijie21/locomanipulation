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


STAND = {}  # the stub's standing qpos (a solve leaves its own pose in the shared `ik.data`)
PLANNER_ARMS = np.array([0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0])  # hpp default_angles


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
    ik.data.qpos[:] = STAND["qpos"] = stub_scene.initial_qpos(model, scene, official_root=official)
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


def _reach_ik(ik, goal, mc, *, free):
    """`LocomanMotor.reach`'s waypoint IK from the stub's standing pose to palms at `goal` (forward, half width, up
    of the pelvis). `free`: without a palm rotation (elbows may fold, trunk prior, arms toward the planner's); else
    the palms keep the rotation they start with. Returns the last pose and the solver's x (base xyz, base pitch,
    29 joints)."""
    from types import SimpleNamespace

    from locomani.primitives.whole_body_ik import WholeBodyIK

    q, b = STAND["qpos"], ik.base_qadr
    pos, joints = q[b : b + 3].copy(), q[ik.qadr].copy()
    state = dict(joints=joints, pelvis=dict(pos=pos, quat=q[b + 3 : b + 7].copy()))
    kw = dict(elbow_min_deg=mc.elbow_min_deg) if free else {}
    solver = WholeBodyIK(ik, state, mc, tool_offset=tuple(M.palm_offset(ik.model, ik.data)), knee_max=mc.knee_max,
                         pelvis_forward_max=mc.pelvis_forward_max, jacobian="analytic", **kw)  # fmt: skip
    start = solver.tools(solver.initial)
    rots = np.array([ik.data.xmat[ik.palm_bid[s]].reshape(3, 3).copy() for s in M.SIDES])
    fwd, half, up = goal
    end = np.array([pos + [fwd, sign * half, up] for sign in (1.0, -1.0)])
    default = np.r_[np.zeros(15), PLANNER_ARMS]
    me = SimpleNamespace(
        mc=mc, ref_frame=lambda: (None, None, joints.copy()), pe=SimpleNamespace(default_angles=default)
    )
    prior = M.LocomanMotor._free_prior(me) if free else {}
    turn = [0.0, 0.0] if free else mc.rotation_weight
    n = int(np.ceil(np.linalg.norm(end - start, axis=1).max() / mc.reach_step_m))
    for k in range(1, n + 1):
        pose = solver.solve(start + k / n * (end - start), rots, hand_rotation_weight=turn, **prior)
    return pose, solver.seed


def test_palms_pulled_to_the_body_fold_the_elbows_and_leave_the_trunk(stub_ik):
    """A palm target 18 cm ahead of the pelvis: the arms fold; held to their rotation the waist twists or it squats."""
    mc = MotorConfig()
    tuck = (0.18, 0.24, 0.12)
    pose, x = _reach_ik(stub_ik, tuck, mc, free=True)
    stand = STAND["qpos"][stub_ik.qadr]
    assert max(pose.hand_errors) < 0.01
    assert np.abs(x[4 + 12 : 4 + 15] - stand[12:15]).max() < 0.15  # waist yaw, roll, pitch
    assert max(x[4 + 3], x[4 + 9]) < stand[[3, 9]].max() + 0.15  # knees
    assert max(x[4 + 18], x[4 + 25]) < 0.6 < stand[[18, 25]].min()  # elbows folded from the standing 1.16
    _kept, x_old = _reach_ik(stub_ik, tuck, mc, free=False)
    trunk = np.abs(x_old[4 + 12 : 4 + 15] - stand[12:15]).max()
    assert trunk > 0.3 or max(x_old[4 + 3], x_old[4 + 9]) > stand[[3, 9]].max() + 0.3


def test_a_palm_told_only_where_to_go_does_not_bow_the_trunk(stub_ik):
    """Palms to chest height 45 cm ahead: held to the rotation they hang with, the trunk bows more than 20 deg."""
    mc = MotorConfig()
    chest = (0.45, 0.30, 0.26)
    free, x_free = _reach_ik(stub_ik, chest, mc, free=True)
    kept, x_kept = _reach_ik(stub_ik, chest, mc, free=False)
    assert max(free.hand_errors) < 0.01 and max(kept.hand_errors) < 0.01
    assert np.degrees(x_free[3]) < 10.0 < 20.0 < np.degrees(x_kept[3])  # base pitch


def _hug_ik(ik, joints, fwd, mc, *, stand_arms):
    """`LocomanMotor.reach`'s waypoint IK with `LocomanMotor._solver`: the stub standing with body joints `joints`,
    both palms turned to face each other `fwd` ahead of the pelvis, at the sides of a box at chest height (the BC1
    hug). Returns the palm error (m), the trunk's bow (base pitch + waist pitch, deg) and the elbows (deg)."""
    from types import SimpleNamespace

    q, b = STAND["qpos"], ik.base_qadr
    pos, quat = q[b : b + 3].copy(), q[b + 3 : b + 7].copy()
    me = SimpleNamespace(mc=mc, ik=ik, offset=M.palm_offset(ik.model, ik.data), pelvis=lambda: (pos, quat),
                         joints=lambda: joints.copy(), ref_frame=lambda: (pos, quat, joints.copy()),
                         pe=SimpleNamespace(default_angles=np.r_[np.zeros(15), PLANNER_ARMS]))  # fmt: skip
    solver = M.LocomanMotor._solver(me, stand_arms=stand_arms)
    cur = M.LocomanMotor._ref_palms(me, solver)
    start = np.array([cur[s][0] for s in M.SIDES])
    end = np.array([pos + [fwd, sign * 0.323, 0.173] for sign in (1.0, -1.0)])
    n = int(np.ceil(np.linalg.norm(end - start, axis=1).max() / mc.reach_step_m))
    for k in range(1, n + 1):
        rots = [cur[s][1] @ M.expmap(k / n * M.rotvec(cur[s][1].T @ M.rot_z(0.0))) for s in M.SIDES]
        pose = solver.solve(start + k / n * (end - start), np.array(rots), hand_rotation_weight=mc.rotation_weight)
    x = solver.seed
    return max(pose.hand_errors), float(np.degrees(x[3] + x[4 + 14])), np.degrees(x[4 + M.ELBOWS])


def test_a_turned_reach_from_folded_elbows_solves_as_from_hanging_arms(stub_ik):
    """Palms pulled to the chest (elbows past a right angle), then the hug: anchored at the tucked arms the IK bows
    the trunk; anchored at the planner's standing arms it gives the posture it finds from those arms."""
    mc = MotorConfig()
    _pose, x = _reach_ik(stub_ik, (0.12, 0.26, 0.20), mc, free=True)
    tucked = x[4:].copy()
    assert tucked[M.ELBOWS].max() < np.radians(5.0)  # below the turned reach's own elbow bound: `reach` re-anchors
    hanging = STAND["qpos"][stub_ik.qadr].copy()
    hanging[15:] = PLANNER_ARMS
    for fwd in (0.38, 0.40, 0.42):
        err_t, bow_t, elbows_t = _hug_ik(stub_ik, tucked, fwd, mc, stand_arms=False)
        err_a, bow_a, elbows_a = _hug_ik(stub_ik, tucked, fwd, mc, stand_arms=True)
        err_h, bow_h, _elbows = _hug_ik(stub_ik, hanging, fwd, mc, stand_arms=False)
        assert max(err_t, err_a, err_h) < 0.01
        assert bow_a < bow_t - 5.0 and elbows_a.min() > elbows_t.max(), (fwd, bow_t, bow_a)  # arms unfold instead
        assert abs(bow_a - bow_h) < 2.0, (fwd, bow_a, bow_h)


def test_hand_rotation_weight_per_hand(stub_ik):
    from locomani.primitives.whole_body_ik import WholeBodyIK

    mc = MotorConfig()
    q, b = STAND["qpos"], stub_ik.base_qadr
    state = dict(joints=q[stub_ik.qadr].copy(), pelvis=dict(pos=q[b : b + 3].copy(), quat=q[b + 3 : b + 7].copy()))
    solver = WholeBodyIK(stub_ik, state, mc, tool_offset=tuple(M.palm_offset(stub_ik.model, stub_ik.data)),
                         knee_max=mc.knee_max, pelvis_forward_max=mc.pelvis_forward_max, jacobian="analytic")  # fmt: skip
    target = solver.tools(solver.initial) + np.array([0.10, 0.0, 0.10])
    turned = [M.rot_z(0.6) @ stub_ik.data.xmat[stub_ik.palm_bid[s]].reshape(3, 3) for s in M.SIDES]

    def palm_turn(weight):
        solver.seed = solver.initial.copy()
        solver.solve(target, turned, hand_rotation_weight=weight)
        got = [stub_ik.data.xmat[stub_ik.palm_bid[s]].reshape(3, 3) for s in M.SIDES]
        return [float(np.linalg.norm(M.rotvec(r @ g.T))) for r, g in zip(turned, got, strict=True)]

    left, right = palm_turn([mc.rotation_weight, 0.0])
    assert left < 0.2 < right  # only the left palm follows the asked rotation
    both = palm_turn(mc.rotation_weight)
    assert max(both) < 0.2
    with pytest.raises(ValueError):
        solver.solve(target, turned, hand_rotation_weight=[0.3, -1.0])
