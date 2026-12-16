"""G1 helpers: quaternions, gravity, and name-derived indices on the stub MJCF (actual and legacy layouts)."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from locomani.locoman import g1
from locomani.locoman.config import LocomanConfig

mujoco = pytest.importorskip("mujoco")
ROBOT_XML = LocomanConfig().path("stub_robot_xml")
needs_robot = pytest.mark.skipif(not ROBOT_XML.is_file(), reason="deploy tree G1 MJCF missing")


def test_quaternion_helpers():
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    q = g1.quat_normalize(np.array([0.9, 0.1, -0.2, 0.3]))
    assert np.allclose(g1.quat_mul(ident, q), q)
    assert np.allclose(g1.quat_mul(q, g1.quat_conj(q)), ident)
    yaw = g1.yaw_quat(0.7)
    assert np.allclose(g1.calc_heading_quat(g1.quat_mul(yaw, ident)), yaw)
    assert np.allclose(g1.quat_slerp(ident, yaw, 1.0), yaw)


def test_gravity_and_tilt():
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(g1.gravity_body(ident), [0, 0, -1])
    assert g1.projected_gravity(ident).dtype == np.float32
    pitch = np.array([np.cos(0.25), 0.0, np.sin(0.25), 0.0])  # 0.5 rad about y
    tilt, _roll = g1.pelvis_tilt_and_roll_deg(pitch)
    assert tilt == pytest.approx(np.rad2deg(0.5), abs=1e-4)  # float32 gravity
    assert np.linalg.norm(g1.gravity_body(pitch)) == pytest.approx(1.0)


def test_hand_names_and_closure_constants():
    assert g1.hand_joint_names("left")[0] == "left_hand_thumb_0_joint"
    assert len(g1.hand_joint_names("right")) == 7
    assert g1.LH_CLOSED_MJ.shape == g1.RH_CLOSED_MJ.shape == (7,)
    assert np.allclose(g1.LH_CLOSED_MJ[3:], [-1.50, -1.70, -1.50, -1.70])
    assert (g1.HAND_KP, g1.HAND_KD) == (1.5, 0.10)
    assert g1.HAND_STATE_FINGERS == ("index_0", "index_1", "middle_0", "middle_1", "thumb_0", "thumb_1", "thumb_2")


@needs_robot
def test_index_map_on_the_stub_robot():
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    im = g1.index_map(model)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)]
    adr = {model.jnt_qposadr[j]: names[j] for j in range(model.njnt)}
    assert [adr[i] for i in im.body_qpos] == [n for n in g1.BODY_JOINTS]
    assert [adr[i] for i in im.rh_qpos] == list(g1.hand_joint_names("right"))
    diffs = " ".join(im.legacy_differences())
    assert "body_act" in diffs and "rh_qpos" in diffs and "body_qpos" not in diffs
    with pytest.raises(ValueError, match="differs from the legacy"):
        g1.index_map(model, expect_legacy=True)


def _legacy_layout_xml() -> str:
    """The stub robot rewritten to LocoMan's layout: right hand thumb/middle/index, actuators in tree order."""
    tree = ET.parse(ROBOT_XML)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str(ROBOT_XML.parent / root.find("compiler").get("meshdir", "meshes")))
    palm = next(b for b in root.iter("body") if any(c.get("name") == "right_hand_thumb_0_link" for c in b))
    kids = [c for c in palm if c.tag == "body"]
    order = sorted(kids, key=lambda b: ("thumb" not in b.get("name"), "middle" not in b.get("name")))
    for c in kids:
        palm.remove(c)
    for c in order:
        palm.append(c)
    act = root.find("actuator")
    motors = list(act)
    by_joint = {m.get("joint"): m for m in motors}
    hinge_order = [j.get("name") for j in root.iter("joint") if j.get("name") in by_joint]
    for m in motors:
        act.remove(m)
    for name in hinge_order:
        act.append(by_joint[name])
    return ET.tostring(root, encoding="unicode")


@needs_robot
def test_index_map_accepts_the_legacy_layout():
    model = mujoco.MjModel.from_xml_string(_legacy_layout_xml())
    im = g1.index_map(model, expect_legacy=True)
    assert im.legacy_differences() == []
    assert np.array_equal(im.body_act, g1.BODY29_ACT_IDX)
    assert np.array_equal(im.rh_qpos, g1.RH_QPOS_IDX)


def test_gravity_matches_the_official_rotation_convention():
    # the official physics feeds rotation.T @ [0, 0, -1] with rotation = the pelvis xmat
    q = g1.quat_normalize(np.array([0.8, 0.2, -0.3, 0.4]))
    mat = np.empty(9)
    mujoco.mju_quat2Mat(mat, q)
    assert np.allclose(g1.gravity_body(q), mat.reshape(3, 3).T @ [0.0, 0.0, -1.0])
