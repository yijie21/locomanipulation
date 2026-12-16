"""The stub scene: MJCF contents, initial standing pose and task conditions."""

import numpy as np
import pytest

from locomani.locoman import g1, stub_scene
from locomani.locoman.config import LocomanConfig

mujoco = pytest.importorskip("mujoco")
CFG = LocomanConfig()
ROBOT_XML = CFG.path("stub_robot_xml")
pytestmark = pytest.mark.skipif(not ROBOT_XML.is_file(), reason="deploy tree G1 MJCF missing")


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string(stub_scene.build_stub_xml(ROBOT_XML))


def test_scene_contents(model):
    names = {
        "camera": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)],
        "geom": [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom)],
    }
    assert {g1.EGO_CAMERA, g1.FRONT_CAMERA} <= set(names["camera"])
    assert {stub_scene.FLOOR_GEOM, stub_scene.TABLE_GEOM} <= set(names["geom"])
    box = model.body(stub_scene.BOX_BODY).id
    assert model.jnt_type[model.body_jntadr[box]] == mujoco.mjtJoint.mjJNT_FREE
    assert model.opt.timestep == stub_scene.StubScene().timestep
    assert (model.nq, model.nu) == (7 + 43 + 7, 43)


def test_settled_initial_pose(model):
    scene = stub_scene.StubScene()
    qpos = stub_scene.initial_qpos(model, scene, official_root=CFG.path("official_root"))
    pose = stub_scene.standing_pose(CFG.path("official_root"))
    im = g1.index_map(model)
    assert qpos[im.base_qpos + 2] == pytest.approx(pose["height_m"])
    assert qpos[im.rh_qpos[3]] == pytest.approx(pose["joints"]["right_hand_middle_0_joint"])
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    box = model.body(stub_scene.BOX_BODY).id
    assert data.xpos[box, 2] == pytest.approx(scene.table_height + scene.box_half[2] + 0.002)


def test_default_initial_pose_needs_angles(model):
    scene = stub_scene.StubScene(init_pose="default")
    with pytest.raises(ValueError):
        stub_scene.initial_qpos(model, scene)
    qpos = stub_scene.initial_qpos(model, scene, default_angles=np.zeros(29))
    assert qpos[2] > 0.7


def test_task_conditions(model):
    scene = stub_scene.StubScene(stand_ticks=5)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    box = model.body(stub_scene.BOX_BODY).id
    z0 = float(data.xpos[box, 2])
    assert stub_scene.task_condition("Stub/stand", scene, data, box, z0, 4)[:2] == (False, 1)
    assert stub_scene.task_condition("Stub/stand", scene, data, box, z0, 5)[0]
    cond, req, metrics = stub_scene.task_condition("Stub/lift_box", scene, data, box, z0 - 0.11, 0)
    assert cond and req == scene.lift_hold and metrics["dist_to_goal_xy"] == 0.0
    assert not stub_scene.task_condition("Stub/lift_box", scene, data, box, z0, 0)[0]
    assert scene.task_spec("Stub/stand")["max_steps_50hz"] == scene.stand_ticks + 50
    with pytest.raises(KeyError):
        scene.task_spec("Stub/fly")
