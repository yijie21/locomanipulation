"""StubJudge / OfficialJudge stop rules and the physical monitor, on the stub MJCF without SONIC."""

import types

import numpy as np
import pytest

from locomani.locoman import g1, judge, stub_scene
from locomani.locoman.config import LocomanConfig
from locomani.locoman.monitor import PhysicalMonitor, has_valid_progress

mujoco = pytest.importorskip("mujoco")
CFG = LocomanConfig()
pytestmark = pytest.mark.skipif(not CFG.path("stub_robot_xml").is_file(), reason="deploy tree G1 MJCF missing")


class FakeEnv:
    """The attributes judges and the monitor read, on the stub scene, stepped by hand."""

    _model = None

    def __init__(self, task_id="Stub/lift_box", max_steps=100, scene=None):
        if FakeEnv._model is None:
            FakeEnv._model = mujoco.MjModel.from_xml_string(stub_scene.build_stub_xml(CFG.path("stub_robot_xml")))
        self.mjModel = FakeEnv._model
        self.mjData = mujoco.MjData(self.mjModel)
        self.stub = scene or stub_scene.StubScene()
        self.mjData.qpos[:] = stub_scene.initial_qpos(self.mjModel, self.stub, official_root=CFG.path("official_root"))
        mujoco.mj_forward(self.mjModel, self.mjData)
        self.task_id, self.split, self.cfg = task_id, "stub", CFG
        self.spec = {"max_steps_50hz": max_steps}
        self.step_50hz = 0
        self.last_lhc = self.last_rhc = 0.0
        self._pelvis_id = self.mjModel.body("pelvis").id
        self._lw_id = self.mjModel.body(g1.WRIST_BODIES["left"]).id
        self._rw_id = self.mjModel.body(g1.WRIST_BODIES["right"]).id
        box = self.mjModel.body(stub_scene.BOX_BODY).id
        self.box_qadr = self.mjModel.jnt_qposadr[self.mjModel.body_jntadr[box]]

    def _bid(self, name):
        return self.mjModel.body(name).id

    def tick(self, box_dz=None, pelvis_z=None):
        if box_dz is not None:
            self.mjData.qpos[self.box_qadr + 2] += box_dz
        if pelvis_z is not None:
            self.mjData.qpos[2] = pelvis_z
        mujoco.mj_forward(self.mjModel, self.mjData)
        self.step_50hz += 1


def test_stub_judge_lift_needs_the_hold():
    env = FakeEnv()
    j = judge.StubJudge(env)
    env.tick(box_dz=0.12)
    j.update(env)
    assert j.stop is None and j.completed_steps == 1 and j.total_steps == 2
    for _ in range(env.stub.lift_hold - 1):
        env.tick()
        j.update(env)
    assert j.stop == "success" and j.stop_step == env.stub.lift_hold
    s = j.summary()
    assert s["official_success"] and s["completed_steps"] == 2 and s["official_norm_score"] == 1.0


def test_stub_judge_fall_after_25_ticks():
    env = FakeEnv()
    j = judge.StubJudge(env)
    for k in range(judge.FALL_TICKS):
        env.tick(pelvis_z=0.3)
        j.update(env)
        assert (j.stop is None) == (k < judge.FALL_TICKS - 1)
    assert j.stop == "robot_fell"


def test_stub_judge_timeout_and_clone():
    env = FakeEnv("Stub/stand", max_steps=5, scene=stub_scene.StubScene(stand_ticks=50))
    j = judge.StubJudge(env)
    for _ in range(2):
        env.tick()
        j.update(env)
    c = j.clone()
    for _ in range(3):
        env.tick()
        j.update(env)
    assert j.stop == "timeout" and c.stop is None and c.r is not j.r
    assert judge.judge_class(env) is judge.StubJudge


def test_stub_judge_refuses_real_splits():
    env = FakeEnv()
    env.split = "eval_official"
    with pytest.raises(ValueError):
        judge.StubJudge(env)


def test_official_judge_rules_with_a_fake_checker(monkeypatch):
    class Checker:
        handles_fall_detection = False

        def __init__(self, model, hold_seconds):
            assert hold_seconds == 0.0
            self.ctx = object()

        def evaluate(self, data, elapsed):
            return {"success": elapsed >= 0.1, "completed_steps": 1, "total_steps": 3, "score": 1.0}

    scoring = types.SimpleNamespace(checker_for=lambda task: Checker)
    monkeypatch.setattr(judge.g1, "official_module", lambda root, dotted: scoring)
    env = FakeEnv("Bimanual-Coordination/task1")
    j = judge.OfficialJudge(env)
    c = j.clone()
    assert c.checker.ctx is j.checker.ctx  # the checker context is shared, not copied
    for _ in range(5):
        env.tick()
        j.update(env)
    assert j.stop == "success" and j.stop_step == 5
    assert j.summary()["total_steps"] == 3


def test_monitor_collapse_drop_and_stall():
    env = FakeEnv()
    j = judge.StubJudge(env)
    mon = PhysicalMonitor(env, stasis_ticks=10)
    assert len(mon.objects) == 1
    out = None
    for _ in range(10):
        env.tick()
        out = mon.update(env, j)
    assert out["reason"] == "prolonged_stall"
    # the box lifted 13 cm while 19 cm above the right wrist, then back on the table far from the wrists
    env = FakeEnv()
    j = judge.StubJudge(env)
    mon = PhysicalMonitor(env)
    start = env.mjData.qpos[env.box_qadr : env.box_qadr + 3].copy()
    wrist = env.mjData.xpos[env._rw_id].copy()
    env.mjData.qpos[env.box_qadr : env.box_qadr + 3] = wrist + [0.0, 0.0, 0.19]
    env.tick()
    first = mon.update(env, j)
    assert not first["alert"] and mon.lifted.all()
    env.mjData.qpos[env.box_qadr : env.box_qadr + 3] = start
    env.tick()
    assert mon.update(env, j)["reason"] == "dropped_object"
    env.tick(pelvis_z=0.45)
    assert mon.update(env, j)["reason"] == "balance_collapse"


def test_has_valid_progress():
    start = {"stage": 0, "positions": np.zeros((4, 3))}
    moved = {"alert": False, "stage": 0, "recent": tuple(np.full((4, 3), 0.1) for _ in range(5))}
    assert has_valid_progress(start, moved)
    assert not has_valid_progress(start, {**moved, "recent": moved["recent"][:4]})
    assert has_valid_progress(start, {"alert": False, "stage": 1, "recent": ()})
    assert not has_valid_progress(start, {**moved, "alert": True})
