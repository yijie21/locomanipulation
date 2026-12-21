"""PlacedJudge: the official success, then the object placed and at rest for PLACED_HOLD_TICKS ticks, on the stub MJCF
with a fake official checker (its placement predicate's primitives in a module of their own, as the official ones)."""

import pickle
import sys
import types

import numpy as np
import pytest
from test_locoman_runtime_judge import CFG, FakeEnv

from locomani.locoman import judge, stub_scene

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.skipif(not CFG.path("stub_robot_xml").is_file(), reason="deploy tree G1 MJCF missing")

PRIMS = "fake_official_prims"
FLAGS: dict = {}
HOLD = judge.PLACED_HOLD_TICKS


def supporting_contact(data, objects, supports, up, tolerance):
    return FLAGS["supported"]


def contact(data, a, b):
    return FLAGS["touch"]


class Ctx:
    def __init__(self, model):
        self.model, self.tolerance, self.max_speed, self.robot = model, 0.01, 0.05, frozenset()
        self.initial = mujoco.MjData(model)
        mujoco.mj_forward(model, self.initial)


class Region:
    """3 m around the world origin, in world axes; the object's points are its body position +- 5 cm."""

    body, supports = 0, frozenset()
    normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    offsets = np.full(4, 3.0)

    def frame(self, data):
        return np.zeros(3), np.eye(3)

    def local(self, data, shape):
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * 0.05
        return data.xpos[shape.body] + corners


class Shape:
    def __init__(self, body):
        self.body, self.geoms = body, frozenset()


class Placement:
    def __init__(self, ctx, body, release=True):
        self.ctx, self.region, self.object, self.release = ctx, Region(), Shape(body), release

    def evaluate(self, data, elapsed):
        return FLAGS["valid"], {}


Placement.__module__ = PRIMS  # the official predicates' primitives live in their base class's module


class Checker:
    handles_fall_detection = False
    placements = 1
    release = True

    def __init__(self, model, hold_seconds):
        self.ctx = Ctx(model)
        box = model.body(stub_scene.BOX_BODY).id
        self.final = [Placement(self.ctx, box, Checker.release) for _ in range(Checker.placements)]

    def evaluate(self, data, elapsed):
        return {"success": FLAGS["official"](elapsed), "completed_steps": 1, "total_steps": 1, "score": 1.0}


@pytest.fixture
def official(monkeypatch):
    mod = types.ModuleType(PRIMS)
    mod.supporting_contact, mod.contact, mod.Placement = supporting_contact, contact, Placement
    monkeypatch.setitem(sys.modules, PRIMS, mod)
    scoring = types.SimpleNamespace(checker_for=lambda task: Checker)
    monkeypatch.setattr(judge.g1, "official_module", lambda root, dotted: scoring)
    monkeypatch.setattr(Checker, "placements", 1)
    monkeypatch.setattr(Checker, "release", True)
    FLAGS.clear()
    FLAGS.update(supported=True, touch=False, valid=True, official=lambda elapsed: elapsed > 0)


def box_qadr(env):
    return env.box_qadr


def run(j, env, ticks, each=None):
    for k in range(1, ticks + 1):
        if each is not None:
            each(k, env)
        env.tick()
        j.update(env)
        if j.stop is not None:
            break
    return j


def test_success_waits_for_the_hold_after_the_official_success(official):
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    off = run(judge.OfficialJudge(env), env, 10)
    assert off.stop == "success" and off.stop_step == 1  # the official judge: the first tick its checker says so
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    j = run(judge.PlacedJudge(env), env, 200)
    # tick 1 has no speed yet; ticks 2 .. HOLD + 1 are the hold
    assert j.stop == "success" and j.stop_step == HOLD + 1
    s = j.summary()
    assert s["judge"] == "placed" and s["official_done"] and s["placed_ticks"] == HOLD and s["official_success"]
    assert s["placed_checks"] == [
        dict.fromkeys(("valid", "supported", "centered", "released", "still", "upright"), True)
    ]


def test_the_hold_starts_at_the_official_success(official):
    FLAGS["official"] = lambda elapsed: elapsed >= 10 * judge.TICK_S - 1e-9
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    j = run(judge.PlacedJudge(env), env, 200)
    assert j.stop_step == 10 + HOLD - 1


def test_the_judge_is_settling_between_the_official_success_and_its_own(official):
    FLAGS["official"] = lambda elapsed: elapsed >= 10 * judge.TICK_S - 1e-9
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    j = judge.PlacedJudge(env)
    seen = []
    run(j, env, 200, lambda k, env: seen.append(j.settling))
    # ticks 1..9 before the official success, 10..HOLD + 8 the hold; `each` runs before its tick's update
    assert seen == [False] * 10 + [True] * (HOLD - 1) and j.stop == "success" and not j.settling
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    off = judge.OfficialJudge(env)
    assert not off.settling and not run(off, env, 20).settling


@pytest.mark.parametrize("flag, value", [("supported", False), ("touch", True), ("valid", False)])
def test_one_tick_without_a_check_restarts_the_hold(official, flag, value):
    def each(k, env):
        FLAGS[flag] = value if k == 30 else not value

    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    j = run(judge.PlacedJudge(env), env, 200, each)
    assert j.stop == "success" and j.stop_step == 30 + HOLD


def test_a_moving_object_is_not_at_rest(official):
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    qz = box_qadr(env) + 2

    def each(k, env):  # 2 mm a tick is 0.1 m/s, twice the checker's max_speed; still from tick 30 on
        if k < 30:
            env.mjData.qpos[qz] += 0.002

    j = run(judge.PlacedJudge(env), env, 200, each)
    assert j.stop_step == 30 + HOLD - 1


@pytest.mark.parametrize("pose, key", [("away", "centered"), ("tipped", "upright")])
def test_off_the_region_or_tipped_over_never_succeeds(official, pose, key):
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    q = box_qadr(env)
    if pose == "away":
        env.mjData.qpos[q] += 10.0  # 10 m off in x: the centre is outside the region
    else:
        env.mjData.qpos[q + 3 : q + 7] = [np.cos(np.pi / 6), np.sin(np.pi / 6), 0.0, 0.0]  # 60 deg about x: leaning
    j = run(judge.PlacedJudge(env), env, 150)
    assert j.stop is None and j.placed_ticks == 0
    assert j.checks[0][key] is False and sum(not v for v in j.checks[0].values()) == 1


@pytest.mark.parametrize("quat", [[np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
def test_a_box_flat_on_another_face_is_placed(official, quat):
    # BC6: the box leaves the floor on one face and is set on the table on another (90 deg about x; upside down)
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    q = box_qadr(env)
    env.mjData.qpos[q + 3 : q + 7] = quat
    assert run(judge.PlacedJudge(env), env, 200).stop_step == HOLD + 1


def test_a_predicate_without_release_may_stay_in_the_hands(official, monkeypatch):
    monkeypatch.setattr(Checker, "release", False)
    FLAGS["touch"] = True
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    assert run(judge.PlacedJudge(env), env, 200).stop_step == HOLD + 1


def test_without_placements_the_official_success_stands(official, monkeypatch):
    monkeypatch.setattr(Checker, "placements", 0)
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    j = run(judge.PlacedJudge(env), env, 10)
    assert j.stop == "success" and j.stop_step == 1


def test_failure_fall_and_deadline_stay_the_official_ones(official):
    FLAGS["supported"] = False
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=60)
    assert run(judge.PlacedJudge(env), env, 100).stop == "timeout"


def test_pickled_or_cloned_mid_hold_it_ends_on_the_same_tick(official):
    env = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    j = run(judge.PlacedJudge(env), env, 20)
    back, twin = pickle.loads(pickle.dumps(j)), j.clone()
    assert back.checker is None and back.placed_ticks == j.placed_ticks == 19
    env2 = FakeEnv("Bimanual-Coordination/task1", max_steps=500)
    env2.mjData.qpos[:] = env.mjData.qpos
    env2.step_50hz = env.step_50hz
    mujoco.mj_forward(env2.mjModel, env2.mjData)
    for _ in range(HOLD):
        env.tick()
        env2.tick()
        for x, e in ((j, env), (twin, env), (back, env2)):
            x.update(e)
    assert j.stop_step == twin.stop_step == back.stop_step == HOLD + 1


def test_make_judge_kinds(official):
    stub = FakeEnv()
    assert isinstance(judge.make_judge(stub), judge.StubJudge)
    with pytest.raises(ValueError, match="stub tasks place nothing"):
        judge.make_judge(stub, "placed")
    with pytest.raises(ValueError, match="one of"):
        judge.make_judge(stub, "lenient")
    real = FakeEnv("Bimanual-Coordination/task1")
    real.split = "train_raw"
    assert type(judge.make_judge(real)) is judge.OfficialJudge
    assert type(judge.make_judge(real, "placed")) is judge.PlacedJudge
