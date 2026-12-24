"""The solo mode's failure record (locomani.locoman.solo.failure): the five classes from a record, and the tracker and
the contact reader on a small MuJoCo model (a table, a free box, a pelvis with two hands) moved by hand. No LocoMan
scene and no controller."""

import types

import numpy as np
import pytest

from locomani.locoman.solo import failure as F

mujoco = pytest.importorskip("mujoco")

XML = """
<mujoco>
  <option gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="table" pos="0 0 0.2">
      <geom name="table_top" type="box" size="0.4 0.4 0.2"/>
    </body>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <geom name="box_geom" type="box" size="0.1 0.1 0.1"/>
    </body>
    <body name="pelvis" pos="0 -1 0.5">
      <freejoint/>
      <geom name="trunk" type="box" size="0.05 0.05 0.05" pos="0 -0.4 0"/>
      <body name="left_wrist_yaw_link" pos="0.139 0 0">
        <geom name="left_palm" type="box" size="0.04 0.04 0.04"/>
      </body>
      <body name="right_wrist_yaw_link" pos="-0.139 0 0">
        <geom name="right_palm" type="box" size="0.04 0.04 0.04"/>
      </body>
      <body name="left_ankle_pitch_link" pos="0.1 -0.4 -0.4">
        <geom name="left_foot" type="box" size="0.03 0.03 0.03"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


Z = 0.499  # the box 1 mm into the table top: a contact; the palms are 1 mm into its sides


class Env:
    """What the tracker reads of a LocomanEnv, on the small model; `place` moves the box and the pelvis by hand."""

    def __init__(self):
        self.mjModel = mujoco.MjModel.from_xml_string(XML)
        self.mjData = mujoco.MjData(self.mjModel)
        self.step_50hz = 0
        self.fell = False
        self._pelvis_id = self._bid("pelvis")
        self._lw_id, self._rw_id = self._bid("left_wrist_yaw_link"), self._bid("right_wrist_yaw_link")
        self.place(box=(0, 0, Z), pelvis=(0, -1, 0.5))

    def _bid(self, name):
        i = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, name)
        if i < 0:
            raise KeyError(name)
        return i

    def truth(self):
        return dict(primary_object=dict(kind="body", names=["box"], init_value=[0.0, 0.0, Z, 1, 0, 0, 0]))

    def check_fall(self):
        return self.fell, {}

    def place(self, box, pelvis):
        self.mjData.qpos[:] = [*box, 1, 0, 0, 0, *pelvis, 1, 0, 0, 0]
        mujoco.mj_forward(self.mjModel, self.mjData)

    def tick(self, tracker, judge, n=1, **where):
        for _ in range(n):
            if where:
                self.place(**where)
            self.step_50hz += 1
            tracker.update(self, judge)


def judge(stop=None, official=None, **kw):
    j = types.SimpleNamespace(stop=stop, r={}, completed_steps=0, total_steps=1, placements=lambda env: [], **kw)
    if official is not None:
        j.official_done = official
    return j


ON_TABLE = dict(box=(0, 0, Z), pelvis=(0, -1, 0.5))  # the box rests on the table, the robot stands away
HANDS_ON = dict(box=(0, 0, Z), pelvis=(0, 0, 0.5))  # both palms at the box's sides, the box still on the table
LIFTED = dict(box=(0, 0, 0.7), pelvis=(0, 0, 0.7))  # the box 0.2 m up between the palms
IN_AIR = dict(box=(0, 0, 0.7), pelvis=(0, -1, 0.7))  # the robot gone, the box left in the air


def test_classify_takes_the_first_class_that_holds():
    lifted = dict(lifted=True, drop_tick=None, official_tick=None, stop="timeout")
    cases = {
        F.STUDENT_OK: dict(stop="success", fell=True),
        "fell": dict(lifted, fell=True, drop_tick=40),
        "never_lifted": dict(lifted, lifted=False, official_tick=300),
        "dropped": dict(lifted, drop_tick=400, official_tick=900),
        "not_placed": dict(lifted, official_tick=500),
        "not_at_target": lifted,
    }
    for cls, rec in cases.items():
        assert F.classify(rec) == cls, cls
    assert F.classify(dict(stop="robot_fell")) == "fell"
    # a task whose object is no body has no lift: it is judged by the official check alone
    assert F.classify(dict(lifted=None, stop="timeout")) == "not_at_target"
    assert F.classify(dict(lifted=None, stop="timeout", official_tick=3)) == "not_placed"


def test_counts_name_every_class():
    c = F.counts([dict({"class": "fell"}), "dropped", "dropped", {"class": F.STUDENT_OK}, {}, None, "odd"])
    assert list(c)[:5] == list(F.CLASSES) and c["fell"] == 1 and c["dropped"] == 2 and c["never_lifted"] == 0
    assert c[F.STUDENT_OK] == 1 and c["unknown"] == 3
    assert "unknown" not in F.counts(["fell"]) and F.STUDENT_OK not in F.counts([])


def test_the_reader_names_who_touches_the_box():
    env = Env()
    r = F.ContactReader(env)
    assert r.box == env._bid("box")
    assert r.read(env) == dict(hands=dict(left=False, right=False), robot=False, support=True, on=["table"],
                               robot_touches=[])  # fmt: skip
    env.place(**HANDS_ON)
    got = r.read(env)
    assert got["hands"] == dict(left=True, right=True) and got["robot"] and got["support"] and got["on"] == ["table"]
    env.place(**LIFTED)
    got = r.read(env)
    assert got["robot"] and not got["support"] and got["on"] == [] and got["robot_touches"] == []
    env.place(box=(0, 0, Z), pelvis=(0.3, 0.3, 0.439))  # the palms on the table top, away from the box
    assert r.read(env)["robot_touches"] == ["table"] and not r.read(env)["robot"]
    env.place(box=(0, 0, Z), pelvis=(0.3, 0.3, 0.6))  # only the foot is in the table now: a foot's contact is left out
    assert r.read(env)["robot_touches"] == []


def test_a_box_never_taken_is_never_lifted():
    env = Env()
    t, j = F.FailureTracker(env), judge(stop=None)
    env.tick(t, j, 30, **ON_TABLE)
    env.tick(t, j, 30, **HANDS_ON)  # touched, the table still under it: no lift
    j.stop = "timeout"
    rec = t.record(env)
    assert rec["class"] == "never_lifted" and rec["lifted"] is False and rec["touch_tick"] == 31
    assert rec["lift_tick"] is None and rec["carry_ticks"] == 0 and rec["held_at_end"] and rec["max_rise_m"] == 0.0
    assert (
        rec["stop"] == "timeout" and rec["end_tick"] == 60 and rec["seen_ticks"] == 60 and rec["target_gap_m"] is None
    )
    assert rec["box_start"] == [0.0, 0.0, Z] and rec["box_moved_m"] == 0.0 and rec["official_tick"] is None


def test_a_lift_then_a_loss_away_from_the_target_is_a_drop():
    env = Env()
    t, j = F.FailureTracker(env), judge()
    env.tick(t, j, 5, **HANDS_ON)
    env.tick(t, j, F.CARRY_TICKS - 1, **LIFTED)
    assert t.lift_tick is None  # one tick short of a lift
    env.tick(t, j, 21, **LIFTED)
    assert t.lift_tick == 6
    env.tick(t, j, F.LOST_TICKS - 1, **IN_AIR)
    assert t.losses == []
    env.tick(t, j, 40, **IN_AIR)
    j.stop = "task_failure"
    rec = t.record(env)
    assert rec["class"] == "dropped" and rec["lifted"] and rec["lift_tick"] == 6 and rec["carry_ticks"] == 30
    assert rec["loss_ticks"] == [36] and rec["drop_tick"] == 36 and not rec["held_at_end"]
    assert rec["max_rise_m"] == pytest.approx(0.201) and rec["box_moved_m"] == pytest.approx(0.201)


def test_a_release_at_the_target_is_no_drop():
    """The official success within DROP_GRACE ticks of the loss: the box was let go at the target."""
    env = Env()
    t, j = F.FailureTracker(env), judge(official=False, placed_ticks=7,
                                        checks=[dict(valid=True, supported=True, still=False, upright=False)])  # fmt: skip
    env.tick(t, j, 20, **LIFTED)
    env.tick(t, j, 10, **IN_AIR)
    j.official_done = True
    env.tick(t, j, 5, **IN_AIR)
    j.stop = "timeout"
    rec = t.record(env)
    assert rec["loss_ticks"] == [21] and rec["official_tick"] == 31 and rec["drop_tick"] is None
    assert rec["class"] == "not_placed" and rec["failing_checks"] == ["still", "upright"] and rec["placed_ticks"] == 7
    late = F.FailureTracker(env)
    env.step_50hz = 0
    j2 = judge(official=False)
    env.tick(late, j2, 20, **LIFTED)
    env.tick(late, j2, F.DROP_GRACE + 10, **IN_AIR)
    j2.official_done = True  # too late for the first loss: a drop
    env.tick(late, j2, 3, **IN_AIR)
    assert late.record(env)["class"] == "dropped"


def test_carried_to_the_end_without_the_target_and_a_fall():
    env = Env()
    t, j = F.FailureTracker(env), judge(stop=None)
    env.tick(t, j, 40, **LIFTED)
    j.stop = "timeout"
    assert t.record(env)["class"] == "not_at_target" and t.record(env)["held_at_end"]
    env.fell = True
    assert t.record(env)["class"] == "fell" and t.record(env)["fell"]
    j.stop = "success"
    assert t.record(env)["class"] == F.STUDENT_OK
    # as run_student's monitor it never raises an alert
    assert t.update(env, j) == {"alert": False, "reason": None}


def test_the_target_gap_is_measured_to_the_primary_objects_surface(monkeypatch):
    env = Env()
    t = F.FailureTracker(env)
    box, table = env._bid("box"), env._bid("table")
    other = types.SimpleNamespace(object=types.SimpleNamespace(body=table), name="other")
    mine = types.SimpleNamespace(object=types.SimpleNamespace(body=box), name="mine")
    j = judge(stop="timeout")
    j.placements = lambda env: [other, mine]
    seen = []

    def region_surface(data, pred):
        seen.append(pred.name)
        return dict(center=np.array([0.3, 0.4, 0.0]))

    import locomani.locoman.judge as J

    monkeypatch.setattr(J, "region_surface", region_surface)
    env.tick(t, j, 2, **ON_TABLE)
    assert t.record(env)["target_gap_m"] == pytest.approx(0.5) and seen == ["mine"]


def test_a_task_without_a_body_has_no_lift():
    env = Env()
    env.truth = lambda: dict(primary_object=dict(kind="site", names=["x"], init_value=[0, 0, 0]))
    t, j = F.FailureTracker(env), judge(stop=None)
    env.tick(t, j, 5)
    j.stop = "timeout"
    rec = t.record(env)
    assert rec["lifted"] is None and rec["class"] == "not_at_target" and "touch_tick" not in rec
    assert F.ContactReader(env).read(env)["on"] == []
