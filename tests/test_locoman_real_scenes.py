"""The LocoMan runtime on the real scenes of the dataset (`LocomanConfig().data_root`), without SONIC or a policy.

In conftest.SIM_TEST_FILES: skipped unless --run-sim (they load about 120 scene models, under a minute); a missing scene
skips its test.
"""

import copy
import json
import pickle

import numpy as np
import pytest

from locomani.locoman import g1, judge, manifest
from locomani.locoman.config import LocomanConfig

mujoco = pytest.importorskip("mujoco")
CFG = LocomanConfig()


class SceneEnv:
    """The attributes OfficialJudge reads, on a real LocoMan scene, with plain physics (no SONIC: the robot slumps)."""

    def __init__(self, model, task_id):
        self.mjModel, self.mjData = model, mujoco.MjData(model)
        mujoco.mj_forward(model, self.mjData)
        self.task_id, self.split, self.cfg = task_id, "eval_official", CFG
        self.spec = {"max_steps_50hz": 10**6}
        self.step_50hz = 0
        self._pelvis_id = model.body(g1.PELVIS_BODY).id

    def tick(self, src=None):
        """Ten substeps then mj_forward, as LocomanEnv does; or take `src`'s state (mj_copyData is not in mujoco 3.3)."""
        if src is None:
            for _ in range(10):
                mujoco.mj_step(self.mjModel, self.mjData)
            self.step_50hz += 1
        else:
            spec = mujoco.mjtState.mjSTATE_INTEGRATION
            state = np.empty(mujoco.mj_stateSize(src.mjModel, spec))
            mujoco.mj_getState(src.mjModel, src.mjData, state, spec)
            mujoco.mj_setState(self.mjModel, self.mjData, state, spec)
            self.step_50hz = src.step_50hz
        mujoco.mj_forward(self.mjModel, self.mjData)


def _scene(task, rel=None):
    data = CFG.path("data_root")
    xml = data / (rel or f"eval_tasks_six_categories/{task}/scene_00/scene_43dof.xml")
    if not xml.is_file():
        pytest.skip(f"LocoMan scene missing: {xml}")
    return mujoco.MjModel.from_xml_path(str(xml))


@pytest.mark.parametrize("task", manifest.PILOT_TASKS + manifest.RETENTION_CHECK_TASKS)
def test_official_judge_pickles_on_the_real_scene(task):
    model = _scene(task)
    env = SceneEnv(model, task)
    j = judge.OfficialJudge(env)
    for _ in range(10):
        env.tick()
        j.update(env)
    back = pickle.loads(pickle.dumps(j))
    env2 = SceneEnv(copy.deepcopy(model), task)
    for _ in range(40):
        env.tick()
        env2.tick(src=env)
        j.update(env)
        back.update(env2)
        assert json.dumps(back.r, sort_keys=True, default=str) == json.dumps(j.r, sort_keys=True, default=str)
    assert back.stop == j.stop and back.checker.ctx.model is env2.mjModel


def test_every_usable_pilot_train_scene_builds_the_official_checker():
    scoring = g1.official_module(CFG.path("official_root"), "sync_eval_mujoco_gr00t.scoring")
    for task in manifest.PILOT_TASKS:
        entries = manifest.disjoint_scenes(task)
        usable = set(manifest.scenes(task, "train_raw"))
        for i, entry in enumerate(entries):
            model = _scene(task, entry["xml_rel_to_data"])
            if i in usable:
                scoring.checker_for(task)(model, hold_seconds=0.0)
            else:
                with pytest.raises(ValueError, match="Missing geom"):
                    scoring.checker_for(task)(model, hold_seconds=0.0)
