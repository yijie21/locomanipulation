"""The humano shim against the official LocoMan SonicController (needs onnxruntime and the SONIC files)."""

import pickle

import numpy as np
import pytest

from locomani.locoman import g1
from locomani.locoman.config import LocomanConfig

pytest.importorskip("onnxruntime")
CFG = LocomanConfig()
pytestmark = pytest.mark.skipif(bool(CFG.problems()), reason="SONIC files or the official LocoMan repo missing")


@pytest.fixture(scope="module")
def shim():
    from locomani.locoman.sonic import SonicController

    return SonicController(CFG)


@pytest.fixture(scope="module")
def official():
    module = g1.official_module(CFG.path("official_root"), "sync_eval_mujoco.sonic")
    return module.SonicController(CFG.path("sonic_dir"), parameters=CFG.path("parameters_hpp"), threads=1)


def states(n, seed=0):
    from locomani.locoman.sonic import RobotState

    rng = np.random.default_rng(seed)
    params = g1.load_parameters(CFG)
    for _ in range(n):
        quat = g1.quat_normalize(np.r_[1.0, 0.05 * rng.standard_normal(3)])
        yield RobotState(
            body_q=params["default_angles"] + 0.05 * rng.standard_normal(29),
            body_dq=0.2 * rng.standard_normal(29),
            base_quat=quat,
            base_ang_vel=0.1 * rng.standard_normal(3),
            pelvis_z=0.78,
        )


def test_parameters_and_permutation():
    p = g1.load_parameters(CFG)
    assert np.array_equal(p["mujoco_to_isaaclab"], g1.MUJOCO_TO_ISAACLAB)
    assert np.array_equal(p["mujoco_to_isaaclab"][p["isaaclab_to_mujoco"]], np.arange(29))
    assert np.allclose(g1.effort_limit(p), 4.0 * p["g1_action_scale"] * p["kps"])
    p["kps"][0] = -1.0  # callers get copies
    assert g1.load_parameters(CFG)["kps"][0] != -1.0


def test_step_matches_the_official_action(shim, official):
    shim.reset()
    official.reset()
    token = np.asarray(shim.initial_token, dtype=np.float64)
    for rs in states(6):
        cmd = shim.step(rs, token)
        target, _raw, obs = official.action(
            token, rs.body_q, rs.body_dq, rs.base_ang_vel, g1.gravity_body(rs.base_quat)
        )
        assert np.array_equal(cmd.q_target, target)
        assert np.array_equal(shim.last_obs, obs)
        assert np.array_equal(cmd.kp, shim.kps) and np.array_equal(cmd.kd, shim.kds)
        assert not cmd.dq_target.any() and not cmd.tau_ff.any()


def test_log_state_only_appends_without_inference(shim):
    shim.reset()
    rs = next(states(1, seed=3))
    before = shim.last_action
    shim.log_state_only(rs)
    hist = shim.get_state()["history"]
    order = shim.mujoco_to_isaaclab
    want = np.concatenate(
        [
            rs.base_ang_vel,
            (rs.body_q - shim.default_angles)[order],
            rs.body_dq[order],
            before,
            g1.gravity_body(rs.base_quat),
        ]
    )
    assert np.array_equal(hist[-1], want)
    assert np.array_equal(shim.last_action, before)


def test_state_round_trip_reproduces_the_next_command(shim):
    shim.reset(reload_model=True)
    token = np.asarray(shim.initial_token, dtype=np.float64)
    seq = list(states(5, seed=7))
    for rs in seq[:3]:
        shim.step(rs, token)
    state = pickle.loads(pickle.dumps(shim.get_state()))
    a = [shim.step(rs, token).q_target for rs in seq[3:]]
    shim.set_state(state)
    b = [shim.step(rs, token).q_target for rs in seq[3:]]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    with pytest.raises(ValueError):
        shim.set_state({"history": np.zeros((9, 93)), "last_action": np.zeros(29)})
