"""LocomanEnv on the stub scene: settle and stand, truth(), snapshots and hashes, run_student (needs onnxruntime)."""

from collections import deque

import numpy as np
import pytest

from locomani.locoman.config import LocomanConfig

CFG = LocomanConfig()


def test_real_split_without_data_names_the_missing_file(tmp_path):
    pytest.importorskip("mujoco")
    from locomani.locoman.env import LocomanEnv

    cfg = LocomanConfig(data_root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="eval_timeouts"):
        LocomanEnv(cfg, "Bimanual-Coordination/task1", split="eval_official", render=False)
    with pytest.raises(ValueError, match="split"):
        LocomanEnv(cfg, "Bimanual-Coordination/task1", split="test", render=False)
    with pytest.raises(ValueError, match="scene 0 of Bimanual-Coordination/task1 is excluded: an older hand truck"):
        LocomanEnv(cfg, "Bimanual-Coordination/task1", scene_idx=0, split="train_raw", render=False)


onnx = pytest.mark.skipif(
    __import__("importlib").util.find_spec("onnxruntime") is None or bool(CFG.problems()),
    reason="needs onnxruntime, the SONIC files and the official LocoMan repo",
)


@pytest.fixture(scope="module")
def env():
    from locomani.locoman.env import LocomanEnv

    e = LocomanEnv(CFG, "Stub/stand", split="stub", render=False)
    yield e
    e.close()


@onnx
def test_settle_and_stand(env):
    obs = env.reset()
    assert obs["video"] == {} and obs["_raw_ego_rgb"] is None
    assert obs["state"]["left_hand"].shape == (1, 1, 7)
    assert env.step_50hz == 0 and env.substeps_50hz == 40
    token = np.r_[env.sonic_ctrl.initial_token, 0.0, 0.0]
    for _ in range(100):
        _obs, info, done, outcome = env.step(token, render_obs=False)
        assert not done, outcome
    assert info["pelvis_z"] > 0.70 and info["pelvis_tilt_deg"] < 10.0
    assert env.get_zero_oracle_50hz_vec().shape == (154,)
    assert env.get_flat_state43().shape == (43,)


@onnx
def test_truth(env):
    env.reset()
    t = env.truth()
    assert t["step"] == 0 and t["task_id"] == "Stub/stand"
    assert set(t["free_bodies"]) == {"pelvis", "stub_box"}
    assert np.allclose(t["free_bodies"]["stub_box"]["pos"], t["primary_object"]["pos"])
    assert t["primary_object"]["kind"] == "body" and t["primary_object"]["quat"].shape == (4,)
    assert set(t["wrists"]) == {"left", "right"} and t["pelvis"]["pos"][2] > 0.7
    assert 0.0 <= t["hands"]["left"] <= 1.0 and t["hands"]["left_cmd"] == 0.0
    env.step(np.r_[env.sonic_ctrl.initial_token, 1.0, 1.0], render_obs=False)
    t = env.truth()
    assert t["step"] == 1 and t["hands"]["right_cmd"] == 1.0
    assert {"obj_z", "dist_to_goal_xy", "success_hold", "ever_engaged"} <= set(t["task"])


@onnx
def test_snapshot_restore_replays_bit_for_bit(env):
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.snapshot import capture_snapshot, restore_snapshot, state_hash

    env.reset()
    rng = np.random.default_rng(5)
    token = env.sonic_ctrl.initial_token
    actions = [np.r_[token + 0.02 * rng.standard_normal(64), rng.uniform(0, 1, 2)] for _ in range(40)]
    for a in actions[:10]:
        env.step(a, render_obs=False)
    judge = StubJudge(env)
    snap = capture_snapshot(env, judge, deque([np.zeros(3)], maxlen=16), deque(), 3, env.step_50hz)
    h0 = state_hash(env)
    first = []
    for a in actions[10:]:
        env.step(a, render_obs=False)
        first.append(state_hash(env))
    j2, hist, queue, q, tick = restore_snapshot(env, snap)
    assert state_hash(env) == h0 and (q, tick) == (3, 10) and hist.maxlen == 16 and j2 is not judge
    second = []
    for a in actions[10:]:
        env.step(a, render_obs=False)
        second.append(state_hash(env))
    assert first == second


@onnx
def test_a_step_leaves_kinematics_and_contacts_at_the_new_state(env):
    import mujoco

    env.reset()
    for _ in range(5):
        env.step(np.r_[env.sonic_ctrl.initial_token, 1.0, 1.0], render_obs=False)
    d = env.mjData
    xpos, ncon, contacts = d.xpos.copy(), d.ncon, d.contact.pos[: d.ncon].copy()
    mujoco.mj_forward(env.mjModel, d)  # what the official physics.step ends with
    assert np.array_equal(d.xpos, xpos) and d.ncon == ncon and np.array_equal(d.contact.pos[:ncon], contacts)


@onnx
def test_run_student_records_and_continues(env):
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.monitor import PhysicalMonitor
    from locomani.locoman.policy import FakePolicy
    from locomani.locoman.rollout import run_student

    policy = FakePolicy.standing(env.sonic_ctrl, noise_scale=0.02, with_features=True)
    env.reset()
    rec = run_student(env, StubJudge(env), policy, ep_seed=9, max_ticks=25, monitor=PhysicalMonitor(env))
    assert rec["stop"] == "max_ticks" and rec["ticks"] == 25 and rec["actions"].shape == (25, 66)
    assert rec["chunk_idx"].tolist() == [0] * 10 + [1] * 10 + [2] * 5
    assert len(rec["queries"]) == 3 and rec["queries"][1]["tick"] == 10
    q = rec["queries"][0]
    assert (
        q["prop_hist"].shape == (16, 154)
        and q["vis_tokens"].shape == (32, 2048)
        and q["action_chunk"].shape == (40, 66)
    )
    more = run_student(env, None, policy, ep_seed=9, start=rec["carry"], max_ticks=5)
    assert more["start_tick"] == 25 and more["chunk_idx"].tolist() == [2] * 5
    # the same seed from a fresh reset gives the same actions
    env.reset()
    again = run_student(env, StubJudge(env), policy, ep_seed=9, max_ticks=30)
    assert np.array_equal(again["actions"], np.concatenate([rec["actions"], more["actions"]]))


@onnx
def test_run_student_follows_the_configured_cadence():
    from locomani.locoman.env import LocomanEnv
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.policy import FakePolicy
    from locomani.locoman.rollout import run_student

    e = LocomanEnv(LocomanConfig(exec_steps=30), "Stub/stand", split="stub", render=False)
    try:
        policy = FakePolicy.standing(e.sonic_ctrl, noise_scale=0.02)
        e.reset()
        rec = run_student(e, StubJudge(e), policy, ep_seed=9, max_ticks=35)
        assert rec["chunk_idx"].tolist() == [0] * 30 + [1] * 5 and rec["queries"][1]["tick"] == 30
        e.reset()
        rec = run_student(e, StubJudge(e), policy, ep_seed=9, max_ticks=12, exec_steps=5)  # an explicit value wins
        assert rec["chunk_idx"].tolist() == [0] * 5 + [1] * 5 + [2] * 2
    finally:
        e.close()


@onnx
def test_a_perturbed_start_survives_a_nominal_reset_and_restore(env):
    # a pool root of a perturbed start (bench config.PERTURBED_START) is run after a plain env.reset(): the snapshot alone
    # has to carry the stance, so the same actions from it end in the same state
    from collections import deque

    from locomani.locoman.judge import StubJudge
    from locomani.locoman.policy import FakePolicy
    from locomani.locoman.rollout import initial_history, run_student
    from locomani.locoman.snapshot import capture_snapshot, replay_actions, state_hash

    b = env.im.base_qpos
    env.reset()
    nominal_xy = env.mjData.qpos[b : b + 2].copy()
    env.reset(stance_offset_xy_yaw=(-0.12, 0.08, 10.0))
    assert np.linalg.norm(env.mjData.qpos[b : b + 2] - nominal_xy - (-0.12, 0.08)) < 0.03
    judge = StubJudge(env)
    run_student(env, judge, FakePolicy.standing(env.sonic_ctrl, noise_scale=0.02), ep_seed=4, max_ticks=20)
    snap = capture_snapshot(env, judge, initial_history(env), deque(), 0, int(env.step_50hz))
    stand = [np.r_[env.sonic_ctrl.initial_token, 0, 0].astype(np.float32)] * 15
    for a in stand:
        env.step(a, render_obs=False)
    perturbed = state_hash(env)
    env.reset()
    assert replay_actions(env, snap, stand) == perturbed


@onnx
def test_stub_lift_task_success_rule(env):
    from locomani.locoman.env import LocomanEnv

    lift = LocomanEnv(CFG, "Stub/lift_box", split="stub", render=False)
    lift.reset()
    m, d = lift.mjModel, lift.mjData
    adr = m.jnt_qposadr[m.body_jntadr[m.body("stub_box").id]]
    hold = lift.stub.lift_hold
    outcome = None
    for _ in range(hold):
        d.qpos[adr + 2] = lift._init_obj_pos[2] + 0.15
        d.qvel[:] = 0.0
        _obs, _info, _done, outcome = lift.step(np.r_[lift.sonic_ctrl.initial_token, 0, 0], render_obs=False)
    assert outcome == "success"
    lift.close()
