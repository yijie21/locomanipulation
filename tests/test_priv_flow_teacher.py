"""Offline contracts for the privileged flow teacher."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_priv_human_demos import hindsight_goal
from priv_features import (
    OnnxFlowPolicy,
    compute_priv_obs80,
    compute_static_frac,
    extract_live_priv_obs80,
    pack_obs_history,
    projected_gravity_wxyz,
    verify_official_success,
)
from probe_priv_flow_teacher import evaluate_priv_verdict


def test_se2_invariance():
    points = np.random.default_rng(5).normal(size=(8, 3))

    def frame(angle, shift):
        c, s = np.cos(angle), np.sin(angle)
        r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        pelvis, box, goal, left, right = points[:5] @ r.T + shift
        linear, angular, velocity = points[5:] @ r.T
        yaw = 0.42 + angle
        w, z = np.cos(yaw / 2), np.sin(yaw / 2)
        a, b = np.cos(0.15), np.sin(0.15)
        gravity = projected_gravity_wxyz(np.array([w * a, w * b, z * b, z * a]))
        return compute_priv_obs80(
            np.r_[np.arange(43), gravity],
            pelvis,
            yaw,
            linear,
            angular,
            box,
            velocity,
            angle - 0.23,
            0.09,
            left,
            right,
            "I07",
            goal,
            0.8,
        )

    obs = frame(0, [0, 0, 0])
    assert obs.shape == (80,) and obs.dtype == np.float32
    np.testing.assert_allclose(obs, frame(2.19, [2, -4, 0]), atol=1e-5, rtol=0)
    np.testing.assert_array_equal(obs[75:79], [0, 1, 0, 1])
    np.testing.assert_allclose(obs[43:46], [0, -np.sin(0.3), -np.cos(0.3)], atol=1e-6)


def test_live_velocity_and_box_yaw():
    view = Mock()
    quat = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2)
    view.pelvis.return_value = dict(pos=np.zeros(3), quat=quat, yaw=np.pi / 2)
    view.target.return_value = dict(pos=np.ones(3), quat=quat, lift_m=0.0)
    view.wrist.return_value = dict(palm=np.zeros(3))
    env = SimpleNamespace(
        view=view, adapter=SimpleNamespace(rootva=0), data=SimpleNamespace(qpos=np.arange(43), qvel=np.arange(6.0))
    )
    args = (env, np.arange(43), "I10", np.zeros(3), 0.0)
    obs, prev = extract_live_priv_obs80(*args, None)
    np.testing.assert_allclose(obs[47:53], [1, 0, 2, 3, 4, 5], atol=1e-6)
    np.testing.assert_allclose(obs[56:61], [0, 0, 0, 1, 0], atol=1e-6)
    view.target.return_value["pos"] = prev + [0, 0.02, 0]
    obs, _ = extract_live_priv_obs80(*args, prev)
    np.testing.assert_allclose(obs[56:59], [1, 0, 0], atol=1e-6)


@pytest.mark.parametrize("ablation", ["no_history", "no_goal", "proprio_only"])
def test_history_ablation(ablation):
    history = np.arange(1, 16 * 80 + 1, dtype=np.float32).reshape(16, 80)
    original = history.copy()
    packed = pack_obs_history(history, ablation=ablation)
    expected = original[[0, 5, 10, 15]]
    if ablation == "no_history":
        expected[:] = original[-1]
    elif ablation == "no_goal":
        expected[:, [62, 63, 64, 65, 66, 67, 74, 79]] = 0
    else:
        expected[:, 53:75] = 0
        expected[:, 78:80] = 0
    np.testing.assert_array_equal(packed, expected.flatten())
    np.testing.assert_array_equal(history, original)


def test_ablation_constants():
    pytest.importorskip("torch")
    import priv_features as features
    import train_priv_flow_teacher as train

    assert train.ABLATIONS == features.ABLATIONS
    for mode in features.ABLATIONS:
        assert train.ablation_lags(mode) == features.ablation_lags(mode)
        assert train.MASKS.get(mode, ()) == features.ablation_mask_indices(mode)
    assert train.GOAL_OBS_INDICES == features.GOAL_OBS_INDICES
    assert train.PROPRIO_MASK_INDICES == features.PROPRIO_MASK_INDICES


def test_history_and_static():
    frames = np.repeat(np.arange(20)[:, None], 80, axis=1)
    for size, ticks in [(1, [0] * 4), (8, [0, 0, 2, 7]), (20, [4, 9, 14, 19])]:
        packed = pack_obs_history(frames[:size])
        assert packed.dtype == np.float32 and packed.shape == (320,)
        np.testing.assert_array_equal(packed.reshape(4, 80), frames[ticks])
    states = np.zeros((3, 46))
    states[1, 33] = 1
    states[2, 2] = 0.01
    assert compute_static_frac(states) == 0.5


@pytest.mark.parametrize("origin_z", [0.75, 0.0])
def test_hindsight_matches_winning_height(origin_z):
    goal = dict(pos=np.array([1.0, 2.0, 0.88]), surface_z=0.75)
    final = np.array([1.0, 2.0, origin_z])
    pos, surface = hindsight_goal(
        False,
        0.08,
        0.4,
        False,
        goal,
        final,
        1.0,
        0.13,
        box_bottom_z=0.75,
        box_center_z=0.5 * (0.75 + 1.01),
    )
    np.testing.assert_array_equal(pos, goal["pos"])
    assert surface == goal["surface_z"]


def test_hindsight_filter():
    goal = dict(pos=np.array([1, 2, 3]), surface_z=1.0)
    final = np.array([2, 1, 0.9])
    kwargs = dict(
        fell=False, max_lift=0.08, dist_moved=0.4, won=False, goal=goal, box_final=final, up_cos=0.85, half_z=0.2
    )
    pos, surface = hindsight_goal(**kwargs)
    np.testing.assert_allclose(pos, [2, 1, 1.1])
    assert surface == 0.9
    pos, surface = hindsight_goal(**(kwargs | dict(won=True)))
    assert pos is goal["pos"] and surface == 1
    for change in [
        dict(fell=True),
        dict(max_lift=0.079),
        dict(dist_moved=0.39),
        dict(up_cos=0.84),
        dict(box_final=np.zeros(3)),
    ]:
        assert hindsight_goal(**(kwargs | change)) is None


@pytest.mark.parametrize(
    "raw,status,success,won",
    [
        (None, "success", True, False),
        (100, "failed", True, False),
        (100, "success", False, False),
        (99.8, "success", True, False),
        (99.9, "success", True, True),
    ],
)
def test_verifier(raw, status, success, won):
    observer = Mock(step=5, last_step=4)
    observer.scorer.finish.return_value = dict(official_score=raw, status=status, success=success)
    assert verify_official_success(SimpleNamespace(stage_observer=observer)) == (won, raw or 0.0)
    observer._sample.assert_called_once_with(final=True)
    observer.scorer.finish.assert_called_once_with(at_deadline=False)


@pytest.mark.parametrize(
    "wins,static,rate,label",
    [
        (18, 0.1, 100, "STRONG_GO"),
        (18, 0.11, 100, "CONDITIONAL_GO"),
        (18, 0.1, 99, "CONDITIONAL_GO"),
        (6, 0.5, 5, "CONDITIONAL_GO"),
        (5, 0, 500, "NO_GO"),
    ],
)
def test_verdict(wins, static, rate, label):
    assert evaluate_priv_verdict(60, 3, wins, static, rate) == dict(k1_sr=0.05, k4_sr=wins / 60, verdict=label)


def test_dataset_boundaries(tmp_path):
    torch = pytest.importorskip("torch")
    from train_priv_flow_teacher import load_data, sample_chunks

    path = tmp_path / "data.npz"
    obs = np.repeat(np.arange(24, dtype="f")[:, None], 80, axis=1)
    np.savez(path, priv_obs=obs, actions=obs[:, :78], ep_starts=[0, 4], ep_lengths=[4, 20])
    data, stats = load_data(path, "cpu")
    history, actions = sample_chunks(data, torch.tensor([2, 4, 23]))
    np.testing.assert_array_equal(history[:, ::80], [[0, 0, 0, 2], [4] * 4, [8, 13, 18, 23]])
    np.testing.assert_array_equal(actions[0, :, 0], [2] + [3] * 39)
    np.testing.assert_array_equal(actions[2, :, 0], [23] * 40)
    all_frames, _ = sample_chunks(data, torch.arange(24))
    torch.testing.assert_close(stats[0], all_frames.mean(0))
    torch.testing.assert_close(stats[1], all_frames.std(0, unbiased=False))


def test_flow_export_and_sampling(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from train_priv_flow_teacher import PrivFlowDiT, export_model

    torch.manual_seed(8)
    model = PrivFlowDiT(d=32, n_heads=4, n_layers=2)
    with torch.no_grad():
        for block in model.blocks:
            block.adaln.weight.normal_(std=0.05)
    stats = [torch.zeros(320), torch.ones(320), torch.ones(78), torch.full((78,), 2.0)]
    export_model(model, stats, tmp_path)
    policy = OnnxFlowPolicy(tmp_path / "priv_flow.onnx", tmp_path / "priv_flow_meta.json")
    x, t, obs = torch.randn(3, 40, 78), torch.rand(3), torch.randn(3, 320)
    v = model(x, t, obs).detach().numpy()
    assert v.shape == (3, 40, 78)
    actual = policy.sess.run(None, dict(x_t=x.numpy(), t=t.numpy(), obs=obs.numpy()))[0]
    assert np.abs(v - actual).max() < 1e-4
    sample = policy.predict(obs[0].numpy(), 17)
    assert sample.shape == (40, 78) and sample.dtype == np.float32
    np.testing.assert_array_equal(sample, policy.predict(obs[0].numpy(), 17))
    assert not np.array_equal(sample, policy.predict(obs[0].numpy(), 18))
    initial = torch.from_numpy(np.random.default_rng(17).standard_normal((1, 40, 78)).astype("f"))
    expected = initial + model(initial, torch.zeros(1), obs[:1])
    np.testing.assert_allclose(policy.predict(obs[0].numpy(), 17, 1), 2 * expected.detach().numpy()[0] + 1, atol=1e-5)
