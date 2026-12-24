"""Offline collection, replay, acceptance and resume contracts."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import collect_gr00t_failure_roots as collect
import render_recovered_to_lerobot as render
import rescue_gr00t_roots_cpu as rescue


def test_failure_priority_and_progress():
    first = dict(
        tick=1, fell=False, fatal=False, stage=0, box_lift_m=0.0, box_to_goal_xy=2.0, pelvis_to_box_xy=1.0, hand_to_box=0.6
    )
    records = [first, dict(first, tick=2)]
    assert collect.detect_failure_tick(records) == (0, "stall")
    records.append(dict(first, tick=3, hand_to_box=0.55))
    assert collect.detect_failure_tick(records) == (3, "stall")
    records.append(dict(first, tick=4, pelvis_to_box_xy=0.94))
    assert collect.detect_failure_tick(records) == (4, "stall")
    records.extend([dict(first, tick=5, stage=1), dict(first, tick=6, pelvis_to_box_xy=0.5, hand_to_box=0.1)])
    assert collect.detect_failure_tick(records) == (5, "stall")
    records.append(dict(first, tick=7, box_to_goal_xy=1.94))
    assert collect.detect_failure_tick(records) == (7, "stall")
    records.extend([dict(first, tick=8, box_lift_m=0.08), dict(first, tick=9, box_lift_m=-0.16)])
    assert collect.detect_failure_tick(records) == (9, "drop")
    records.append(dict(first, tick=10, fatal=True))
    assert collect.detect_failure_tick(records) == (10, "fatal")
    records.append(dict(first, tick=11, fell=True))
    assert collect.detect_failure_tick(records) == (11, "fall")


@pytest.mark.parametrize(
    "fail,minimum,expected",
    [
        (800, 50, [700, 550, 350]),
        (300, 50, [200, 50]),
        (120, 50, [50]),
        (49, 50, []),
        (0, 0, [0]),
    ],
)
def test_candidates(fail, minimum, expected):
    assert rescue.build_takeover_candidates(fail, 900, [450, 100, 250, 100], minimum) == expected
    assert rescue.build_takeover_candidates(fail, 0, [100], minimum) == []


@pytest.fixture
def env(monkeypatch):
    env = Mock()
    env.view.goal.return_value = dict(pos=np.ones(3), surface_z=1.0)
    env.view.pelvis.return_value = dict(pos=np.ones(3), up_cos=1.0)
    env.view.target.return_value = dict(pos=np.zeros(3), lift_m=0.0)
    env.wrist_pose.return_value = dict(palm=np.ones(3))
    env.step_50hz.return_value = dict(stage=0, success=False)
    for module in (collect, rescue):
        monkeypatch.setattr(module, "build_state46_indices", Mock())
        monkeypatch.setattr(module, "verify_official_success", Mock(return_value=(False, 0.0)))
    monkeypatch.setattr(collect, "live_frame", Mock(return_value=dict(state46=np.zeros(46))))
    return env


@pytest.mark.parametrize("outcome,ticks", [("stall", 4), ("drop", 3), ("win", 1)])
def test_rollout(env, tmp_path, outcome, ticks):
    args = SimpleNamespace(
        max_ticks=10,
        exec_steps=2,
        stall_stop_ticks=3,
        min_ticks_before_stall_stop=4,
        drop_stop_ticks=2,
        out_dir=tmp_path,
    )
    policy = Mock()
    policy.predict.return_value = np.ones((2, 78), np.float32)
    if outcome == "drop":
        env.view.target.side_effect = [dict(pos=np.zeros(3), lift_m=h) for h in (0.1, -0.2, -0.2)]
    if outcome == "win":
        env.step_50hz.return_value = dict(stage=3, success=True)
        collect.verify_official_success.return_value = True, 100.0
    row = collect.rollout(args, env, policy, "I06", 2, (5, 7))
    assert row["ticks"] == ticks
    assert [c.kwargs["seed"] for c in policy.predict.call_args_list] == [
        collect.deterministic_seed("gr00t_train_collect", "I06", 2, 7, t) for t in range(0, ticks, 2)
    ]
    if outcome == "win":
        assert row["root_file"] is row["t_fail"] is row["fail_reason"] is None
        with np.load(tmp_path / "self_winners/I06_w0002.npz") as data:
            assert data["score"] == 100 and data["source"] == "gr00t_self_win"
    else:
        assert row["fail_reason"] == outcome and row["t_fail"] == (2 if outcome == "drop" else 0)
        with np.load(tmp_path / row["root_file"]) as data:
            assert set(data.files) == {
                "task",
                "idx",
                "spatial_seed",
                "ep_seed",
                "actions",
                "states46",
                "t_fail",
                "fail_reason",
                "max_stage",
                "max_lift_m",
                "official_score",
                "static_frac",
                "fell",
            }
            assert data["actions"].dtype == data["states46"].dtype == np.float32


def test_rescue(env, tmp_path, monkeypatch):
    args = SimpleNamespace(
        onnx="a",
        meta="b",
        eval_config="c",
        max_ticks=4,
        rewind_offsets=[2, 3],
        min_takeover_tick=1,
        k_branches=3,
        exec_steps=2,
        flow_steps=8,
        noise_scale=1.0,
        max_static=0.15,
        out_dir=tmp_path,
    )
    path = tmp_path / "I10_f0003.npz"
    prefix = np.arange(312, dtype=np.float32).reshape(4, 78)
    np.savez(path, task="I10", idx=3, spatial_seed=42, ep_seed=7, actions=prefix, t_fail=4, fail_reason="fall")
    policy = Mock(ablation="none")
    policy.predict.return_value = np.zeros((2, 78), np.float32)
    monkeypatch.setattr(rescue, "policy_for", Mock(return_value=policy))
    monkeypatch.setattr(rescue, "environment", Mock(return_value=env))
    monkeypatch.setattr(
        rescue, "extract_live_priv_obs80", Mock(side_effect=[(np.full(80, i), None) for i in (0, 0, 0, 0, 0, 1, 2, 3)])
    )
    rescue.verify_official_success.return_value = True, 100.0
    row = rescue.rescue_root((args, path))
    assert row["status"] == "rescued" and [t["fluid_won"] for t in row["trials"]] == [False, True]
    assert env.reset.call_args_list == [call(spatial_seed=42)] * 2
    assert [c.args[1] for c in policy.predict.call_args_list] == [[7, 2, b, 2] for b in range(2)]
    expected = np.vstack([prefix[:2], policy.predict.return_value])
    np.testing.assert_array_equal([c.args[0] for c in env.step_50hz.call_args_list], np.tile(expected, (2, 1)))
    selection = SimpleNamespace(
        tasks=["I10"],
        winners_dirs=[tmp_path / "winners"],
        max_static=0.15,
        max_episodes_per_task=1,
        shard_index=0,
        num_shards=1,
    )
    [(task, winner, stem)] = render.select_winners(selection)
    with np.load(winner) as data:
        np.testing.assert_array_equal(data["actions"], expected)
        assert data["states46"].shape == (4, 46) and data["priv_obs"].shape == (4, 80)
        assert data["branch"] == 1 and data["prefix_frac"] == 0.5
    args.min_takeover_tick = 4
    skipped = rescue.rescue_root((args, path))
    assert skipped["status"] == "skipped_too_early" and not skipped["trials"]
    rescue.policy_for.assert_called_once()
    with pytest.raises(ValueError, match="identity mismatch"):
        rescue.rescue_root((args, path.rename(tmp_path / "I10_f0004.npz")))
    summary = rescue.summarize([row, skipped], 2)
    assert summary["fluid_sr_all"] == 0.5 and summary["fluid_sr_attempted"] == 1
    assert summary["winner_median_takeover_tick"] == 2 and summary["roots_per_hour"] == 3600


def test_cli_resume(env, tmp_path, monkeypatch):
    for name in ("PersistentStack", "_terminate_proc", "_wait_for_socket", "GrootPolicyClient"):
        monkeypatch.setattr(collect, name, Mock())
    monkeypatch.setattr(collect.subprocess, "Popen", Mock())
    monkeypatch.setattr(collect, "HumanoidDojoEnv", Mock(return_value=env))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    collect.GrootPolicyClient.return_value.predict.return_value = np.zeros((40, 78), np.float32)
    argv = [
        "collect",
        "--checkpoint",
        "model",
        "--gpu",
        "0",
        "--tasks",
        "I07",
        "--episodes-per-task",
        "1",
        "--out-dir",
        str(tmp_path),
        "--max-ticks",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    collect.main()
    collect.main()
    collect.PersistentStack.assert_called_once()
    env.reset.assert_called_once_with(spatial_seed=collect.deterministic_seed("gr00t_train_fail_spatial", "I07", 0))
    assert json.loads((tmp_path / "collection_results.json").read_text())["overall"]["fail_reasons"] == {"stall": 1}
    monkeypatch.setattr(rescue, "ProcessPoolExecutor", Mock(return_value=nullcontext(SimpleNamespace(map=map))))
    cpu = ["rescue", "--roots-dir", str(tmp_path), "--onnx", "a", "--meta", "b", "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", cpu)
    rescue.main()
    cpu[2] = str(tmp_path / "roots")
    rescue.main()
    rescue.ProcessPoolExecutor.assert_called_once()
    assert json.loads((tmp_path / "rescue_results.json").read_text())["overall"]["skipped_too_early"] == 1
    for module, base in [(collect, argv), (rescue, cpu)]:
        for value in ("0", "41", "5"):
            monkeypatch.setattr(sys, "argv", [*base, "--exec-steps", value])
            with pytest.raises(SystemExit):
                module.main()


def test_resolve_takeover_tick(tmp_path):
    actions = np.zeros((10, 78), np.float32)
    direct = dict(actions=actions, spatial_seed=7, takeover_tick=4)
    assert render.resolve_takeover_tick(direct, "R03_r0001", None) == 4

    wdir = tmp_path / "winners"
    wdir.mkdir()
    np.savez(wdir / "R03_r0001.npz", actions=actions, spatial_seed=7, takeover_tick=6)
    legacy = dict(actions=actions, spatial_seed=7)
    assert render.resolve_takeover_tick(legacy, "d0_R03_r0001", [wdir]) == 6
    with pytest.raises(ValueError, match="mismatch"):
        render.resolve_takeover_tick(dict(actions=actions, spatial_seed=9), "d0_R03_r0001", [wdir])
    with pytest.raises(ValueError, match="Expected 1 winner"):
        render.resolve_takeover_tick(legacy, "d0_R03_r0001", [])
