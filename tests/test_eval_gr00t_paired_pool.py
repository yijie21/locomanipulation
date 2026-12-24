"""Offline paired GR00T evaluation checks."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import eval_gr00t_paired_pool as paired


def test_compare_paired():
    rows = [dict(task="I06", idx=i, spatial_seed=i + 10, won=i < 2) for i in range(5)]
    treat = [dict(r, won=r["idx"] in (0, 2, 3)) for r in reversed(rows)]
    result = paired.compare_paired(dict(episodes=rows), dict(episodes=treat))
    assert result == pytest.approx(dict(
        ctrl_sr=0.4, treat_sr=0.6, delta_sr=0.2, wins_both=1, treat_only=2, ctrl_only=1, neither=1,
    ))
    for invalid in (treat[:-1], treat + treat[:1], [dict(treat[0], spatial_seed=99), *treat[1:]]):
        with pytest.raises(ValueError):
            paired.compare_paired(dict(episodes=rows), dict(episodes=invalid))


@pytest.fixture
def cli(monkeypatch, tmp_path):
    argv = ["eval", "--checkpoint", "model", "--out-dir", str(tmp_path), "--gpu", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    return argv


@pytest.mark.parametrize("flag,value", [
    ("--start-index", "-1"), ("--episodes-per-task", "0"), ("--start-index", "51"),
    ("--exec-steps", "0"), ("--exec-steps", "41"), ("--max-ticks", "0"),
])
def test_invalid_range(cli, flag, value):
    cli.extend([flag, value])
    with pytest.raises(SystemExit) as exc:
        paired.main()
    assert exc.value.code == 2


def test_rollout(monkeypatch):
    args = SimpleNamespace(pool="A", exec_steps=2, max_ticks=5)
    env, policy = Mock(), Mock()
    env.view.target.side_effect = [dict(lift_m=h) for h in (0, 0.08, 0.01)]
    env.view.pelvis.return_value = dict(pos=[0, 0, 1], up_cos=1)
    env.step_50hz.side_effect = [dict(stage=s, success=i == 2) for i, s in enumerate([0, 1, 0])]
    observer = env.stage_observer
    observer.step = observer.last_step = 3
    observer.scorer.finish.return_value = dict(status="success", success=True, official_score=90)
    policy.predict.side_effect = [[1, 2], [3, 4]]
    monkeypatch.setattr(paired, "build_state46_indices", Mock())
    monkeypatch.setattr(paired, "live_frame", Mock(return_value={"state46": np.zeros(46)}))
    spatial, ep = paired.candidate_seeds("I07", "A", 4)
    row = paired.rollout(args, env, policy, "I07", 4, (spatial, ep))
    env.reset.assert_called_once_with(spatial_seed=spatial)
    assert env.step_50hz.call_args_list == [call(1), call(2), call(3)]
    assert row["ticks"] == 3 and row["renders"] == env.render_ego_rgb.call_count == 2
    for query, tick in zip(policy.predict.call_args_list, (0, 2), strict=True):
        seed = paired.deterministic_seed("gr00t_paired_eval", "I07", "A", 4, ep, tick)
        assert query.kwargs == dict(seed=seed, noise_scale=1.0)
    observer.scorer.finish.assert_called_once_with(at_deadline=False)
    assert not row["won"] and row["official_score"] == 90 and row["static_frac"] == 1
    assert paired.summarize([row])["winner_mean_static_frac"] is None
    summary = paired.summarize([row, dict(row, won=True, max_stage=0, max_lift_m=0, fell=True, static_frac=0.2)])
    assert summary == dict(
        n_eps=2, wins=1, sr=0.5, phase1_rate=0.5, lift_rate=0.5, fall_rate=0.5,
        mean_official_score=90, mean_ticks=3, winner_mean_static_frac=0.2,
    )


def test_resume(cli, tmp_path, monkeypatch):
    cli.extend(["--tasks", "I06", "I10", "--start-index", "2", "--episodes-per-task", "1"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    for name in ("PersistentStack", "_terminate_proc", "_wait_for_socket", "GrootPolicyClient", "HumanoidDojoEnv"):
        monkeypatch.setattr(paired, name, Mock())
    popen = Mock()
    monkeypatch.setattr(paired.subprocess, "Popen", popen)
    rows = []
    for task in ("I06", "I10"):
        spatial, ep = paired.candidate_seeds(task, "S", 2)
        rows.append(dict(task=task, idx=2, spatial_seed=spatial, ep_seed=ep, won=True, official_score=100,
                         max_stage=3, max_lift_m=0.1, fell=False, ticks=42, static_frac=0.1))
    rollout = Mock(side_effect=[rows[0], RuntimeError("interrupted"), rows[1]])
    monkeypatch.setattr(paired, "rollout", rollout)
    path = tmp_path / "paired_eval_results.json"
    with pytest.raises(RuntimeError, match="interrupted"):
        paired.main()
    saved = json.loads(path.read_text())
    assert not saved["complete"] and saved["episodes"] == rows[:1]
    popen.assert_called_once()
    paired.PersistentStack.return_value.close.assert_called_once()
    paired.main()
    assert rollout.call_args.args[3:5] == ("I10", 2)
    saved = json.loads(path.read_text())
    assert saved["complete"] and saved["episodes"] == rows
    assert saved["overall"]["wins"] == 2 and set(saved["per_task"]) == {"I06", "I10"}
    paired.main()
    assert popen.call_count == 2
    cli.extend(["--max-ticks", "9000"])
    with pytest.raises(SystemExit):
        paired.main()
