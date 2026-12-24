"""Offline replay and native LeRobot dataset contracts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import render_recovered_to_lerobot as cli

from locomani.bench.humanoiddojo import env, stack


@pytest.fixture
def args(tmp_path):
    return SimpleNamespace(
        winners_dirs=[tmp_path],
        tasks=["I07", "I06"],
        max_static=0.15,
        max_episodes_per_task=2,
        shard_index=0,
        num_shards=1,
        gpu=2,
        eval_config="eval.json",
        render_stride=2,
        out_dir=tmp_path / "out",
        rendered_dir=tmp_path / "rendered",
    )


def test_filter_cap_then_shard(args):
    for task in args.tasks:
        for i, (score, static) in enumerate([(99, 0), (100, 0.16), (99.9, 0.15), (100, 0), (100, 0)]):
            np.savez(args.winners_dirs[0] / f"{task}_{i}.npz", score=score, static_frac=static)
    args.num_shards = 3
    assert [stem for _, _, stem in cli.select_winners(args)] == ["I06_2", "I07_3"]


def test_same_filename_across_directories(args, tmp_path):
    args.winners_dirs = [tmp_path / "amp_v1", tmp_path / "amp_v2"]
    for directory in args.winners_dirs:
        directory.mkdir()
        np.savez(directory / "I07_p0.npz", score=100, static_frac=0)
    assert cli.select_winners(args) == [
        ("I07", args.winners_dirs[0] / "I07_p0.npz", "d0_I07_p0"),
        ("I07", args.winners_dirs[1] / "I07_p0.npz", "d1_I07_p0"),
    ]


@pytest.mark.parametrize("flag,value", [("--render-stride", "0"), ("--num-shards", "0"), ("--shard-index", "1")])
def test_invalid_arguments(monkeypatch, flag, value):
    monkeypatch.setattr(
        sys, "argv", ["cli", "render", "--gpu", "0", "--out-dir", "o", "--winners-dirs", "w", flag, value]
    )
    with pytest.raises(SystemExit, match="2"):
        cli.main()


@pytest.fixture
def simulation(monkeypatch, args):
    actions = np.arange(234, dtype=np.float32).reshape(3, 78)
    np.savez(args.winners_dirs[0] / "I07_a.npz", actions=actions, spatial_seed=42, score=100, static_frac=0.1)
    sim = Mock()
    sim.adapter.names = cli.PI05_STATE_JOINT_NAMES
    sim.adapter.qa = range(43)
    sim.render_ego_rgb.side_effect = lambda: np.full((480, 640, 3), sim.step_50hz.call_count, np.uint8)
    monkeypatch.setattr(env, "HumanoidDojoEnv", Mock(return_value=sim))
    monkeypatch.setattr(stack, "PersistentStack", MagicMock())
    monkeypatch.setattr(cli, "live_frame", lambda *_: {"state46": np.full(46, sim.step_50hz.call_count)})
    monkeypatch.setattr(cli, "verify_official_success", Mock(return_value=(True, 100.0)))
    proc = MagicMock(returncode=0)
    proc.__enter__.return_value = proc

    def encode(cmd, stdin):
        cmd[-1].touch()
        return proc

    monkeypatch.setattr(cli.subprocess, "Popen", encode)
    return sim, proc


def test_replay_and_resume(args, simulation):
    sim, proc = simulation
    cli.render(args)
    cli.render(args)
    stack.PersistentStack.assert_called_once()
    sim.reset.assert_called_once_with(spatial_seed=42)
    sim.close.assert_called_once()
    assert [c.args[0][0] for c in proc.stdin.write.call_args_list] == [0, 0, 2]
    with np.load(args.out_dir / "I07/I07_a.npz") as data:
        np.testing.assert_array_equal(data["states46"][:, 0], [0, 1, 2])
        np.testing.assert_array_equal(data["actions"], [c.args[0] for c in sim.step_50hz.call_args_list])
    assert (args.out_dir / "I07/I07_a.mp4").exists()


@pytest.mark.parametrize("failure", ["rgb", "ffmpeg", "score"])
def test_failed_replay_does_not_publish(args, simulation, failure):
    sim, proc = simulation
    if failure == "rgb":
        sim.render_ego_rgb.side_effect = lambda: np.zeros((1, 2, 3), np.uint8)
    elif failure == "ffmpeg":
        proc.returncode = 1
    else:
        cli.verify_official_success.return_value = False, 50
    with pytest.raises(ValueError if failure == "rgb" else RuntimeError):
        cli.render(args)
    assert not list((args.out_dir / "I07").iterdir())
    sim.close.assert_called_once()


def test_pack(args):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    src = args.rendered_dir / "I07"
    src.mkdir(parents=True)
    for name, n in [("b", 2), ("a", 1)]:
        (src / f"{name}.done.json").touch()
        (src / f"{name}.mp4").write_bytes(name.encode())
        np.savez(src / f"{name}.npz", states46=np.full((n, 46), n, np.float32), actions=np.ones((n, 78), np.float32))
    cli.pack(args)
    dst = args.out_dir / "I07/50hz"
    meta = dst / "meta"
    info = json.loads((meta / "info.json").read_text())
    assert info["total_frames"] == 3 and info["splits"] == {"train": "0:2"}
    names = info["features"][cli.STATE]["names"]
    assert names[22] == "right_shoulder_pitch_joint" and names[-1] == "gravity_z"
    assert info["features"]["action"]["names"][64:] == names[29:43]
    video = info["features"][cli.VIDEO]["info"]
    assert (video["video.height"], video["video.width"], video["video.channels"]) == (480, 640, 3)
    modality = json.loads((meta / "modality.json").read_text())
    assert modality["state"]["left_hand"] == {"start": 29, "end": 36, "original_key": cli.STATE}
    for group, key in (("state", cli.STATE), ("action", "action")):
        assert {entry["original_key"] for entry in modality[group].values()} == {key}
    assert [json.loads(line)["length"] for line in (meta / "episodes.jsonl").read_text().splitlines()] == [1, 2]
    stats = json.loads((meta / "stats.json").read_text())[cli.STATE]
    assert stats["count"] == [3] and stats["mean"] == [5 / 3] * 46 and stats["q01"] == [1.02] * 46
    keys = dict(episode_chunk=0, episode_index=1, video_key=cli.VIDEO)
    table = pq.read_table(dst / info["data_path"].format(**keys))
    assert table.schema.types == [pa.list_(pa.float32())] * 2 + [pa.float32()] + [pa.int64()] * 4
    assert table["index"].to_pylist() == [1, 2]
    np.testing.assert_allclose(table["timestamp"].to_pylist(), [0, 0.02])
    assert (dst / info["video_path"].format(**keys)).read_bytes() == b"b"
    assert not (args.out_dir / "I06").exists()
    np.savez(src / "a.npz", states46=np.full((1, 46), np.nan), actions=np.ones((1, 78)))
    with pytest.raises(ValueError, match="observation.state"):
        cli.pack(args)
