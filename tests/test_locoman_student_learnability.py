"""LocoMan token learnability: FSQ occupancy, nearest-neighbour distances, sources, the loss hook, the CLI."""

import json

import numpy as np
import pytest

from locomani.locoman import learnability as lb


def grid_chunks(n, t, seed=0, low=-10, high=10):
    rng = np.random.default_rng(seed)
    return list(rng.integers(low, high + 1, size=(n, t, lb.TOKEN_DIM)) * lb.FSQ_STEP)


def test_flow_matching_loss_hook():
    result = lb.flow_matching_loss(object(), {}, np.zeros((40, 66)))
    assert result.loss is None and "object exposes no flow_matching_loss" in result.reason

    class WithLoss:
        def flow_matching_loss(self, obs, chunk):
            return np.float32(0.25) + chunk.sum()

    assert lb.flow_matching_loss(WithLoss(), {}, np.zeros((40, 66))) == (0.25, None)


def test_as_chunks_and_windows():
    assert [c.shape for c in lb.as_chunks(np.zeros((3, 5, 64)))] == [(5, 64)] * 3
    assert [c.shape for c in lb.as_chunks(np.zeros((5, 64)))] == [(5, 64)]
    assert lb.as_chunks([np.zeros((2, 64)), np.zeros((7, 64))])[1].dtype == np.float32
    with pytest.raises(ValueError, match="T x 64"):
        lb.as_chunks(np.zeros((5, 66)))
    assert lb.windows([np.zeros((25, 64)), np.zeros((9, 64))], 10).shape == (2, 640)
    assert lb.windows([np.zeros((9, 64))], 10).shape == (0, 640)


def test_fsq_grid_statistics():
    assert lb.FSQ_LEVELS == 21
    frames = np.zeros((4, 64))
    frames[0] = 10 / 16
    frames[1] = -10 / 16
    frames[2] = 0.7  # outside +-0.625, clipped to level 10
    frames[3, :32] = 0.03  # off the grid, rounds to level 0
    stats, used = lb.fsq_occupancy(frames)
    assert stats["on_grid_fraction"] == pytest.approx(1 - (64 + 32) / 256)
    assert stats["out_of_range_fraction"] == pytest.approx(64 / 256)
    assert stats["levels_used_per_dim"] == [3] * 64 and stats["mean_levels_used"] == 3.0
    assert sum(stats["level_histogram"]) == 256 and stats["level_histogram"][20] == 128
    assert lb.fsq_levels([0.7, -0.9, 0.03, 1 / 16]).tolist() == [10, -10, 0, 1]
    other, _ = lb.fsq_occupancy(np.full((2, 64), 5 / 16), used)
    assert other["unseen_level_fraction"] == 1.0
    same, _ = lb.fsq_occupancy(frames, used)
    assert same["unseen_level_fraction"] == 0.0


def test_nearest_distances():
    ref = np.array([[0.0, 0.0], [3.0, 4.0], [0.0, 1.0]])
    assert lb.nearest_distances([[3.0, 4.0], [0.0, 0.5]], ref).tolist() == pytest.approx([0.0, 0.5])
    assert lb.nearest_distances(ref, ref, exclude_self=True, block=2).tolist() == pytest.approx([1.0, 18**0.5, 1.0])
    assert lb.nearest_distances(np.zeros((0, 2)), ref).shape == (0,)


def test_report_compares_sources_with_the_demo():
    demo = grid_chunks(6, 30)
    shifted = [c + 0.01 for c in demo]
    result = lb.report({"demo": demo, "planner": shifted, "student": grid_chunks(2, 30, seed=1)}, max_frames=500)
    sources = result["sources"]
    assert set(sources) == {"demo", "planner", "student"} and result["fsq"]["levels"] == 21
    planner = sources["planner"]
    assert (planner["chunks"], planner["frames"]) == (6, 180) and len(planner["mean"]) == len(planner["std"]) == 64
    assert planner["nn_frame_to_demo"]["max"] == pytest.approx(0.08, abs=1e-6)
    assert planner["nn_window_to_demo"]["median"] == pytest.approx(0.01 * np.sqrt(640), abs=1e-6)
    assert planner["fsq"]["on_grid_fraction"] == 0.0 and sources["demo"]["fsq"]["on_grid_fraction"] == 1.0
    assert sources["demo"]["fsq"]["unseen_level_fraction"] == 0.0
    assert sources["demo"]["nn_frame_to_demo"]["mean"] > 0  # leave-one-out
    with pytest.raises(ValueError, match="no demo source"):
        lb.report({"planner": shifted})


def test_cli_with_array_sources(tmp_path, capsys):
    demo = np.stack(grid_chunks(4, 20))
    np.save(tmp_path / "demo.npy", demo)
    np.savez(tmp_path / "planner.npz", a=demo[0], b=demo[1:] + 0.02)
    out = tmp_path / "r" / "report.json"
    lb.main(["--sources", f"demo={tmp_path / 'demo.npy'}", f"planner={tmp_path / 'planner.npz'}", "--out", str(out)])
    result = json.loads(out.read_text())
    assert result["sources"]["planner"]["chunks"] == 4 and result["sources"]["demo"]["frames"] == 80
    assert "planner: 80 frames" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        lb.main(["--sources", f"demo={tmp_path / 'demo.npy'}", f"demo={tmp_path / 'demo.npy'}", "--out", str(out)])
    with pytest.raises(SystemExit):
        lb.main(["--sources", "demo", "--out", str(out)])
    with pytest.raises(ValueError, match="expected a LeRobot folder"):
        lb.load_source(tmp_path / "x.txt")


def test_read_demo_tokens_from_lerobot_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = tmp_path / "base"
    (root / "meta").mkdir(parents=True)
    info = dict(chunks_size=2, data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
    (root / "meta/info.json").write_text(json.dumps(info))
    tasks = ["Bimanual-Coordination/task1", "Bimanual-Coordination/task2", "Bimanual-Coordination/task1"]
    episodes = [dict(episode_index=i, task_id=t, length=3 + i) for i, t in enumerate(tasks)]
    (root / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    for e in episodes:
        i, n = e["episode_index"], e["length"]
        tokens = np.full((n, 64), i / 16, np.float32)
        path = root / info["data_path"].format(episode_chunk=i // 2, episode_index=i)
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table({lb.TOKEN_COLUMN: pa.array(list(tokens), type=pa.list_(pa.float32(), 64)), "x": range(n)})
        pq.write_table(table, path)
    chunks = lb.read_demo_tokens(root)
    assert [c.shape for c in chunks] == [(3, 64), (4, 64), (5, 64)] and chunks[2][0, 0] == 2 / 16
    assert [c.shape[0] for c in lb.load_source(root, tasks=[tasks[0]])] == [3, 5]
    assert [c.shape[0] for c in lb.load_source(root, max_episodes=1)] == [3]
