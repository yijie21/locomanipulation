"""The LocoMan student correction dataset: chunk truncation, dimension masks, segment weights, LeRobot output."""

import json
import pickle

import numpy as np
import pytest

from locomani.locoman import dataset as ds

S, R, H, B, F = ds.STUDENT, ds.REPAIR, ds.HANDBACK, ds.RECOVERY, ds.FALLBACK


def masks(n, dims=ds.ACTION_DIM):
    m = np.zeros((n, ds.ACTION_DIM), np.float32)
    m[:, :dims] = 1
    return m


def test_chunk_truncates_at_the_first_controller_switch():
    ids = [S, S, R, R, R, H, H, S, B, F]
    weights = ds.segment_weights_for(ids)
    dim_masks = masks(len(ids), 64)
    valid, dims, w = ds.build_chunk_supervision_masks(ids, weights, dim_masks, 2, range(6))
    assert valid.tolist() == [True, True, True, False, False, False]
    assert w.tolist() == [2.0, 2.0, 2.0, 0.0, 0.0, 0.0]
    assert dims[:3, :64].all() and not dims[:3, 64:].any() and not dims[3:].any()


def test_handback_continues_into_student_frames():
    ids = [S, S, R, R, R, H, H, S, B, F]
    valid, _, w = ds.build_chunk_supervision_masks(ids, ds.segment_weights_for(ids), masks(10), 5, range(5))
    assert valid.tolist() == [True, True, True, False, False]
    assert w.tolist() == [1.5, 1.5, 1.0, 0.0, 0.0]


def test_chunk_past_the_episode_end_is_invalid():
    ids = [F, F, F]
    valid, dims, w = ds.build_chunk_supervision_masks(ids, ds.segment_weights_for(ids), masks(3), 1, range(4))
    assert valid.tolist() == [True, True, False, False]
    assert w.tolist() == [0.5, 0.5, 0.0, 0.0]
    assert not dims[2:].any()


def test_segment_weights_default_and_custom():
    assert ds.DEFAULT_SEGMENT_WEIGHTS == (1.0, 2.0, 1.5, 1.0, 0.5)
    assert ds.segment_weights_for([S, R, H, B, F]).tolist() == [1.0, 2.0, 1.5, 1.0, 0.5]
    assert ds.segment_weights_for([R, F], (1, 3, 1, 1, 0.25)).tolist() == [3.0, 0.25]
    with pytest.raises(ValueError, match="one value per controller"):
        ds.segment_weights_for([S], (1, 2))
    assert ds._weights("1,2,3,4,5") == (1.0, 2.0, 3.0, 4.0, 5.0)


def frame(cid, dims=ds.ACTION_DIM, t=0):
    return dict(
        controller_id=cid,
        active_dim_mask=masks(1, dims)[0],
        state43=np.full(43, t, np.float32),
        eef14=np.zeros(14, np.float32),
        root_quat=np.array([1, 0, 0, 0], np.float32),
        proj_grav=np.array([0, 0, -1], np.float32),
        motion_token=np.full(64, 0.0625 * (t % 3), np.float32),
        lhc=0.0,
        rhc=1.0,
    )


def item(task, scene, ids, mp4="/nonexistent.mp4", dims=ds.ACTION_DIM):
    frames = [frame(c, dims, t) for t, c in enumerate(ids)]
    return dict(task_id=task, scene_idx=scene, suite="nominal", mp4_path=mp4, rec_frames=frames)


def test_select_trajectory():
    assert ds.select_trajectory(item("T/a", 0, [S, S, H])) is None
    n, start, ids, weights, m = ds.select_trajectory(item("T/a", 0, [S, S, S, R, R, H, S]), pre_context_ticks=2)
    assert (n, start) == (6, 1)
    assert ids.tolist() == [S, S, R, R, H, S]
    assert weights.tolist() == [1.0, 1.0, 2.0, 2.0, 1.5, 1.0]
    assert m.shape == (6, ds.ACTION_DIM)
    with pytest.raises(ValueError, match="controller ids"):
        ds.select_trajectory(item("T/a", 0, [S, 7]))
    bad = item("T/a", 0, [S, R])
    bad["rec_frames"][1]["active_dim_mask"] = np.full(66, 0.5)
    with pytest.raises(ValueError, match="active_dim_mask"):
        ds.select_trajectory(bad)


def test_harvest_keeps_the_shortest_slice_per_episode(tmp_path):
    rescues = {
        "a_long.pkl": item("T/a", 0, [S, R, R, R, S]),
        "a_short.pkl": item("T/a", 0, [S, S, S, B, S]),
        "a_other.pkl": item("T/a", 1, [F, F]),
        "b.pkl": item("T/b", 0, [R]),
        "c.pkl": item("T/c", 0, [R]),
    }
    for name, value in rescues.items():
        (tmp_path / name).write_bytes(pickle.dumps(value))
    best = ds.harvest([tmp_path], ("T/a", "T/b"))
    assert list(best) == [("T/a", 0, "nominal", 0, 0), ("T/a", 1, "nominal", 0, 0), ("T/b", 0, "nominal", 0, 0)]
    assert best[("T/a", 0, "nominal", 0, 0)][0].name == "a_short.pkl"


def test_the_rounds_rescues_of_one_scene_all_enter(tmp_path):
    # the outer loop's rounds harvest the same scenes and seeds: each round's root keeps its own rescue
    rounds = [tmp_path / f"round{k}" / "harvest" for k in (1, 2)]
    for root, ids in zip(rounds, ([S, R, R, R, S], [S, S, S, B, S])):
        (root / "bc1" / "rescues").mkdir(parents=True)
        (root / "bc1" / "rescues" / "T_a_s00_r0.pkl").write_bytes(pickle.dumps(item("T/a", 0, ids)))
    best = ds.harvest(rounds, ("T/a",))
    assert list(best) == [("T/a", 0, "nominal", 0, 0), ("T/a", 0, "nominal", 0, 1)]
    assert [path.parts[-5] for path, _ in best.values()] == ["round1", "round2"]
    for roots in ([rounds[0], rounds[0]], [rounds[1], rounds[1] / "bc1"], [tmp_path, rounds[0]]):
        with pytest.raises(ValueError, match="harvest roots overlap"):
            ds.harvest(roots, ("T/a",))


def write_base(root, pa, pq):
    meta = root / "meta"
    meta.mkdir(parents=True)
    info = dict(
        chunks_size=1000,
        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    (meta / "info.json").write_text(json.dumps(info))
    demos = [
        dict(episode_index=0, task_id="T/a", tasks=["do a"], category="T", camera_downward_pitch_deg=30, length=3),
        dict(episode_index=1, task_id="T/b", tasks=["do b"], category="T", camera_downward_pitch_deg=30, length=3),
    ]
    (meta / "episodes.jsonl").write_text("".join(json.dumps(d) + "\n" for d in demos))
    (meta / "tasks.jsonl").write_text('{"task_index": 4, "task": "do a"}\n{"task_index": 7, "task": "do b"}\n')
    for name in ("modality.json", "stats.json"):
        (meta / name).write_text("{}")
    floats = pa.list_(pa.float32())
    schema = pa.schema(
        [(k, floats) for k in ds_float_columns()]
        + [("timestamp", pa.float32())]
        + [(k, pa.int64()) for k in ("frame_index", "episode_index", "index", "task_index")]
    )
    for demo in demos:
        i = demo["episode_index"]
        cols = {k: [[0.0]] * 3 for k in ds_float_columns()}
        cols.update(timestamp=[0.0, 0.02, 0.04], frame_index=[0, 1, 2], episode_index=[i] * 3)
        cols.update(index=[3 * i, 3 * i + 1, 3 * i + 2], task_index=[4 + 3 * i] * 3)
        path = root / info["data_path"].format(episode_chunk=0, episode_index=i)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(cols, schema=schema), path)
        video = root / info["video_path"].format(episode_chunk=0, episode_index=i, video_key=ds.VIDEO_KEY)
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(b"mp4")
    return info


def ds_float_columns():
    return (
        "observation.state",
        "observation.eef_state",
        "observation.root_orientation",
        "observation.projected_gravity",
        "observation.cpp_rotation_offset",
        "observation.init_base_quat",
        "action.motion_token",
        "action.left_hand_close",
        "action.right_hand_close",
    )


def test_build_correction_dataset(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    base = tmp_path / "base"
    info = write_base(base, pa, pq)
    harvest_root = tmp_path / "rescues"
    harvest_root.mkdir()
    rescues = {
        "a0.pkl": item("T/a", 0, [S, S, R, R, H, S], dims=64),
        "a1.pkl": item("T/a", 1, [S, B, B, F]),
        "b0.pkl": item("T/b", 0, [S, S, S, F, F]),
    }
    for name, value in rescues.items():
        (harvest_root / name).write_bytes(pickle.dumps(value))
    trimmed = []

    def trim(source, dest, start, n):
        trimmed.append((str(source), dest.name, start, n))
        dest.write_bytes(b"mp4")

    out = tmp_path / "out"
    episodes = ds.build(base, out, ("T/a", "T/b"), harvest_roots=[harvest_root], pre_context_ticks=1, trim_video=trim)
    # T/b has half T/a's rescues, so its one episode is written twice; the copy links to the first trim.
    assert [(e["task_id"], e["length"], e["start_frame"]) for e in episodes] == [
        ("T/a", 5, 1),
        ("T/a", 4, 0),
        ("T/b", 3, 2),
        ("T/b", 3, 2),
    ]
    assert len(trimmed) == 3
    copy = out / info["video_path"].format(episode_chunk=0, episode_index=3, video_key=ds.VIDEO_KEY)
    assert copy.is_symlink() and copy.resolve().name == "episode_000002.mp4"
    table = pq.read_table(out / info["data_path"].format(episode_chunk=0, episode_index=0)).to_pydict()
    assert table[ds.COLUMNS[0]] == [S, R, R, H, S]
    assert table[ds.COLUMNS[1]] == pytest.approx([1.0, 2.0, 2.0, 1.5, 1.0])
    assert [sum(m) for m in table[ds.COLUMNS[2]]] == [64] * 5
    assert table["index"] == [0, 1, 2, 3, 4] and set(table["task_index"]) == {4}
    last = pq.read_table(out / info["data_path"].format(episode_chunk=0, episode_index=3)).to_pydict()
    assert last["index"] == [12, 13, 14] and set(last["task_index"]) == {7}
    meta = json.loads((out / "meta/info.json").read_text())
    assert (meta["total_episodes"], meta["total_frames"], meta["splits"]) == (4, 15, {"train": "0:4"})
    assert len((out / "meta/episodes.jsonl").read_text().splitlines()) == 4


def test_build_base_subset_of_the_targets(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    base = tmp_path / "base"
    info = write_base(base, pa, pq)
    out = tmp_path / "out"
    episodes = ds.build(base, out, ("T/b",), targets_only=True)
    assert [(e["episode_index"], e["source_episode_index"], e["task_id"]) for e in episodes] == [(0, 1, "T/b")]
    table = pq.read_table(out / info["data_path"].format(episode_chunk=0, episode_index=0)).to_pydict()
    assert table["episode_index"] == [0, 0, 0] and table["index"] == [0, 1, 2]
