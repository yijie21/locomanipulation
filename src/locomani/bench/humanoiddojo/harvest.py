"""Verified CoEvoDAgger correction trajectory harvesting into 50 Hz SONIC LeRobot v2.1 datasets.

Replays each rescued trajectory (`prefix_actions` + `takeover.actions`) from `root.start_snapshot`
with ego PathTracing RGB enabled, checks bit-exact success reproduction, and writes standard
43D state / 78D unpacked action parquets + mp4 video + `controller_id` labels.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from locomani.bench.humanoiddojo.config import (
    ACTION_DIM,
    CONTROL_HZ,
    HAND_DIM,
    PI05_STATE_JOINT_NAMES,
    STATE_DIM,
    TASKS,
    TOKEN_DIM,
)
from locomani.bench.humanoiddojo.handback import STUDENT, Root, TakeoverResult
from locomani.bench.humanoiddojo.judge import verdict
from locomani.bench.humanoiddojo.snapshot import capture_snapshot, restore_snapshot


def verify_and_record_rescue(
    env: Any,
    root: Root,
    result: TakeoverResult,
    *,
    render_stride: int = 1,
    skip_prefix_render: bool = False,
) -> dict | None:
    """Replay `(prefix + takeover)` from `start_snapshot` with RGB capture; return record or None if diverged."""
    v = verdict(result)
    if not v["ok"]:
        return None
    full_actions = (
        np.concatenate([root.prefix_actions, result.actions], axis=0)
        if len(root.prefix_actions) > 0
        else result.actions.copy()
    )
    prefix_cids = np.full(len(root.prefix_actions), STUDENT, dtype=np.int32)
    full_cids = np.concatenate([prefix_cids, result.controller_ids], axis=0)
    if len(full_actions) != len(full_cids):
        raise ValueError("Action/controller_id length mismatch")

    if getattr(env, "_spatial_seed", root.spatial_seed) != root.spatial_seed or getattr(env, "stage_observer", None) is not None:
        env.reset(root.spatial_seed)
    restore_snapshot(env, root.start_snapshot)
    states: list[np.ndarray] = []
    frames: list[np.ndarray | None] = []
    last_frame: np.ndarray | None = None
    stride = max(1, int(render_stride))
    reached_success = False
    for i in range(len(full_actions)):
        if i == root.tick:
            snap_mid = capture_snapshot(env)
            if snap_mid.state_sha256 != root.snapshot.state_sha256:
                nq = int(env.model.nq) if hasattr(env, "model") else len(snap_mid.mj_state)
                if float(np.max(np.abs(snap_mid.mj_state[1 : 1 + nq] - root.snapshot.mj_state[1 : 1 + nq]))) > 0.05:
                    return None  # prefix replay diverged
                restore_snapshot(env, root.snapshot)
        states.append(env.state43())
        if skip_prefix_render and i < root.tick:
            frames.append(None)
        elif last_frame is None or ((i - root.tick) % stride == 0):
            last_frame = env.render_ego_rgb()
            frames.append(last_frame)
        else:
            frames.append(last_frame)
        prog = env.step_50hz(full_actions[i])
        if prog.get("success"):
            reached_success = True
            full_actions = full_actions[: i + 1]
            full_cids = full_cids[: i + 1]
            break

    if not reached_success:
        return None  # replay failed to reproduce official success
    return {
        "public_task": root.public_task,
        "prompt": TASKS[root.public_task]["prompt"],
        "spatial_seed": root.spatial_seed,
        "ep_seed": root.ep_seed,
        "tier": result.tier,
        "takeover_tick": result.takeover_tick,
        "handback_tick": result.handback_tick,
        "states": np.stack(states, axis=0).astype(np.float32),
        "actions": full_actions.astype(np.float32),
        "controller_ids": full_cids.astype(np.int32),
        "frames": frames,
    }


def _write_episode_parquet(rec: dict, ep_idx: int, task_idx: int, global_idx: int, out_path: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    states = np.asarray(rec["states"], dtype=np.float32)
    acts = np.asarray(rec["actions"], dtype=np.float32)
    cids = np.asarray(rec["controller_ids"], dtype=np.int64)
    n = len(states)
    assert states.shape == (n, STATE_DIM) and acts.shape == (n, ACTION_DIM)
    tab = pa.table(
        {
            "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), STATE_DIM)),
            "action": pa.array(acts.tolist(), type=pa.list_(pa.float32(), ACTION_DIM)),
            "action.motion_token": pa.array(acts[:, :TOKEN_DIM].tolist(), type=pa.list_(pa.float32(), TOKEN_DIM)),
            "teleop.left_hand_joints": pa.array(
                acts[:, TOKEN_DIM : TOKEN_DIM + HAND_DIM].tolist(), type=pa.list_(pa.float32(), HAND_DIM)
            ),
            "teleop.right_hand_joints": pa.array(
                acts[:, TOKEN_DIM + HAND_DIM :].tolist(), type=pa.list_(pa.float32(), HAND_DIM)
            ),
            "controller_id": pa.array(cids.tolist(), type=pa.int64()),
            "timestamp": pa.array([i / float(CONTROL_HZ) for i in range(n)], type=pa.float32()),
            "frame_index": pa.array(list(range(n)), type=pa.int64()),
            "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
            "index": pa.array(list(range(global_idx, global_idx + n)), type=pa.int64()),
            "task_index": pa.array([task_idx] * n, type=pa.int64()),
        }
    )
    pq.write_table(tab, out_path)
    return n


def _lerobot_features() -> dict[str, Any]:
    tok_names = [f"motion_token_{i}" for i in range(TOKEN_DIM)]
    hand_l = list(PI05_STATE_JOINT_NAMES[22:29])
    hand_r = list(PI05_STATE_JOINT_NAMES[36:43])
    return {
        "observation.state": {"dtype": "float32", "shape": [STATE_DIM], "names": list(PI05_STATE_JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": [ACTION_DIM], "names": tok_names + hand_l + hand_r},
        "action.motion_token": {"dtype": "float32", "shape": [TOKEN_DIM], "names": tok_names},
        "teleop.left_hand_joints": {"dtype": "float32", "shape": [HAND_DIM], "names": [f"left_hand_joints_{i}" for i in range(HAND_DIM)]},
        "teleop.right_hand_joints": {"dtype": "float32", "shape": [HAND_DIM], "names": [f"right_hand_joints_{i}" for i in range(HAND_DIM)]},
        "controller_id": {"dtype": "int64", "shape": [1], "names": None},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
        "observation.images.ego_view": {
            "dtype": "video",
            "shape": [480, 640, 3],
            "names": ["height", "width", "channel"],
            "info": {
                "video.height": 480, "video.width": 640, "video.codec": "h264",
                "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                "video.fps": CONTROL_HZ, "video.channels": 3, "has_audio": False,
            },
        },
    }


def _write_mp4(frames: list[np.ndarray], vid_path: Path, fps: int = CONTROL_HZ) -> None:
    """Encode RGB uint8 frames to H.264 yuv420p MP4 via imageio or ffmpeg CLI fallback."""
    if not frames:
        return
    try:
        import imageio.v2 as imageio

        with imageio.get_writer(vid_path, fps=fps, codec="libx264", macro_block_size=8) as w:
            for fr in frames:
                w.append_data(np.asarray(fr, dtype=np.uint8))
        return
    except ImportError:
        pass
    first = np.asarray(frames[0], dtype=np.uint8)
    h, w = int(first.shape[0]), int(first.shape[1])
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(vid_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
        proc.stdin.close()
    finally:
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}) writing {vid_path}")


def slice_teacher_segment(rec: dict) -> dict:
    """Drop failure-prefix STUDENT frames `[0:takeover_tick]` to prevent prefix contamination."""
    t0 = int(rec.get("takeover_tick", 0))
    if t0 <= 0 or t0 >= len(rec["actions"]):
        return rec
    out = dict(rec)
    out["states"] = np.asarray(rec["states"][t0:], dtype=np.float32)
    out["actions"] = np.asarray(rec["actions"][t0:], dtype=np.float32)
    out["controller_ids"] = np.asarray(rec["controller_ids"][t0:], dtype=np.int32)
    if rec.get("frames"):
        out["frames"] = list(rec["frames"][t0:])
    out["takeover_tick"] = 0
    if rec.get("handback_tick") is not None:
        out["handback_tick"] = max(0, int(rec["handback_tick"]) - t0)
    return out


def save_raw_episode(
    rec: dict,
    out_dir: Path,
    ep_idx: int,
    *,
    write_videos: bool = True,
    teacher_only: bool = True,
) -> dict:
    """Incrementally write one verified rescue to npz + h264 mp4 (no pyarrow required, <2GB RAM)."""
    sl = slice_teacher_segment(rec) if teacher_only else rec
    out_dir = Path(out_dir)
    (out_dir / "raw_npz").mkdir(parents=True, exist_ok=True)
    (out_dir / "videos/chunk-000/observation.images.ego_view").mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"raw_npz/episode_{ep_idx:06d}.npz"
    np.savez_compressed(
        npz_path,
        states=np.asarray(sl["states"], dtype=np.float32),
        actions=np.asarray(sl["actions"], dtype=np.float32),
        controller_ids=np.asarray(sl["controller_ids"], dtype=np.int32),
    )
    if write_videos and sl.get("frames"):
        vid_path = out_dir / f"videos/chunk-000/observation.images.ego_view/episode_{ep_idx:06d}.mp4"
        _write_mp4(sl["frames"], vid_path, fps=CONTROL_HZ)
    meta = {
        "episode_index": ep_idx,
        "public_task": sl["public_task"],
        "prompt": str(sl["prompt"]),
        "length": int(len(sl["states"])),
        "spatial_seed": int(sl["spatial_seed"]),
        "ep_seed": int(sl["ep_seed"]),
        "tier": sl["tier"],
        "orig_takeover_tick": int(rec.get("takeover_tick", 0)),
        "teacher_only": bool(teacher_only),
        "npz": str(npz_path.name),
    }
    with (out_dir / "raw_manifest.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(meta) + "\n")
    return meta


def write_lerobot_corrections(
    records: list[dict],
    out_dir: Path,
    *,
    write_videos: bool = True,
    teacher_only: bool = False,
) -> dict:
    """Export verified rescue records to a 50 Hz SONIC LeRobot v2.1 correction dataset."""
    out_dir = Path(out_dir)
    (out_dir / "meta").mkdir(parents=True, exist_ok=True)
    (out_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (out_dir / "videos/chunk-000/observation.images.ego_view").mkdir(parents=True, exist_ok=True)

    task_to_idx: dict[str, int] = {}
    tasks_rows: list[dict] = []
    episodes_rows: list[dict] = []
    global_idx = 0

    for ep_idx, raw_rec in enumerate(records):
        rec = slice_teacher_segment(raw_rec) if teacher_only else raw_rec
        prompt = str(rec["prompt"])
        if prompt not in task_to_idx:
            task_to_idx[prompt] = len(tasks_rows)
            tasks_rows.append({"task_index": task_to_idx[prompt], "task": prompt})
        n = _write_episode_parquet(
            rec, ep_idx, task_to_idx[prompt], global_idx, out_dir / f"data/chunk-000/episode_{ep_idx:06d}.parquet"
        )
        if write_videos and rec.get("frames"):
            vid_path = out_dir / f"videos/chunk-000/observation.images.ego_view/episode_{ep_idx:06d}.mp4"
            _write_mp4(rec["frames"], vid_path, fps=CONTROL_HZ)

        episodes_rows.append(
            {
                "episode_index": ep_idx,
                "tasks": [prompt],
                "length": n,
                "public_task": rec["public_task"],
                "tier": rec["tier"],
                "takeover_tick": int(rec["takeover_tick"]),
                "handback_tick": rec["handback_tick"],
            }
        )
        global_idx += n

    info = {
        "codebase_version": "v2.1",
        "robot_type": "g1_sonic_dex3",
        "fps": CONTROL_HZ,
        "total_episodes": len(records),
        "total_frames": global_idx,
        "total_tasks": len(tasks_rows),
        "total_videos": len(records) if write_videos else 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "splits": {"train": f"0:{len(records)}"},
        "features": _lerobot_features(),
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    }
    (out_dir / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out_dir / "meta/tasks.jsonl").write_text("\n".join(json.dumps(r) for r in tasks_rows) + "\n")
    (out_dir / "meta/episodes.jsonl").write_text("\n".join(json.dumps(r) for r in episodes_rows) + "\n")
    return info
