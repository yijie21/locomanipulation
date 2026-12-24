"""Replay recovered winners in Isaac Sim and pack native 50 Hz GR00T episodes."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from priv_features import ALL_TASKS, TASKS, build_state46_indices, live_frame, verify_official_success

from locomani.bench.humanoiddojo.config import PI05_STATE_JOINT_NAMES, HumanoidDojoConfig
from locomani.bench.humanoiddojo.config import TASKS as TASK_CONFIG

VIDEO = "observation.images.ego_view"
STATE = "observation.state"
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def select_winners(args):
    selected = []
    for task in sorted(set(args.tasks)):
        paths = sorted(
            (p.name, i, p) for i, directory in enumerate(args.winners_dirs) for p in directory.glob(f"{task}_*.npz")
        )
        winners = []
        for _, dir_idx, path in paths:
            with np.load(path) as data:
                if data["score"] >= 99.9 and data["static_frac"] <= args.max_static:
                    out_stem = f"d{dir_idx}_{path.stem}" if len(args.winners_dirs) > 1 else path.stem
                    winners.append((task, path, out_stem))
        selected.extend(winners[: args.max_episodes_per_task])
    return selected[args.shard_index :: args.num_shards]


def replay(env, path, out_stem, dst, stride):
    with np.load(path) as data:
        actions, seed, static = data["actions"], int(data["spatial_seed"]), float(data["static_frac"])
        takeover = int(data["takeover_tick"]) if "takeover_tick" in data else None
    env.reset(spatial_seed=seed)
    indices = build_state46_indices(env.adapter.names, env.adapter.qa)
    states = np.empty((len(actions), 46), dtype=np.float32)
    video = dst / f"{out_stem}.tmp.mp4"
    arrays = dst / f"{out_stem}.tmp.npz"
    cmd = "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 640x480 -r 50 -i -".split()
    cmd += "-c:v libx264 -pix_fmt yuv420p -crf 18 -preset fast -movflags +faststart".split()
    try:
        with subprocess.Popen([*cmd, video], stdin=subprocess.PIPE) as proc:
            for t, action in enumerate(actions):
                states[t] = live_frame(env, indices, None)["state46"]
                if t % stride == 0:
                    rgb = env.render_ego_rgb()
                    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
                        raise ValueError(f"Invalid ego RGB: {rgb.shape} {rgb.dtype}")
                    frame = rgb.tobytes()
                proc.stdin.write(frame)
                env.step_50hz(action)
        if proc.returncode:
            raise RuntimeError(f"ffmpeg exited with {proc.returncode} for {path}")
        won, score = verify_official_success(env)
        if not won:
            raise RuntimeError(f"Official replay failed for {path}: {score}")
        metadata = dict(task=dst.name, spatial_seed=seed, score=score, static_frac=static)
        if takeover is not None:
            metadata["takeover_tick"] = takeover
        np.savez(arrays, states46=states, actions=actions, **metadata)
        video.replace(dst / f"{out_stem}.mp4")
        arrays.replace(dst / f"{out_stem}.npz")
        (dst / f"{out_stem}.done.json").write_text(json.dumps(metadata))
    except BrokenPipeError as error:
        raise RuntimeError(f"ffmpeg closed input for {path}") from error
    finally:
        video.unlink(missing_ok=True)
        arrays.unlink(missing_ok=True)


def render(args):
    from locomani.bench.humanoiddojo.env import HumanoidDojoEnv
    from locomani.bench.humanoiddojo.stack import PersistentStack

    start = perf_counter()
    winners = select_winners(args)
    pending = {}
    for task, path, out_stem in winners:
        if not (args.out_dir / task / f"{out_stem}.done.json").exists():
            pending.setdefault(task, []).append((path, out_stem))
    rendered = 0
    if pending:
        suffix = f"gpu{args.gpu}_s{args.shard_index}"
        cfg = HumanoidDojoConfig(
            render=True,
            eval_config=args.eval_config,
            render_socket=f"/tmp/hd_render_{suffix}_{os.getpid()}.sock",
        )
        with PersistentStack(
            cfg, gpu=args.gpu, work_dir=args.out_dir / f"_stack_{suffix}", start_renderer=True, start_policy=False
        ):
            for task, paths in pending.items():
                dst = args.out_dir / task
                dst.mkdir(parents=True, exist_ok=True)
                with closing(HumanoidDojoEnv(cfg, task)) as env:
                    for path, out_stem in paths:
                        replay(env, path, out_stem, dst, args.render_stride)
                        rendered += 1
    print(json.dumps(dict(rendered=rendered, skipped=len(winners) - rendered, elapsed_s=perf_counter() - start)))


def ranges(names, boundaries, original_key):
    return {
        name: dict(start=boundaries[i], end=boundaries[i + 1], original_key=original_key)
        for i, name in enumerate(names.split())
    }


def resolve_takeover_tick(data, stem: str, winners_dirs: list[Path] | None) -> int:
    if "takeover_tick" in data:
        return int(data["takeover_tick"])
    parts = stem.split("_", 1)
    base_stem = parts[1] if len(parts) == 2 and parts[0].startswith("d") and parts[0][1:].isdigit() else stem
    matches = [d / f"{base_stem}.npz" for d in (winners_dirs or []) if (d / f"{base_stem}.npz").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected 1 winner file for {stem} to resolve takeover_tick, found {len(matches)}")
    with np.load(matches[0]) as src:
        if "takeover_tick" not in src:
            raise ValueError(f"Missing takeover_tick in {matches[0]}")
        if int(src["spatial_seed"]) != int(data["spatial_seed"]) or len(src["actions"]) != len(data["actions"]):
            raise ValueError(f"Winner metadata mismatch between {stem} and {matches[0]}")
        return int(src["takeover_tick"])


def write_episode_video(src_mp4: Path, dst_mp4: Path, start_frame: int, expected_frames: int) -> None:
    if start_frame == 0:
        shutil.copyfile(src_mp4, dst_mp4)
        return
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(src_mp4),
        "-vf", f"trim=start_frame={start_frame},setpts=PTS-STARTPTS",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        "-movflags", "+faststart", str(dst_mp4),
    ]
    subprocess.run(cmd, check=True)
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=nb_read_frames", "-of", "default=nokey=1:noprint_wrappers=1",
            str(dst_mp4),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    actual_frames = int(probe.stdout.strip())
    if actual_frames != expected_frames:
        raise RuntimeError(f"Sliced video frame mismatch for {src_mp4}: expected {expected_frames}, got {actual_frames}")


def pack(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    joints = PI05_STATE_JOINT_NAMES
    names = [joints[i] for i in build_state46_indices(joints, range(len(joints)))]
    action_names = [f"motion_token_{i}" for i in range(64)] + names[29:]
    features = {
        STATE: dict(dtype="float32", shape=[46], names=names + ["gravity_x", "gravity_y", "gravity_z"]),
        "action": dict(dtype="float32", shape=[78], names=action_names),
        "timestamp": dict(dtype="float32", shape=[1], names=None),
        VIDEO: dict(
            dtype="video",
            shape=[480, 640, 3],
            names=["height", "width", "channels"],
            info={
                "video.fps": 50,
                "video.height": 480,
                "video.width": 640,
                "video.channels": 3,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        ),
    }
    for key in ("frame_index", "episode_index", "index", "task_index"):
        features[key] = dict(dtype="int64", shape=[1], names=None)
    modality = dict(
        state=ranges(
            "left_leg right_leg waist left_arm right_arm left_hand right_hand projected_gravity",
            [0, 6, 12, 15, 22, 29, 36, 43, 46],
            STATE,
        ),
        action=ranges("motion_token left_hand_joints right_hand_joints", [0, 64, 71, 78], "action"),
        video={"ego_view": {"original_key": VIDEO}},
        annotation={"human.task_description": {"original_key": "task_index"}},
    )
    for task in args.tasks:
        src = args.rendered_dir / task
        markers = sorted(src.glob("*.done.json"))
        n = len(markers)
        if not n:
            continue
        if n > 1000:
            raise ValueError(f"{task} exceeds the single 1000-episode chunk")
        dst = args.out_dir / task / "50hz"
        meta = dst / "meta"
        for directory in (meta, dst / "data/chunk-000", dst / "videos/chunk-000" / VIDEO):
            directory.mkdir(parents=True, exist_ok=True)
        prompt = TASK_CONFIG[task]["prompt"]
        episodes, frames = [], {STATE: [], "action": []}
        total = 0
        for i, marker in enumerate(markers):
            stem = marker.name.removesuffix(".done.json")
            with np.load(src / f"{stem}.npz") as data:
                states, actions = data["states46"], data["actions"]
                start_frame = (
                    resolve_takeover_tick(data, stem, getattr(args, "winners_dirs", None))
                    if getattr(args, "suffix_only", False)
                    else 0
                )
            if not 0 <= start_frame < len(actions):
                raise ValueError(f"Invalid start_frame {start_frame} for {stem} (len={len(actions)})")
            if start_frame:
                states, actions = states[start_frame:], actions[start_frame:]
            length = len(actions)
            columns = {}
            for key, values in ((STATE, states), ("action", actions)):
                if values.shape != (length, features[key]["shape"][0]) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {key} in {stem}")
                frames[key].append(values)
                columns[key] = pa.array(list(values), type=pa.list_(pa.float32()))
            ticks = np.arange(length, dtype=np.int64)
            columns.update(
                timestamp=ticks.astype(np.float32) / 50,
                frame_index=ticks,
                episode_index=np.full_like(ticks, i),
                index=ticks + total,
                task_index=np.zeros_like(ticks),
            )
            keys = dict(episode_chunk=0, episode_index=i, video_key=VIDEO)
            pq.write_table(pa.table(columns), dst / DATA_PATH.format(**keys))
            write_episode_video(src / f"{stem}.mp4", dst / VIDEO_PATH.format(**keys), start_frame, length)
            episodes.append(dict(episode_index=i, length=length, tasks=[prompt]))
            total += length
        stats = {}
        for key, parts in frames.items():
            values = np.concatenate(parts).astype(np.float64)
            q01, q99 = np.quantile(values, [0.01, 0.99], axis=0)
            stats[key] = dict(
                min=values.min(0).tolist(),
                max=values.max(0).tolist(),
                mean=values.mean(0).tolist(),
                std=values.std(0).tolist(),
                q01=q01.tolist(),
                q99=q99.tolist(),
                count=[total],
            )
        info = dict(
            codebase_version="v2.1",
            robot_type="g1_sonic_dex3",
            fps=50,
            total_frames=total,
            total_episodes=n,
            total_tasks=1,
            total_videos=n,
            total_chunks=1,
            chunks_size=1000,
            splits={"train": f"0:{n}"},
            features=features,
            data_path=DATA_PATH,
            video_path=VIDEO_PATH,
        )
        (meta / "tasks.jsonl").write_text(json.dumps(dict(task_index=0, task=prompt)) + "\n")
        (meta / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in episodes))
        for name, obj in (("info", info), ("modality", modality), ("stats", stats)):
            (meta / f"{name}.json").write_text(json.dumps(obj, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    renderer = commands.add_parser("render")
    packer = commands.add_parser("pack")
    for sub, func in ((renderer, render), (packer, pack)):
        sub.set_defaults(func=func)
        sub.add_argument("--out-dir", type=Path, required=True)
        sub.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(TASKS))
    packer.add_argument("--rendered-dir", type=Path, required=True)
    packer.add_argument("--suffix-only", action="store_true", help="Slice [takeover_tick:] to remove failed prefixes")
    packer.add_argument("--winners-dirs", nargs="+", type=Path, help="Optional winner dirs to look up takeover_tick")
    renderer.add_argument("--winners-dirs", nargs="+", type=Path, required=True)
    renderer.add_argument("--gpu", type=int, required=True)
    renderer.add_argument("--eval-config", default=HumanoidDojoConfig.eval_config)
    renderer.add_argument("--max-static", type=float, default=0.15)
    renderer.add_argument("--max-episodes-per-task", type=int)
    renderer.add_argument("--render-stride", type=int, default=1)
    renderer.add_argument("--shard-index", type=int, default=0)
    renderer.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()
    if args.func is render and (args.render_stride < 1 or not 0 <= args.shard_index < args.num_shards):
        parser.error("require render-stride >= 1 and 0 <= shard-index < num-shards")
    args.func(args)


if __name__ == "__main__":
    main()
