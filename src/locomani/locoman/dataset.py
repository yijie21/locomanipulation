"""Student correction dataset in the LeRobot layout (ported from coevodagger/build_student_dataset.py).

Every frame of a teacher episode carries a controller id; the builder turns ids into per-frame segment weights,
and training (`train.py`) truncates each 40-step action chunk at the first controller switch and masks the action
dimensions the controller did not set. Controller ids:

    0 student, 1 teacher repair (tier A), 2 handback, 3 teacher full recovery (tier B),
    4 teacher fallback tokens (directly encoded, decision Q7 C)

Handback frames are student actions after a repair, so for chunk truncation they belong with the student (a chunk
that starts in a handback runs on into student frames), as in the legacy builder, where handback frames had id 0.

A teacher episode (one pickle per verified rescue) is a dict with `task_id`, `scene_idx`, `suite`, optional
`pert_seed`, `mp4_path` (50 fps, one frame per tick) and `rec_frames`; each frame has `controller_id`,
`active_dim_mask` (66 values in {0, 1}), `state43`, `eef14`, `root_quat`, `proj_grav`, `motion_token` (64),
`lhc` and `rhc`.

The output keeps the legacy layout: the base dataset's meta files, `info.json` paths, one parquet and one mp4 per
episode, and three extra columns on correction episodes (`COLUMNS`).

`--third-person-dir` also films every correction episode for people to watch (`views`: over the robot's shoulder, the
episode's head-camera video inset), beside the dataset, never inside it.

    python -m locomani.locoman.dataset --base-dir BASE --out-dir OUT --harvest-roots DIR [DIR ...]
        [--third-person-dir DIR --locoman-config CFG]
    python -m locomani.locoman.dataset --base-dir BASE --out-dir OUT --build-base-subset [--targets-only]
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

COLUMNS = ("coevodagger.controller_id", "coevodagger.segment_weight", "coevodagger.active_dim_mask")
ACTION_DIM = 66
STUDENT, REPAIR, HANDBACK, RECOVERY, FALLBACK = range(5)
CONTROLLER_NAMES = ("student", "repair", "handback", "recovery", "fallback")
TEACHER_IDS = (REPAIR, RECOVERY, FALLBACK)
DEFAULT_SEGMENT_WEIGHTS = (1.0, 2.0, 1.5, 1.0, 0.5)
# Chunk-truncation group of each controller id: handback continues the student's own control.
CHUNK_GROUP = np.array([STUDENT, REPAIR, STUDENT, RECOVERY, FALLBACK])
VIDEO_KEY = "observation.images.head_camera_left"


def build_chunk_supervision_masks(
    controller_ids, segment_weights, active_dim_masks, step_index, delta_indices, action_dim=ACTION_DIM
):
    """Validity, dimension mask and weight of each step of the chunk that starts at `step_index`.

    A chunk step is valid while it is inside the episode and its controller group matches the first step's.
    `segment_weights` are per frame. Returns `(valid [H], dims [H, action_dim], weights [H])`.
    """
    idx = step_index + np.asarray(delta_indices)
    valid = (idx >= 0) & (idx < len(controller_ids))
    idx = idx.clip(0, len(controller_ids) - 1)
    groups = CHUNK_GROUP[np.asarray(controller_ids)[idx]]
    valid &= np.logical_and.accumulate(groups == groups[0])
    dims = np.stack(np.asarray(active_dim_masks)[idx]).astype(np.float32, copy=False).reshape(len(idx), action_dim)
    weights = np.zeros(len(idx), np.float32)
    dims[~valid] = 0
    weights[valid] = np.asarray(segment_weights)[idx[valid]]
    return valid, dims, weights


def segment_weights_for(controller_ids, table=DEFAULT_SEGMENT_WEIGHTS):
    """Per-frame weights from the per-controller table."""
    table = np.asarray(table, np.float32)
    if table.shape != (len(CONTROLLER_NAMES),):
        raise ValueError(f"segment weights need one value per controller id {CONTROLLER_NAMES}")
    return table[np.asarray(controller_ids)]


def select_trajectory(item, pre_context_ticks=0, segment_weights=DEFAULT_SEGMENT_WEIGHTS):
    """The supervised slice of a teacher episode, or None when no teacher frame exists.

    The slice starts `pre_context_ticks` before the first teacher frame. Returns
    `(length, start, ids, weights, masks)` for the slice.
    """
    frames = item["rec_frames"]
    ids = np.array([f["controller_id"] for f in frames], dtype=np.int32)
    if ids.size == 0 or ids.min() < 0 or ids.max() >= len(CONTROLLER_NAMES):
        raise ValueError(f"controller ids must lie in 0..{len(CONTROLLER_NAMES) - 1}")
    teacher = np.flatnonzero(np.isin(ids, TEACHER_IDS))
    if not teacher.size:
        return None
    start = max(0, int(teacher[0]) - pre_context_ticks)
    weights = segment_weights_for(ids, segment_weights)
    masks = np.stack([np.asarray(f["active_dim_mask"]) for f in frames[start:]]).astype(np.float32)
    if masks.shape != (len(frames) - start, ACTION_DIM) or not np.isin(masks, [0, 1]).all():
        raise ValueError("active_dim_mask must hold 66 values in {0, 1} per frame")
    return len(masks), start, ids[start:], weights[start:], masks


def episode_key(item):
    return item["task_id"], item["scene_idx"], item["suite"], item.get("pert_seed", 0)


def harvest(roots, tasks, pre_context_ticks=0, segment_weights=DEFAULT_SEGMENT_WEIGHTS):
    """The shortest supervised slice per (task, scene, suite, pert_seed) of each root, keyed by that and the root's
    index: every root keeps its own. The rounds of the outer loop harvest the same scenes with the same seeds (their
    students and teacher packages differ), so the rounds' roots together train the student on all their rescues
    (2026-12-17). Roots that are the same directory or lie inside one another are refused (one rescue would count twice).
    """
    resolved = [Path(r).resolve() for r in roots]
    for i, a in enumerate(resolved):
        for b in resolved[i + 1 :]:
            if a == b or a in b.parents or b in a.parents:
                raise ValueError(f"harvest roots overlap: {a} and {b}")
    best = {}
    for index, root in enumerate(roots):
        for path in sorted(Path(root).rglob("*.pkl")):
            item = pickle.loads(path.read_bytes())
            if item["task_id"] not in tasks:
                continue
            selected = select_trajectory(item, pre_context_ticks, segment_weights)
            key = (*episode_key(item), index)
            if selected is not None and (key not in best or selected[0] < best[key][1][0]):
                best[key] = path, selected
    return dict(sorted(best.items()))


def _trim_video(source, dest, start, n):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-vf",
            f"trim=start_frame={start}:end_frame={start + n},setpts=PTS-STARTPTS,scale=672:376",
            "-r",
            "50",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            str(dest),
        ],
        check=True,
    )
    actual = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            str(dest),
        ]
    )
    if int(actual) != n:
        raise RuntimeError(f"{dest}: {int(actual)} frames, expected {n}")


def build(
    base_dir,
    out_dir,
    tasks,
    *,
    harvest_roots=None,
    targets_only=False,
    pre_context_ticks=0,
    segment_weights=DEFAULT_SEGMENT_WEIGHTS,
    max_copies=2,
    trim_video=_trim_video,
):
    """Write the base subset (`harvest_roots` None) or the correction dataset; returns the episode rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    if max_copies < 1 or pre_context_ticks < 0:
        raise ValueError("max_copies must be >= 1 and pre_context_ticks >= 0")
    tasks = tuple(tasks)
    base, out = Path(base_dir).resolve(), Path(out_dir)
    meta = base / "meta"
    info = json.loads((meta / "info.json").read_text())
    demos = list(map(json.loads, (meta / "episodes.jsonl").read_text().splitlines()))
    examples = {e["task_id"]: e for e in demos}
    task_ids = {t["task"]: t["task_index"] for t in map(json.loads, (meta / "tasks.jsonl").read_text().splitlines())}
    schema = pq.read_schema(base / "data/chunk-000/episode_000000.parquet")
    if harvest_roots is None:
        sources = [(e, None) for e in demos if not targets_only or e["task_id"] in tasks]
    else:
        best = harvest(harvest_roots, tasks, pre_context_ticks, segment_weights)
        sources = [(examples[key[0]], value) for key, value in best.items()]
        counts = Counter(e["task_id"] for e, _ in sources)
        for name, kind in zip(COLUMNS, (pa.int32(), pa.float32(), pa.list_(pa.float32(), ACTION_DIM))):
            schema = schema.append(pa.field(name, kind))
    if not sources:
        raise ValueError("no episodes to write")
    out.mkdir(parents=True)
    (out / "meta").mkdir()
    for name in ("modality.json", "stats.json", "tasks.jsonl"):
        shutil.copy2(meta / name, out / "meta" / name)
    episodes = []
    index = 0
    for demo, rescue in sources:
        tid = demo["task_id"]
        if rescue is None:
            old = demo["episode_index"]
            video = base / info["video_path"].format(episode_chunk=old // 1000, episode_index=old, video_key=VIDEO_KEY)
            data = base / info["data_path"].format(episode_chunk=old // 1000, episode_index=old)
            copies, n = 1, demo["length"]
        else:
            path, (n, start, ids, weights, masks) = rescue
            item = pickle.loads(path.read_bytes())
            frames = item["rec_frames"][start:]
            video = Path(item["mp4_path"])
            copies = min(max_copies, round(max(counts.values()) / counts[tid]))
        first = None  # the trimmed video of copy 0; later copies link to it
        for copy in range(copies):
            i = len(episodes)
            dest = out / info["video_path"].format(episode_chunk=i // 1000, episode_index=i, video_key=VIDEO_KEY)
            parquet = out / info["data_path"].format(episode_chunk=i // 1000, episode_index=i)
            dest.parent.mkdir(parents=True, exist_ok=True)
            parquet.parent.mkdir(parents=True, exist_ok=True)
            if rescue is None:
                dest.symlink_to(video)
                if targets_only:
                    table = pq.read_table(data)
                    for key, values in (("episode_index", [i] * n), ("index", range(index, index + n))):
                        field = schema.field(key)
                        table = table.set_column(schema.get_field_index(key), field, pa.array(values, type=field.type))
                    pq.write_table(table, parquet)
                else:
                    parquet.symlink_to(data)
                row = dict(demo, episode_index=i, source_episode_index=old)
            else:
                if first is None:
                    first = dest
                    trim_video(video, dest, start, n)
                else:
                    dest.symlink_to(first.resolve())
                table = pa.table(
                    {
                        "observation.state": [f["state43"] for f in frames],
                        "observation.eef_state": [f["eef14"] for f in frames],
                        "observation.root_orientation": [f["root_quat"] for f in frames],
                        "observation.projected_gravity": [f["proj_grav"] for f in frames],
                        "observation.cpp_rotation_offset": [[1, 0, 0, 0]] * n,
                        "observation.init_base_quat": [frames[0]["root_quat"]] * n,
                        "action.motion_token": [f["motion_token"] for f in frames],
                        "action.left_hand_close": [[f["lhc"]] for f in frames],
                        "action.right_hand_close": [[f["rhc"]] for f in frames],
                        "timestamp": np.arange(n, dtype=np.float32) * 0.02,
                        "frame_index": range(n),
                        "episode_index": [i] * n,
                        "index": range(index, index + n),
                        "task_index": [task_ids[demo["tasks"][0]]] * n,
                        COLUMNS[0]: ids,
                        COLUMNS[1]: weights,
                        COLUMNS[2]: list(masks),
                    },
                    schema=schema,
                )
                pq.write_table(table, parquet)
                row = dict(
                    episode_index=i,
                    source_episode_index=-1,
                    task_id=tid,
                    category=demo["category"],
                    tasks=demo["tasks"],
                    camera_downward_pitch_deg=demo["camera_downward_pitch_deg"],
                    length=n,
                    start_frame=start,
                    source_video=str(video),
                )
            episodes.append(row)
            index += n
    total = len(episodes)
    info.update(
        total_episodes=total,
        total_frames=index,
        total_videos=total,
        total_chunks=(total + 999) // 1000,
        splits={"train": f"0:{total}"},
    )
    (out / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    return episodes


def _weights(text):
    values = tuple(float(v) for v in text.split(","))
    if len(values) != len(CONTROLLER_NAMES):
        raise argparse.ArgumentTypeError(f"give {len(CONTROLLER_NAMES)} weights for {','.join(CONTROLLER_NAMES)}")
    return values


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-dir", type=Path, required=True, help="the LeRobot base dataset (locoman_36tasks_base)")
    p.add_argument("--out-dir", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--build-base-subset", action="store_true")
    src.add_argument("--harvest-roots", nargs="+", type=Path)
    p.add_argument("--tasks", nargs="+", help="task ids (default: manifest.PILOT_TASKS)")
    p.add_argument("--targets-only", action="store_true", help="base subset: only the target tasks")
    p.add_argument("--pre-context-ticks", type=int, default=0)
    p.add_argument(
        "--segment-weights",
        type=_weights,
        default=DEFAULT_SEGMENT_WEIGHTS,
        help="per-controller weights, " + ",".join(CONTROLLER_NAMES),
    )
    p.add_argument("--max-copies", type=int, default=2)
    p.add_argument("--third-person-dir", type=Path, help="also write third-person videos here (locomani.locoman.views)")
    p.add_argument(
        "--locoman-config", type=Path, help="with --third-person-dir: the LocomanConfig the harvest ran with"
    )
    args = p.parse_args(argv)
    cfg = None
    if args.third_person_dir is not None:
        if args.build_base_subset or args.locoman_config is None:
            p.error("--third-person-dir films correction episodes: give --harvest-roots and --locoman-config")
        if args.third_person_dir.exists():
            p.error(f"{args.third_person_dir} exists: move it away to build again")
        from .config import LocomanConfig

        cfg = LocomanConfig.load(args.locoman_config)
    tasks = args.tasks
    if tasks is None:
        from .manifest import PILOT_TASKS

        tasks = PILOT_TASKS
    episodes = build(
        args.base_dir,
        args.out_dir,
        tasks,
        harvest_roots=None if args.build_base_subset else args.harvest_roots,
        targets_only=args.targets_only,
        pre_context_ticks=args.pre_context_ticks,
        segment_weights=args.segment_weights,
        max_copies=args.max_copies,
    )
    print(len(episodes), sum(e["length"] for e in episodes), Counter(e["task_id"] for e in episodes))
    if cfg is not None:
        from .views import render_dataset

        render_dataset(args.out_dir, args.third_person_dir, cfg)


if __name__ == "__main__":
    main()
