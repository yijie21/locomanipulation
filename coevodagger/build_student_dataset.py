import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import shutil
import subprocess

import numpy as np

from .manifest import TARGET_TASKS, job_key

COLUMNS = ("coevodagger.controller_id", "coevodagger.segment_weight", "coevodagger.active_dim_mask")


def build_chunk_supervision_masks(controller_ids, segment_weights, active_dim_masks,
                                  step_index, delta_indices, action_dim=66):
    idx = step_index + np.asarray(delta_indices)
    valid = (idx >= 0) & (idx < len(controller_ids))
    idx = idx.clip(0, len(controller_ids) - 1)
    ids = np.asarray(controller_ids)[idx]
    valid &= np.logical_and.accumulate(ids == ids[0])
    dims = np.stack(np.asarray(active_dim_masks)[idx]).astype(np.float32, copy=False).reshape(len(idx), action_dim)
    weights = np.zeros(len(idx), np.float32)
    dims[~valid] = 0
    weights[valid] = np.asarray(segment_weights)[idx[valid]]
    return valid, dims, weights


def select_trajectory(item, args):
    frames = item["rec_frames"]
    legacy = "controller_id" not in frames[0]
    ids = np.array([f["is_steered" if legacy else "controller_id"] for f in frames], dtype=np.int32)
    teacher = np.flatnonzero(ids)
    bridge = legacy and any(x in item["win_label"] for x in ("step_align", "walk_push", "alt_planar"))
    start = max(0, int(teacher[0]) - args.pre_context_ticks)
    if bridge and args.exclude_legacy_step_bridges:
        if teacher[-1] >= 55:
            return None
        start = int(teacher[-1]) + 1
        if len(frames) - start < 48:
            return None

    weights = np.ones(len(frames), np.float32)
    if legacy:
        for end in np.flatnonzero((ids[:-1] != 0) & (ids[1:] == 0)) + 1:
            weights[end:end + args.handback_ticks] = args.handback_weight
    else:
        for i, f in enumerate(frames):
            if f["segment_role"] == "handback":
                weights[i] = args.handback_weight
    weights[teacher] = args.repair_weight
    ones = np.ones(66, np.float32)
    masks = np.stack([f.get("active_dim_mask", ones) if legacy else f["active_dim_mask"]
                      for f in frames[start:]]).astype(np.float32)
    assert masks.shape == (len(frames) - start, 66) and np.isin(masks, [0, 1]).all()
    return (bridge, len(masks)), start, ids[start:], weights[start:], masks


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", type=Path, default=Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/datasets/locoman_36tasks_base"))
    p.add_argument("--out-dir", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--build-base-subset", action="store_true")
    src.add_argument("--harvest-roots", nargs="+", type=Path)
    p.add_argument("--targets-only", action="store_true")
    p.add_argument("--exclude-legacy-step-bridges", action="store_true")
    p.add_argument("--pre-context-ticks", type=int, default=0)
    p.add_argument("--handback-ticks", type=int, default=40)
    p.add_argument("--repair-weight", type=float, default=2.)
    p.add_argument("--handback-weight", type=float, default=1.5)
    p.add_argument("--max-copies", type=int, default=2)
    args = p.parse_args()
    assert args.max_copies >= 1 and min(args.pre_context_ticks, args.handback_ticks) >= 0
    base, out = args.base_dir.resolve(), args.out_dir
    meta = base / "meta"
    info = json.loads((meta / "info.json").read_text())
    demos = list(map(json.loads, (meta / "episodes.jsonl").read_text().splitlines()))
    examples = {e["task_id"]: e for e in demos}
    task_ids = {t["task"]: t["task_index"] for t in map(json.loads, (meta / "tasks.jsonl").read_text().splitlines())}
    schema = pq.read_schema(base / "data/chunk-000/episode_000000.parquet")
    episodes = []
    index = 0
    if args.build_base_subset:
        sources = [(e, None) for e in demos if not args.targets_only or e["task_id"] in TARGET_TASKS]
    else:
        best = {}
        for root in args.harvest_roots:
            for path in sorted(root.rglob("*.pkl")):
                item = pickle.loads(path.read_bytes())
                if item["task_id"] not in TARGET_TASKS:
                    continue
                key = (*job_key(item), item.get("pert_seed", 0))
                selected = select_trajectory(item, args)
                if selected is not None and (key not in best or selected[0] < best[key][1][0]):
                    best[key] = path, selected
        sources = [(examples[k[0]], value) for k, value in sorted(best.items())]
        counts = Counter(e["task_id"] for e, _ in sources)
        for name, kind in zip(COLUMNS, (pa.int32(), pa.float32(), pa.list_(pa.float32(), 66))):
            schema = schema.append(pa.field(name, kind))

    assert sources
    out.mkdir(parents=True)
    (out / "meta").mkdir()
    for name in ("modality.json", "stats.json", "tasks.jsonl"):
        shutil.copy2(meta / name, out / "meta" / name)
    for demo, rescue in sources:
        tid = demo["task_id"]
        if rescue is None:
            old = demo["episode_index"]
            video = base / info["video_path"].format(episode_chunk=old//1000, episode_index=old,
                                                      video_key="observation.images.head_camera_left")
            data = base / info["data_path"].format(episode_chunk=old//1000, episode_index=old)
            copies, n = 1, demo["length"]
        else:
            assert tid in TARGET_TASKS
            path, ((_, n), start, ids, weights, masks) = rescue
            item = pickle.loads(path.read_bytes())
            frames = item["rec_frames"][start:]
            video = Path(item["mp4_path"])
            copies = min(args.max_copies, round(max(counts.values()) / counts[tid]))
        for copy in range(copies):
            i = len(episodes)
            dest = out / info["video_path"].format(episode_chunk=i//1000, episode_index=i,
                                                    video_key="observation.images.head_camera_left")
            parquet = out / info["data_path"].format(episode_chunk=i//1000, episode_index=i)
            dest.parent.mkdir(parents=True, exist_ok=True)
            parquet.parent.mkdir(parents=True, exist_ok=True)
            if rescue is None:
                dest.symlink_to(video)
                if args.targets_only:
                    table = pq.read_table(data)
                    for key, values in (("episode_index", [i]*n), ("index", range(index, index+n))):
                        field = schema.field(key)
                        table = table.set_column(schema.get_field_index(key), field, pa.array(values, type=field.type))
                    pq.write_table(table, parquet)
                else:
                    parquet.symlink_to(data)
                row = dict(demo, episode_index=i, source_episode_index=old)
            else:
                if copy:
                    dest.symlink_to(first.resolve())
                else:
                    first = dest
                    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                                    f"trim=start_frame={start}:end_frame={start+n},setpts=PTS-STARTPTS,scale=672:376",
                                    "-r", "50", "-c:v", "libx264", "-threads", "4", str(dest)], check=True)
                    actual = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(dest)])
                    assert int(actual) == n, dest
                table = pa.table({
                    "observation.state": [f["state43"] for f in frames],
                    "observation.eef_state": [f["eef14"] for f in frames],
                    "observation.root_orientation": [f["root_quat"] for f in frames],
                    "observation.projected_gravity": [f["proj_grav"] for f in frames],
                    "observation.cpp_rotation_offset": [[1, 0, 0, 0]] * n,
                    "observation.init_base_quat": [frames[0]["root_quat"]] * n,
                    "action.motion_token": [f["motion_token"] for f in frames],
                    "action.left_hand_close": [[f["lhc"]] for f in frames],
                    "action.right_hand_close": [[f["rhc"]] for f in frames],
                    "timestamp": np.arange(n, dtype=np.float32) * .02,
                    "frame_index": range(n), "episode_index": [i] * n, "index": range(index, index+n),
                    "task_index": [task_ids[demo["tasks"][0]]] * n,
                    COLUMNS[0]: ids, COLUMNS[1]: weights, COLUMNS[2]: list(masks),
                }, schema=schema)
                pq.write_table(table, parquet)
                row = dict(episode_index=i, source_episode_index=-1, task_id=tid, category=demo["category"],
                           tasks=demo["tasks"], camera_downward_pitch_deg=demo["camera_downward_pitch_deg"],
                           length=n, start_frame=start, source_video=str(video))
            episodes.append(row)
            index += n
    total = len(episodes)
    info.update(total_episodes=total, total_frames=index, total_videos=total,
                total_chunks=(total+999)//1000, splits={"train": f"0:{total}"})
    (out / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    print(total, index, Counter(e["task_id"] for e in episodes))


if __name__ == "__main__":
    main()
