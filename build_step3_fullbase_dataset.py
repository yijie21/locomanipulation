"""Mount the full LocoMan base and append hand-consistent train_raw rescues."""
import json
import pickle
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
base = MVP / "datasets/locoman_36tasks_base"
out = MVP / "datasets/locoman_70k_step3_fullbase_zeroplanner"
camera = "observation.images.head_camera_left"


def hand(left, right):
    l, r = np.mean(left), np.mean(right)
    return "L" if l > r + 0.08 else ("R" if r > l + 0.08 else "Bi")


def copies(target, count):
    return max(1, min(6, round(target / count)))


if out.exists():
    shutil.rmtree(out)
for folder in ("meta", "data", "videos"):
    (out / folder).mkdir(parents=True)
for name in ("modality.json", "stats.json", "tasks.jsonl"):
    shutil.copy2(base / "meta" / name, out / "meta" / name)
for folder, ext in (("data", "parquet"), ("videos", "mp4")):
    for ch in range(4):
        chunk = Path(folder) / f"chunk-{ch:03d}"
        (out / chunk).symlink_to(base / chunk)
    chunk = Path(folder) / "chunk-004"
    if folder == "videos":
        chunk /= camera
    (out / chunk).mkdir(parents=True)
    for i in range(4000, 4549):
        path = chunk / f"episode_{i:06d}.{ext}"
        (out / path).symlink_to(base / path)

info = json.loads((base / "meta/info.json").read_text())
lines = [s for s in (base / "meta/episodes.jsonl").read_text().splitlines() if s.strip()]
base_eps = defaultdict(list)
for ep in map(json.loads, lines):
    base_eps[ep["task_id"]].append(ep)
task_ids = {t["task"]: t["task_index"] for t in map(json.loads, (base / "meta/tasks.jsonl").read_text().splitlines())}
schema = pq.read_schema(out / "data/chunk-000/episode_000000.parquet")
global_idx = info["total_frames"]

best = {}
for root in (MVP / "rsi_70k_step2_20261214", MVP / "rsi_70k_step3_full_20261214"):
    for path in sorted(root.glob("harvest_*/rescued/*.pkl")):
        with path.open("rb") as f:
            item = pickle.load(f)
        frames = item["rec_frames"]
        video = Path(item["mp4_path"])
        if not video.is_file() or len(frames) < 45:
            continue
        start = 0
        if any(tag in item["win_label"] for tag in ("step_align", "walk_push", "alt_planar")):
            steered = [i for i, f in enumerate(frames) if f["is_steered"]]
            if steered:
                if steered[-1] >= 55 or len(frames) - steered[-1] < 60:
                    continue
                start = steered[-1] + 1
        key = item["task_id"], int(item["scene_idx"]), item["suite"]
        if key not in best or len(frames) - start < len(best[key][0]):
            best[key] = frames[start:], video, start

rescues = defaultdict(list)
for (tid, _, _), (frames, video, start) in sorted(best.items()):
    side = hand([f["lhc"] for f in frames], [f["rhc"] for f in frames])
    rescues[tid].append((side, frames, video, start))

gated = {}
audit = {}
counts = Counter()
for tid, items in rescues.items():
    eps = base_eps[tid]
    sample = np.linspace(0, len(eps) - 1, min(24, len(eps)), dtype=int)
    hands = Counter()
    for idx in sample:
        i = eps[idx]["episode_index"]
        table = pq.read_table(out / f"data/chunk-{i//1000:03d}/episode_{i:06d}.parquet",
                              columns=["action.left_hand_close", "action.right_hand_close"])
        hands[hand(table[0].to_pylist(), table[1].to_pylist())] += 1
    both = min(hands["L"], hands["R"]) >= 0.2 * len(sample)
    sides = Counter(row[0] for row in items)
    audit[tid] = dict(base_sample=hands, strict=sides)
    if both and not sides["Bi"] and not (sides["L"] and sides["R"]):
        gated[tid] = "unilateral_hand_skew"
        continue

    target = round(0.28 * len(eps))
    balanced = both and sides["L"] and sides["R"]
    prompt = eps[0]["tasks"][0]
    for side, frames, video, start in items:
        repeat = copies(target / 2, sides[side]) if balanced and side != "Bi" else copies(target, len(items))
        n = len(frames)
        for copy_i in range(repeat):
            i = len(lines)
            chunk = f"chunk-{i//1000:03d}"
            dest = out / "videos" / chunk / camera / f"episode_{i:06d}.mp4"
            parquet = out / "data" / chunk / f"episode_{i:06d}.parquet"
            dest.parent.mkdir(parents=True, exist_ok=True)
            parquet.parent.mkdir(exist_ok=True)
            if copy_i:
                dest.symlink_to(first)
            else:
                first = dest
                probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,nb_frames", "-of", "json", str(video)])
                stream = json.loads(probe)["streams"][0]
                assert int(stream["nb_frames"]) == start + n, video
                if start or (stream["width"], stream["height"]) != (672, 376):
                    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                                    f"trim=start_frame={start},setpts=PTS-STARTPTS,scale=672:376",
                                    "-r", "50", "-c:v", "libx264", str(dest)], check=True)
                else:
                    shutil.copy2(video, dest)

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
                "timestamp": np.arange(n, dtype=np.float32) * 0.02,
                "frame_index": range(n), "episode_index": [i] * n,
                "index": range(global_idx, global_idx + n), "task_index": [task_ids[prompt]] * n,
            }, schema=schema)
            pq.write_table(table, parquet)
            lines.append(json.dumps(dict(episode_index=i, source_episode_index=-1, category=tid.split("/")[0],
                task_id=tid, camera_downward_pitch_deg=eps[0]["camera_downward_pitch_deg"], tasks=[prompt], length=n)))
            global_idx += n
            counts[tid] += 1

total = len(lines)
assert total == 4549 + sum(counts.values()) > 4549 and global_idx > info["total_frames"]
info.update(total_episodes=total, total_frames=global_idx, total_videos=total,
            total_chunks=(total + 999) // 1000, splits={"train": f"0:{total}"})
(out / "meta/episodes.jsonl").write_text("\n".join(lines) + "\n")
(out / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
summary = dict(base_episodes=4549, strict_rescues=len(best), gated_out_tasks=gated, hand_counts=audit,
               copies_by_task=counts, rescued_episode_copies=sum(counts.values()), total_episodes=total, total_frames=global_idx)
(out / "step3_dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
