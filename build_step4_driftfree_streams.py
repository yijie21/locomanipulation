"""Slice rescue continuations and individual intervention windows, or audit them without writing."""
import argparse
import json
import pickle
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

base = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/datasets/locoman_36tasks_base")


def hand(left, right):
    l, r = np.mean(left), np.mean(right)
    return "L" if l > r + .08 else ("R" if r > l + .08 else "Bi")


def write_stream(out, items, balanced, target):
    if out.exists():
        shutil.rmtree(out)
    (out / "meta").mkdir(parents=True)
    for name in ("modality.json", "stats.json", "tasks.jsonl"):
        shutil.copy2(base / "meta" / name, out / "meta" / name)
    info = json.loads((base / "meta/info.json").read_text())
    schema = pq.read_schema(base / "data/chunk-000/episode_000000.parquet")
    task_ids = {t["task"]: t["task_index"] for t in map(json.loads, (base / "meta/tasks.jsonl").open())}
    episodes = []
    index = 0
    counts = defaultdict(Counter)
    for tid, slices in items.items():
        meta = base_eps[tid][0]
        prompt = meta["tasks"][0]
        sides = Counter(s[0] for s in slices)
        for side, video, start, frames in slices:
            n = len(frames)
            assert n >= 48
            ratio = target / len(slices)
            if tid in balanced and sides["L"] and sides["R"] and side != "Bi":
                ratio = target / (2 * sides[side])
            for copy in range(max(1, min(args.max_copies, round(ratio)))):
                i = len(episodes)
                chunk = f"chunk-{i//1000:03d}"
                dest = out / "videos" / chunk / "observation.images.head_camera_left" / f"episode_{i:06d}.mp4"
                parquet = out / "data" / chunk / f"episode_{i:06d}.parquet"
                dest.parent.mkdir(parents=True, exist_ok=True)
                parquet.parent.mkdir(parents=True, exist_ok=True)
                if copy:
                    dest.symlink_to(first)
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
                    "timestamp": np.arange(n, dtype=np.float32) * 0.02,
                    "frame_index": range(n), "episode_index": [i] * n,
                    "index": range(index, index + n), "task_index": [task_ids[prompt]] * n,
                }, schema=schema)
                pq.write_table(table, parquet)
                episodes.append(dict(episode_index=i, source_episode_index=-1, category=meta["category"],
                    task_id=tid, camera_downward_pitch_deg=meta["camera_downward_pitch_deg"], tasks=[prompt],
                    length=n, source_video=str(video), start_frame=start))
                index += n
                counts[tid][side] += 1
    total = len(episodes)
    assert total > 0
    info.update(total_episodes=total, total_frames=index, total_videos=total,
                total_chunks=(total+999)//1000, splits={"train": f"0:{total}"})
    (out / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    return dict(episodes=total, frames=index, copies={k: sum(v.values()) for k, v in counts.items()}, hand_copies=counts)


ap = argparse.ArgumentParser()
ap.add_argument("--harvest-roots", required=True)
ap.add_argument("--out-cont-dir", type=Path)
ap.add_argument("--out-win-dir", type=Path)
ap.add_argument("--summary-out", type=Path, required=True)
ap.add_argument("--exclude-sonic-step-bridges", action="store_true")
ap.add_argument("--target-cont", type=int, default=16)
ap.add_argument("--target-win", type=int, default=20)
ap.add_argument("--max-copies", type=int, default=4)
args = ap.parse_args()
clean = args.exclude_sonic_step_bridges
if bool(args.out_cont_dir) != bool(args.out_win_dir):
    ap.error("specify both stream directories or neither for a summary")
base_eps = defaultdict(list)
for e in map(json.loads, (base / "meta/episodes.jsonl").open()):
    base_eps[e["task_id"]].append(e)

best = {}
raw = set()
for root in args.harvest_roots.split(","):
    for path in sorted(Path(root).glob("harvest_*/rescued/*.pkl")):
        with path.open("rb") as f:
            item = pickle.load(f)
        key = item["task_id"], item["scene_idx"], item["suite"], item.get("pert_seed", 0)
        raw.add(key)
        frames = item["rec_frames"]
        ix = np.flatnonzero([f["is_steered"] for f in frames])
        assert len(ix), path
        label = item["win_label"]
        step_bridge = (clean or "sonic_step" not in label) and any(s in label for s in ("step_align", "walk_push", "alt_planar"))
        if step_bridge and ix[-1] >= 55:
            continue
        start = int(ix[-1])+1 if step_bridge else max(0, int(ix[0])-3)
        length = len(frames) - start
        if clean and length < 48:
            continue
        rank = (clean and step_bridge, length)
        if key not in best or rank < best[key][0]:
            best[key] = rank, frames, start, Path(item["mp4_path"]), ix, step_bridge

cont, win = defaultdict(list), defaultdict(list)
stats = defaultdict(Counter)
for key in raw:
    stats[key[0]]["raw"] += 1
for (tid, _, _, _), (_, frames, start, video, ix, step_bridge) in sorted(best.items()):
    s = stats[tid]
    s["strict"] += 1
    n = len(frames)
    tail = frames[start:]
    if len(tail) >= 48:
        s["discarded_prefix"] += start
        s["cont_frames"] += len(tail)
        s["cont"] += 1
        side = hand([f["lhc"] for f in tail], [f["rhc"] for f in tail])
        s["hand_" + side] += 1
        cont[tid].append((side, video, start, tail))
    if step_bridge:
        s["legacy_sliced"] += 1
        continue
    for segment in np.split(ix, np.flatnonzero(np.diff(ix)>1)+1):
        a = max(0, int(segment[0])-4)
        b = min(n, max(int(segment[-1])+52, a+72))
        if b-a < 48:
            a = max(0, n-72)
        assert b-a >= 48 and a <= segment[0] <= segment[-1] < b
        clip = frames[a:b]
        side = hand([f["lhc"] for f in clip], [f["rhc"] for f in clip])
        win[tid].append((side, video, a, clip))
        s["windows"] += 1
        s["window_frames"] += len(clip)
        s["steered_frames"] += len(segment)

balanced = set()
gated = []
for tid in sorted(set(cont) | set(win)):
    eps = base_eps[tid]
    hands = Counter()
    for j in np.linspace(0, len(eps)-1, min(24, len(eps)), dtype=int):
        i = eps[j]["episode_index"]
        t = pq.read_table(base / f"data/chunk-{i//1000:03d}/episode_{i:06d}.parquet",
                          columns=["action.left_hand_close", "action.right_hand_close"])
        hands[hand(t[0].to_pylist(), t[1].to_pylist())] += 1
    if min(hands["L"], hands["R"]) >= .20 * sum(hands.values()):
        balanced.add(tid)
        sides = {row[0] for row in cont[tid]}
        if sides in ({"L"}, {"R"}):
            gated.append(tid)
            cont.pop(tid)
            win.pop(tid, None)

summary = dict(continuation_count=sum(len(rows) for rows in cont.values()),
               window_count=sum(len(rows) for rows in win.values()), tasks=dict(sorted(stats.items())), gated=gated, raw=len(raw), strict=len(best),
               pre_failure_drift_frames=sum(max(0, int(ix[0])-3-start) for _, _, start, _, ix, _ in best.values()))
assert summary["pre_failure_drift_frames"] == 0
if args.out_cont_dir:
    summary["continuations"] = write_stream(args.out_cont_dir, cont, balanced, args.target_cont)
    summary["transitions"] = write_stream(args.out_win_dir, win, balanced, args.target_win)
args.summary_out.write_text(json.dumps(summary, indent=2) + "\n")
print(summary)
