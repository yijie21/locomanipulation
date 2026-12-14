import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/ml-platform-auto-created-required-2111674479-cn-shanghai/yijie/datasets/LocoMan/LocoMan_full")
SRC = REPO / "data/sonic_six_mujoco_left"
OUT = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/datasets/locoman_2tasks_base")

if OUT.exists():
    shutil.rmtree(OUT)

(OUT / "meta").mkdir(parents=True, exist_ok=True)
(OUT / "data/chunk-000").mkdir(parents=True, exist_ok=True)
(OUT / "videos/chunk-000/observation.images.head_camera_left").mkdir(parents=True, exist_ok=True)

TASKS = [
    (0, "Bimanual-Coordination/task6", "Pick up the box from the floor, then put it on the table.", range(3298, 3401), 40),
    (1, "Whole-Body-Coordination/task2", "Pick up the hourglass from the workbench, then put it in the bottom drawer.", range(1914, 2003), 50),
]

tasks_lines = []
episodes_lines = []
new_ep = 0
global_idx = 0

import urllib.request

BASE_URL = "https://hf-mirror.com/datasets/Zhutengjie/LocoMan/resolve/main/data/sonic_six_mujoco_left"

def ensure_smudged(p: Path, rel: str):
    if not p.exists() or p.stat().st_size < 1000:
        url = f"{BASE_URL}/{rel}"
        print(f"Fetching {url} -> {p}")
        urllib.request.urlretrieve(url, p)

for task_idx, tid, prompt, ep_range, pitch in TASKS:
    tasks_lines.append(json.dumps({"task_index": task_idx, "task": prompt}))
    for old_ep in ep_range:
        old_chunk = old_ep // 1000
        rel_pq = f"data/chunk-{old_chunk:03d}/episode_{old_ep:06d}.parquet"
        rel_mp4 = f"videos/chunk-{old_chunk:03d}/observation.images.head_camera_left/episode_{old_ep:06d}.mp4"
        pq_src = SRC / rel_pq
        mp4_src = SRC / rel_mp4
        ensure_smudged(pq_src, rel_pq)
        ensure_smudged(mp4_src, rel_mp4)
        assert pq_src.exists() and pq_src.stat().st_size > 1000, f"Missing parquet: {pq_src}"
        assert mp4_src.exists() and mp4_src.stat().st_size > 1000, f"Missing mp4: {mp4_src}"

        df = pd.read_parquet(pq_src)
        n = len(df)
        df["episode_index"] = np.full(n, new_ep, dtype=np.int64)
        df["task_index"] = np.full(n, task_idx, dtype=np.int64)
        df["index"] = np.arange(global_idx, global_idx + n, dtype=np.int64)
        df["frame_index"] = np.arange(0, n, dtype=np.int64)

        pq_dst = OUT / f"data/chunk-000/episode_{new_ep:06d}.parquet"
        mp4_dst = OUT / f"videos/chunk-000/observation.images.head_camera_left/episode_{new_ep:06d}.mp4"
        df.to_parquet(pq_dst, index=False)
        shutil.copy2(mp4_src, mp4_dst)

        episodes_lines.append(
            json.dumps(
                {
                    "episode_index": new_ep,
                    "source_episode_index": old_ep,
                    "task_id": tid,
                    "camera_downward_pitch_deg": pitch,
                    "tasks": [prompt],
                    "length": n,
                }
            )
        )
        global_idx += n
        new_ep += 1

(OUT / "meta/tasks.jsonl").write_text("\n".join(tasks_lines) + "\n")
(OUT / "meta/episodes.jsonl").write_text("\n".join(episodes_lines) + "\n")
shutil.copy2(SRC / "meta/modality.json", OUT / "meta/modality.json")

info = json.loads((SRC / "meta/info.json").read_text())
info["total_episodes"] = new_ep
info["total_frames"] = global_idx
info["total_tasks"] = len(TASKS)
info["total_videos"] = new_ep
info["total_chunks"] = 1
info["chunks_size"] = 1000
info["splits"] = {"train": f"0:{new_ep}"}
(OUT / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")

print(f"Built {OUT}: {new_ep} episodes, {global_idx} total frames.")
