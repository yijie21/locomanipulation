import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path('/ml-platform-auto-created-required-2111674479-cn-shanghai/yijie/datasets/LocoMan/LocoMan_full')
SRC = REPO / 'data/sonic_six_mujoco_left'
OUT = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp/datasets/locoman_6cat_base')

SIX_CAT_TASKS = [
    (0, 'Upper-Body-Manipulation/task6', 'Pick up the candle from the cabinet top, then put it in the trash bin.', 40),
    (1, 'Lower-Body-Control/task6',      'Step on the pedal to open the trash bin lid.', 50),
    (2, 'Whole-Body-Coordination/task2', 'Pick up the hourglass from the workbench, then put it in the bottom drawer.', 50),
    (3, 'Bimanual-Coordination/task6',   'Pick up the box from the floor, then put it on the table.', 40),
    (4, 'Postural-Adaptation/task6',     'Pick up the watering can from the floor, then put it on the table.', 40),
    (5, 'Long-Horizon-Execution/task6',  'Open the top drawer, then put the can inside.', 40),
]

def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / 'meta').mkdir(parents=True, exist_ok=True)
    (OUT / 'data/chunk-000').mkdir(parents=True, exist_ok=True)
    (OUT / 'videos/chunk-000/observation.images.head_camera_left').mkdir(parents=True, exist_ok=True)

    src_tasks = json.loads((SRC / 'meta/source_tasks.json').read_text())['episodes']
    by_task = defaultdict(list)
    for item in src_tasks:
        by_task[item['task_id']].append(int(item['episode_index']))

    tasks_lines = []
    episodes_lines = []
    counts = Counter()
    new_ep = 0
    global_idx = 0

    for task_idx, tid, prompt, pitch in SIX_CAT_TASKS:
        tasks_lines.append(json.dumps({'task_index': task_idx, 'task': prompt}))
        ep_indices = sorted(by_task[tid])
        assert len(ep_indices) > 0, f'No episodes found for {tid}'
        for old_ep in ep_indices:
            old_chunk = old_ep // 1000
            pq_src = SRC / f'data/chunk-{old_chunk:03d}/episode_{old_ep:06d}.parquet'
            mp4_src = SRC / f'videos/chunk-{old_chunk:03d}/observation.images.head_camera_left/episode_{old_ep:06d}.mp4'
            assert pq_src.exists() and pq_src.stat().st_size > 1000, f'Missing {pq_src}'
            assert mp4_src.exists() and mp4_src.stat().st_size > 1000, f'Missing {mp4_src}'

            df = pd.read_parquet(pq_src)
            n = len(df)
            df['episode_index'] = np.full(n, new_ep, dtype=np.int64)
            df['task_index'] = np.full(n, task_idx, dtype=np.int64)
            df['index'] = np.arange(global_idx, global_idx + n, dtype=np.int64)
            df['frame_index'] = np.arange(0, n, dtype=np.int64)

            pq_dst = OUT / f'data/chunk-000/episode_{new_ep:06d}.parquet'
            mp4_dst = OUT / f'videos/chunk-000/observation.images.head_camera_left/episode_{new_ep:06d}.mp4'
            df.to_parquet(pq_dst, index=False)
            shutil.copy2(mp4_src, mp4_dst)

            episodes_lines.append(
                json.dumps({
                    'episode_index': new_ep,
                    'source_episode_index': old_ep,
                    'task_id': tid,
                    'camera_downward_pitch_deg': pitch,
                    'tasks': [prompt],
                    'length': n,
                })
            )
            counts[tid] += 1
            global_idx += n
            new_ep += 1

    (OUT / 'meta/tasks.jsonl').write_text('\n'.join(tasks_lines) + '\n')
    (OUT / 'meta/episodes.jsonl').write_text('\n'.join(episodes_lines) + '\n')
    shutil.copy2(SRC / 'meta/modality.json', OUT / 'meta/modality.json')

    info = json.loads((SRC / 'meta/info.json').read_text())
    info['total_episodes'] = new_ep
    info['total_frames'] = global_idx
    info['total_tasks'] = len(SIX_CAT_TASKS)
    info['total_videos'] = new_ep
    info['total_chunks'] = 1
    info['chunks_size'] = 2000
    info['splits'] = {'train': f'0:{new_ep}'}
    (OUT / 'meta/info.json').write_text(json.dumps(info, indent=2) + '\n')
    print(f'[Build6Cat] Built {OUT}: total_episodes={new_ep}, total_frames={global_idx}, counts={dict(counts)}', flush=True)

if __name__ == '__main__':
    main()
