"""Build 100% Zero-Planner-Token Pure Round-3 Agent-Guided Rescue Pool (no r1/r2 double-counting)."""
from __future__ import annotations

import json, pickle, re, shutil, sys
from collections import Counter
from pathlib import Path
import imageio.v2 as imageio
import numpy as np

MVP = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp')
PAT = re.compile(r'harvest_(.+)_s(\d+)_(nominal|perturbed)_p(\d+)_')
EXPECTED_LEN = {
    'Upper-Body-Manipulation/task6': 340,
    'Lower-Body-Control/task6': 320,
    'Whole-Body-Coordination/task2': 570,
    'Bimanual-Coordination/task6': 515,
    'Postural-Adaptation/task6': 530,
    'Long-Horizon-Execution/task6': 580,
}

win_labels = {}
for mf in sorted((MVP / 'r3_agent_6cat').glob('shard_*/metrics.json')):
    for r in json.loads(mf.read_text()):
        if r.get('rescued_success') and r.get('interventions'):
            key = (r['task_id'], int(r['scene_idx']), r.get('suite', 'nominal'))
            win_labels[key] = r['interventions'][-1].get('label', '')

out_pool = MVP / 'r3_agent_6cat/zero_planner_r3_only_pool'
if out_pool.exists():
    shutil.rmtree(out_pool)
out_pool.mkdir(parents=True)

best_r3 = {}
for d in sorted((MVP / 'r3_agent_6cat').glob('rescued_*')):
    for p in sorted(d.glob('harvest_*.pkl')):
        item = pickle.load(open(p, 'rb'))
        m = PAT.search(p.name)
        key = (item['task_id'], int(m.group(2)) if m else 999, m.group(3) if m else 'nominal')
        flen = len(item['rec_frames'])
        if key not in best_r3 or flen < best_r3[key][0]:
            best_r3[key] = (flen, p, item)

idx = 0
kept = Counter()
for key, (_, p, item) in sorted(best_r3.items()):
    tid = item['task_id']
    frames = item['rec_frames']
    mp4_src = Path(item['mp4_path'])
    if not mp4_src.exists() or len(frames) < 40 or len(frames) > int(1.45 * EXPECTED_LEN.get(tid, 520)):
        continue
    rdr = imageio.get_reader(str(mp4_src))
    vframes = [np.asarray(fr) for fr in rdr]
    rdr.close()
    n0 = min(len(frames), len(vframes))
    frames, vframes = frames[:n0], vframes[:n0]

    wlbl = win_labels.get(key, '')
    is_planner = ('align' in wlbl or 'stance' in wlbl) and (tid != 'Lower-Body-Control/task6')
    if is_planner:
        st_idx = [i for i, f in enumerate(frames) if f.get('is_steered', False)]
        if not st_idx:
            start_t = 0
        elif st_idx[-1] < 80 and (n0 - st_idx[-1]) >= 80:
            # Pure initial stance alignment -> slice right after initial bridge settles so 0 planner frames remain!
            start_t = st_idx[-1] + 1
        else:
            # Reject mid-episode frozen-arm planner bridges on arm-manipulation tasks!
            continue
    else:
        start_t = 0

    frames = frames[start_t:]
    vframes = vframes[start_t:]
    out_mp4 = out_pool / f'harvest_r3pure_{idx:04d}.mp4'
    out_pkl = out_pool / f'harvest_r3pure_{idx:04d}.pkl'
    if start_t == 0:
        shutil.copy2(mp4_src, out_mp4)
    else:
        imageio.mimsave(str(out_mp4), vframes, fps=50, codec='libx264', quality=8, macro_block_size=8)
    with open(out_pkl, 'wb') as pf:
        pickle.dump({'task_id': tid, 'rec_frames': frames, 'mp4_path': str(out_mp4)}, pf)
    kept[tid] += 1
    idx += 1

print('Zero-planner pure R3-only pool:', dict(kept), 'total:', sum(kept.values()))
