"""Build Strictly On-Manifold T_perp Round-3 Agent Rescue Pool (ZERO planner_sonic trajectories on arm tasks, ZERO slicing!)."""
from __future__ import annotations

import json, pickle, re, shutil
from collections import Counter
from pathlib import Path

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
            # Keep pure on-manifold label if both v4.0 and v4.1 rescued same key
            lbl = r['interventions'][-1].get('label', '')
            if key not in win_labels or ('manifold' in lbl or 'tan' in lbl):
                win_labels[key] = lbl

out_pool = MVP / 'r3_agent_6cat/strict_onmanifold_r3_pool'
if out_pool.exists():
    shutil.rmtree(out_pool)
out_pool.mkdir(parents=True)

best_r3 = {}
for d in sorted((MVP / 'r3_agent_6cat').glob('rescued_*')):
    for p in sorted(d.glob('harvest_*.pkl')):
        item = pickle.load(open(p, 'rb'))
        m = PAT.search(p.name)
        key = (item['task_id'], int(m.group(2)) if m else 999, m.group(3) if m else 'nominal')
        wlbl = win_labels.get(key, '')
        is_pure_tan = ('manifold' in wlbl or 'tan' in wlbl or 'cbf' in wlbl)
        # Prefer pure on-manifold rescue over planner bridge if v4.1 rescued it on-manifold!
        if not is_pure_tan and item['task_id'] != 'Lower-Body-Control/task6':
            continue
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
    out_mp4 = out_pool / f'harvest_r3strict_{idx:04d}.mp4'
    out_pkl = out_pool / f'harvest_r3strict_{idx:04d}.pkl'
    shutil.copy2(mp4_src, out_mp4)
    with open(out_pkl, 'wb') as pf:
        pickle.dump({'task_id': tid, 'rec_frames': frames, 'mp4_path': str(out_mp4)}, pf)
    kept[tid] += 1
    idx += 1

print('Strictly On-Manifold R3 Agent pool:', dict(kept), 'total:', sum(kept.values()))
