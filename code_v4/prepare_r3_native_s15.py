"""Build 100% Native-Action-Manifold Round-3 Clean Pool (Eliminating Frozen-Arm Planner Prefix Conflict).

For Round-3 Agent-Guided rescues:
  - On-manifold T_perp rescues (is_steered length == 48, simultaneous arm+body): keep 100% of frames!
  - Gross planar Sonic11PlannerEncoder stance-bridge rescues on upper-body manipulation tasks:
    excise the frozen-arm planner prefix (up to end of initial planner bridge) so the saved episode is a
    100% native whole-body VLA trajectory starting cleanly from the Agent-aligned novel stance!
    (Keep full trajectory on Lower-Body-Control/task6 where stepping is the primary task.)
"""
from __future__ import annotations

import json
import pickle
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

MVP = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp')
sys.path.insert(0, str(MVP / 'code_v4'))
from clean_trajectory_gate import trim_dead_stalls

EXPECTED_LEN = {
    'Upper-Body-Manipulation/task6': 340,
    'Lower-Body-Control/task6': 320,
    'Whole-Body-Coordination/task2': 570,
    'Bimanual-Coordination/task6': 515,
    'Postural-Adaptation/task6': 530,
    'Long-Horizon-Execution/task6': 580,
}
PAT = re.compile(r'harvest_(.+)_s(\d+)_(nominal|perturbed)_p(\d+)_')


def load_winning_labels() -> dict[tuple[str, int, str], str]:
    labels = {}
    for mf in sorted((MVP / 'r3_agent_6cat').glob('shard_*/metrics.json')):
        for r in json.loads(mf.read_text()):
            if r.get('rescued_success') and r.get('interventions'):
                key = (r['task_id'], int(r['scene_idx']), r.get('suite', 'nominal'))
                labels[key] = r['interventions'][-1].get('label', '')
    return labels


def main() -> None:
    out_pool = MVP / 'r3_agent_6cat/native_clean_pool'
    if out_pool.exists():
        shutil.rmtree(out_pool)
    out_pool.mkdir(parents=True)

    win_labels = load_winning_labels()
    best_r3: dict[tuple[str, int, str], tuple[int, Path, dict]] = {}
    for d in sorted((MVP / 'r3_agent_6cat').glob('rescued_*')):
        for p in sorted(d.glob('harvest_*.pkl')):
            item = pickle.load(open(p, 'rb'))
            m = PAT.search(p.name)
            key = (item['task_id'], int(m.group(2)) if m else 999, m.group(3) if m else 'nominal')
            flen = len(item['rec_frames'])
            if key not in best_r3 or flen < best_r3[key][0]:
                best_r3[key] = (flen, p, item)

    idx = 0
    stats = Counter()
    sliced_bridges = 0

    for key, (_, p, item) in sorted(best_r3.items()):
        tid = item['task_id']
        frames = item['rec_frames']
        mp4_src = Path(item['mp4_path'])
        if not mp4_src.exists() or len(frames) < 40:
            continue
        rdr = imageio.get_reader(str(mp4_src))
        vframes = [np.asarray(fr) for fr in rdr]
        rdr.close()
        n0 = min(len(frames), len(vframes))
        frames = frames[:n0]
        vframes = vframes[:n0]

        wlbl = win_labels.get(key, '')
        is_planner_bridge = ('align' in wlbl or 'stance' in wlbl) and (tid != 'Lower-Body-Control/task6')
        start_t = 0
        if is_planner_bridge:
            steered_idxs = [i for i, f in enumerate(frames) if f.get('is_steered', False)]
            if steered_idxs and steered_idxs[-1] < n0 - 65 and steered_idxs[0] <= 25:
                start_t = steered_idxs[-1] + 1
                sliced_bridges += 1

        frames = frames[start_t:]
        vframes = vframes[start_t:]
        for i in range(len(frames)):
            frames[i]['_vfr'] = vframes[i]

        cleaned, info = trim_dead_stalls(frames, max_len_ratio=1.55, expected_demo_len=EXPECTED_LEN.get(tid, 520))
        if not info['accepted'] or len(cleaned) < 45:
            continue

        clean_v = [fr.pop('_vfr') for fr in cleaned]
        out_mp4 = out_pool / f'harvest_r3native_{idx:04d}.mp4'
        out_pkl = out_pool / f'harvest_r3native_{idx:04d}.pkl'
        if start_t == 0 and info['removed_stall_frames'] == 0:
            shutil.copy2(mp4_src, out_mp4)
        else:
            imageio.mimsave(str(out_mp4), clean_v, fps=50, codec='libx264', quality=8, macro_block_size=8)
        with open(out_pkl, 'wb') as pf:
            pickle.dump({'task_id': tid, 'rec_frames': cleaned, 'mp4_path': str(out_mp4)}, pf)
        stats[tid] += 1
        idx += 1
        # 2x weight for fresh Round-3 Agent-Guided native trajectories vs r1/r2
        shutil.copy2(out_pkl, out_pool / f'harvest_r3native_{idx:04d}.pkl')
        idx += 1

    # Include quality-gated r1/r2 native manifold rescues (1x)
    r12_stats = Counter()
    for rdir in [MVP / 'r1_6cat/shards', MVP / 'r2_6cat/shards']:
        for p in sorted(rdir.glob('**/harvest_*.pkl')):
            item = pickle.load(open(p, 'rb'))
            tid = item['task_id']
            frames = item['rec_frames']
            mp4_src = Path(item['mp4_path'])
            if not mp4_src.exists() or len(frames) > int(1.50 * EXPECTED_LEN.get(tid, 520)):
                continue
            out_pkl = out_pool / f'harvest_r12native_{idx:04d}.pkl'
            with open(out_pkl, 'wb') as pf:
                pickle.dump({'task_id': tid, 'rec_frames': frames, 'mp4_path': str(mp4_src)}, pf)
            r12_stats[tid] += 1
            idx += 1

    print(f'Built native_clean_pool: unique_r3={dict(stats)} (sliced_planner_prefixes={sliced_bridges}), r12_kept={dict(r12_stats)}')


if __name__ == '__main__':
    main()
