"""Deduplicate & quality-gate Round-3 Agent-Guided rescued trajectories (+ clean r1/r2 replay).

1. Deduplicates (task_id, scene_idx, suite) across v4.0 and v4.1 shards on train_raw, keeping the shorter/cleaner rescue.
2. Applies trim_dead_stalls() to remove dead-stall hesitation windows from both r3_agent and r1/r2 replay trajectories
   and re-encodes matching 50fps MP4s whenever frames are trimmed.
3. Upweights fresh Round-3 Agent-Guided rescues (2x copies in clean_r3_pool) alongside cleaned r1/r2 rescues (1x).
"""
from __future__ import annotations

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


def write_clean_item(item: dict, out_dir: Path, tag: str, idx: int, apply_trim: bool = True) -> tuple[bool, int, int]:
    tid = item['task_id']
    frames = item['rec_frames']
    mp4_src = Path(item['mp4_path'])
    if not mp4_src.exists() or len(frames) < 35:
        return False, len(frames), 0

    rdr = imageio.get_reader(str(mp4_src))
    vframes = [np.asarray(fr) for fr in rdr]
    rdr.close()
    n0 = min(len(frames), len(vframes))
    frames = frames[:n0]
    vframes = vframes[:n0]

    for i in range(n0):
        frames[i]['_vfr'] = vframes[i]

    removed = 0
    if apply_trim:
        cleaned, info = trim_dead_stalls(frames, max_len_ratio=1.60, expected_demo_len=EXPECTED_LEN.get(tid, 520))
        if not info['accepted']:
            return False, n0, 0
        removed = info['removed_stall_frames']
        frames = cleaned

    out_mp4 = out_dir / f'harvest_{tag}_{idx:04d}.mp4'
    out_pkl = out_dir / f'harvest_{tag}_{idx:04d}.pkl'
    clean_v = [fr.pop('_vfr') for fr in frames]
    if removed == 0 and len(clean_v) == len(vframes):
        shutil.copy2(mp4_src, out_mp4)
    else:
        imageio.mimsave(str(out_mp4), clean_v, fps=50, codec='libx264', quality=8, macro_block_size=8)

    with open(out_pkl, 'wb') as pf:
        pickle.dump({'task_id': tid, 'rec_frames': frames, 'mp4_path': str(out_mp4)}, pf)
    return True, n0, removed


def main() -> None:
    out_pool = MVP / 'r3_agent_6cat/clean_merged_pool'
    if out_pool.exists():
        shutil.rmtree(out_pool)
    out_pool.mkdir(parents=True)

    # 1. Collect & deduplicate Round-3 Agent-Guided rescues by (task_id, scene_idx, suite)
    r3_dirs = sorted((MVP / 'r3_agent_6cat').glob('rescued_*'))
    best_r3: dict[tuple[str, int, str], tuple[int, Path, dict]] = {}
    raw_r3_total = 0
    for d in r3_dirs:
        for p in sorted(d.glob('harvest_*.pkl')):
            raw_r3_total += 1
            item = pickle.load(open(p, 'rb'))
            m = PAT.search(p.name)
            key = (item['task_id'], int(m.group(2)) if m else raw_r3_total, m.group(3) if m else 'unk')
            flen = len(item['rec_frames'])
            if key not in best_r3 or flen < best_r3[key][0]:
                best_r3[key] = (flen, p, item)

    idx = 0
    r3_kept = Counter()
    tot_raw_frames, tot_removed_frames = 0, 0
    for key, (_, p, item) in sorted(best_r3.items()):
        ok, n0, rem = write_clean_item(item, out_pool, 'r3agent', idx, apply_trim=True)
        if ok:
            r3_kept[item['task_id']] += 1
            tot_raw_frames += n0
            tot_removed_frames += rem
            # 2x priority copy in pool for fresh Round-3 Agent-Guided rescues (symlinked MP4/PKL copy)
            src_mp4 = out_pool / f'harvest_r3agent_{idx:04d}.mp4'
            src_pkl = out_pool / f'harvest_r3agent_{idx:04d}.pkl'
            idx += 1
            dup_pkl = out_pool / f'harvest_r3agent_{idx:04d}.pkl'
            shutil.copy2(src_pkl, dup_pkl)
            idx += 1

    # 2. Also include quality-gated & trimmed r1/r2 replay trajectories so multi-round memory is preserved!
    r12_kept = Counter()
    for rdir in [MVP / 'r1_6cat/shards', MVP / 'r2_6cat/shards']:
        for p in sorted(rdir.glob('**/harvest_*.pkl')):
            item = pickle.load(open(p, 'rb'))
            ok, n0, rem = write_clean_item(item, out_pool, 'r12clean', idx, apply_trim=True)
            if ok:
                r12_kept[item['task_id']] += 1
                tot_raw_frames += n0
                tot_removed_frames += rem
                idx += 1

    summary = {
        'raw_r3_files': raw_r3_total,
        'unique_clean_r3_rescues': dict(r3_kept),
        'unique_clean_r3_total': sum(r3_kept.values()),
        'clean_r12_replay_kept': dict(r12_kept),
        'clean_r12_total': sum(r12_kept.values()),
        'total_raw_frames_checked': tot_raw_frames,
        'total_dead_stall_frames_removed': tot_removed_frames,
        'removed_pct': round(100.0 * tot_removed_frames / max(1, tot_raw_frames), 2),
    }
    import json
    (MVP / 'r3_agent_6cat/clean_gate_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('=== Trajectory Quality Gate Summary ===')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
