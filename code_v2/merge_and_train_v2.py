"""Merge Script-Free Continuous Manifold Shards -> Train Differentiable V_phi^(k) & Build Balanced Post-Training Dataset."""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd

from differentiable_viability_critic import train_differentiable_critic
from locoman_sonic_env import TASK_SPECS


def merge_npz_files(npz_paths: list[Path], out_npz: Path) -> None:
    base_keys = ['imgs', 'props', 'acts', 'y_dyn', 'y_prog']
    pair_keys = ['pair_imgs', 'pair_props', 'pair_act_pos', 'pair_act_neg', 'pair_is_dyn']
    merged: dict[str, list[np.ndarray]] = {k: [] for k in base_keys + pair_keys}

    for p in npz_paths:
        if not p.exists():
            continue
        d = np.load(p)
        for k in base_keys:
            if k in d and len(d[k]) > 0:
                merged[k].append(d[k])
        if 'pair_imgs' in d and len(d['pair_imgs']) > 0:
            for k in pair_keys:
                merged[k].append(d[k])

    save_kw = {k: np.concatenate(merged[k], axis=0) for k in base_keys if merged[k]}
    if merged['pair_imgs']:
        for k in pair_keys:
            save_kw[k] = np.concatenate(merged[k], axis=0)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **save_kw)
    n_pairs = len(save_kw.get('pair_imgs', []))
    print(f'[MergeCriticV2] {out_npz}: {len(save_kw["imgs"])} samples, {n_pairs} continuous counterfactual pairs', flush=True)


def build_balanced_manifold_dataset(
    base_dataset_dir: Path,
    shard_dirs: list[Path],
    out_dataset_dir: Path,
    target_rescued_share: float = 0.34,
) -> dict[str, int]:
    """Build frame-balanced 2-task LeRobot v2.1 dataset preserving FULL untrimmed continuous manifold recoveries."""
    if out_dataset_dir.exists():
        shutil.rmtree(out_dataset_dir)
    (out_dataset_dir / 'meta').mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / 'data/chunk-000').mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / 'videos/chunk-000/observation.images.head_camera_left').mkdir(parents=True, exist_ok=True)

    for f in sorted((base_dataset_dir / 'data/chunk-000').glob('*.parquet')):
        shutil.copy2(f, out_dataset_dir / 'data/chunk-000' / f.name)
    for f in sorted((base_dataset_dir / 'videos/chunk-000/observation.images.head_camera_left').glob('*.mp4')):
        dst = out_dataset_dir / 'videos/chunk-000/observation.images.head_camera_left' / f.name
        dst.symlink_to(f.resolve())

    shutil.copy2(base_dataset_dir / 'meta/tasks.jsonl', out_dataset_dir / 'meta/tasks.jsonl')
    shutil.copy2(base_dataset_dir / 'meta/modality.json', out_dataset_dir / 'meta/modality.json')
    for extra_meta in ('stats.json', 'relative_stats.json'):
        src_m = base_dataset_dir / 'meta' / extra_meta
        if src_m.exists():
            shutil.copy2(src_m, out_dataset_dir / 'meta' / extra_meta)

    ep_lines = [l for l in (base_dataset_dir / 'meta/episodes.jsonl').read_text().splitlines() if l.strip()]
    info = json.loads((base_dataset_dir / 'meta/info.json').read_text())
    next_ep = int(info['total_episodes'])
    global_idx = int(info['total_frames'])

    task_id_to_idx = {
        'Bimanual-Coordination/task6': 0,
        'Whole-Body-Coordination/task2': 1,
    }

    # Count base frames per task so we balance wbc_task2 (shorter 13s demos) vs bc_task6 (longer 18s demos) 1:1!
    base_ep_objs = [json.loads(l) for l in ep_lines]
    base_frames_by_task = {t: 0 for t in task_id_to_idx}
    for bep in base_ep_objs:
        base_frames_by_task[bep['task_id']] += int(bep['length'])

    # Duplicate shorter wbc_task2 base episodes once so base frame budget is ~1:1 across tasks
    if base_frames_by_task['Whole-Body-Coordination/task2'] < 0.72 * base_frames_by_task['Bimanual-Coordination/task6']:
        for bep in base_ep_objs:
            if bep.get('task_id') == 'Whole-Body-Coordination/task2':
                src_id = int(bep['episode_index'])
                ep_id = next_ep
                df_b = pd.read_parquet(base_dataset_dir / f'data/chunk-000/episode_{src_id:06d}.parquet')
                n_b = len(df_b)
                df_b['episode_index'] = np.full(n_b, ep_id, dtype=np.int64)
                df_b['index'] = np.arange(global_idx, global_idx + n_b, dtype=np.int64)
                df_b.to_parquet(out_dataset_dir / f'data/chunk-000/episode_{ep_id:06d}.parquet', index=False)
                mp4_b_src = (base_dataset_dir / f'videos/chunk-000/observation.images.head_camera_left/episode_{src_id:06d}.mp4').resolve()
                (out_dataset_dir / f'videos/chunk-000/observation.images.head_camera_left/episode_{ep_id:06d}.mp4').symlink_to(mp4_b_src)
                new_bep = dict(bep)
                new_bep['episode_index'] = ep_id
                ep_lines.append(json.dumps(new_bep))
                next_ep += 1
                global_idx += n_b
                base_frames_by_task['Whole-Body-Coordination/task2'] += n_b

    pkls: list[Path] = []
    for sd in shard_dirs:
        if sd.exists():
            pkls.extend(sorted(sd.glob('*.pkl')))

    items_by_task: dict[str, list[dict]] = {t: [] for t in task_id_to_idx}
    for pkl_p in pkls:
        with open(pkl_p, 'rb') as pf:
            item = pickle.load(pf)
        frames = item.get('rec_frames', [])
        mp4_src = Path(item['mp4_path']).resolve()
        if not frames or len(frames) < 45 or not mp4_src.exists():
            continue
        items_by_task[item['task_id']].append(item)

    counts = {}
    for tid, items in items_by_task.items():
        counts[tid] = len(items)
        if not items:
            continue
        rec_raw_frames = sum(len(it['rec_frames']) for it in items)
        # Compute per-task upsampling so rescued continuous trajectories account for ~target_rescued_share of each task's frames
        desired_rec_frames = int(base_frames_by_task[tid] * (target_rescued_share / max(0.05, 1.0 - target_rescued_share)))
        n_copies = int(np.clip(round(desired_rec_frames / max(1, rec_raw_frames)), 1, 6))
        print(f'[PostTrainV2] {tid}: {len(items)} unique continuous rescues ({rec_raw_frames} frames) x {n_copies} copies', flush=True)

        t_idx = task_id_to_idx[tid]
        prompt = TASK_SPECS[tid]['prompt']
        pitch = TASK_SPECS[tid]['pitch_deg']
        rot_off = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        for item in items:
            frames = item['rec_frames']  # UNTRIMMED! Full continuous on-manifold stance-adjustment + manipulation!
            mp4_src = Path(item['mp4_path']).resolve()
            n = len(frames)
            init_q = frames[0]['root_quat']
            first_ep_id = next_ep

            for copy_i in range(n_copies):
                ep_id = next_ep
                mp4_dst = out_dataset_dir / f'videos/chunk-000/observation.images.head_camera_left/episode_{ep_id:06d}.mp4'
                if copy_i == 0:
                    rdr = imageio.get_reader(str(mp4_src))
                    vframes = [np.asarray(fr) for fr in rdr]
                    rdr.close()
                    if len(vframes) != n or vframes[0].shape[0] != 376 or vframes[0].shape[1] != 672:
                        vframes = vframes[:n]
                        while len(vframes) < n:
                            vframes.append(vframes[-1])
                        fixed = [
                            cv2.resize(fr, (672, 376), interpolation=cv2.INTER_AREA)
                            if (fr.shape[0] != 376 or fr.shape[1] != 672)
                            else fr
                            for fr in vframes
                        ]
                        imageio.mimsave(str(mp4_dst), fixed, fps=50, codec='libx264', quality=8, macro_block_size=8)
                    else:
                        shutil.copy2(mp4_src, mp4_dst)
                else:
                    mp4_dst.symlink_to(mp4_dst.parent / f'episode_{first_ep_id:06d}.mp4')

                df = pd.DataFrame(
                    {
                        'observation.state': [f['state43'] for f in frames],
                        'observation.eef_state': [f['eef14'] for f in frames],
                        'observation.root_orientation': [f['root_quat'] for f in frames],
                        'observation.projected_gravity': [f['proj_grav'] for f in frames],
                        'observation.cpp_rotation_offset': [rot_off for _ in range(n)],
                        'observation.init_base_quat': [init_q for _ in range(n)],
                        'action.motion_token': [f['motion_token'] for f in frames],
                        'action.left_hand_close': [np.array([f['lhc']], dtype=np.float32) for f in frames],
                        'action.right_hand_close': [np.array([f['rhc']], dtype=np.float32) for f in frames],
                        'timestamp': (np.arange(n, dtype=np.float32) * 0.02),
                        'frame_index': np.arange(n, dtype=np.int64),
                        'episode_index': np.full(n, ep_id, dtype=np.int64),
                        'index': np.arange(global_idx, global_idx + n, dtype=np.int64),
                        'task_index': np.full(n, t_idx, dtype=np.int64),
                    }
                )
                df.to_parquet(out_dataset_dir / f'data/chunk-000/episode_{ep_id:06d}.parquet', index=False)
                ep_lines.append(
                    json.dumps(
                        {
                            'episode_index': ep_id,
                            'source_episode_index': -1,
                            'task_id': tid,
                            'camera_downward_pitch_deg': pitch,
                            'tasks': [prompt],
                            'length': n,
                        }
                    )
                )
                next_ep += 1
                global_idx += n

    (out_dataset_dir / 'meta/episodes.jsonl').write_text('\n'.join(ep_lines) + '\n')
    info['total_episodes'] = next_ep
    info['total_frames'] = global_idx
    info['total_videos'] = next_ep
    info['splits'] = {'train': f'0:{next_ep}'}
    (out_dataset_dir / 'meta/info.json').write_text(json.dumps(info, indent=2) + '\n')
    print(f'[PostTrainV2] Built {out_dataset_dir}: total_episodes={next_ep}, total_frames={global_idx}, counts={counts}', flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--critic-npzs', required=True)
    ap.add_argument('--merged-npz', required=True)
    ap.add_argument('--critic-ckpt', required=True)
    ap.add_argument('--shard-dirs', required=True)
    ap.add_argument('--base-dataset-dir', default='/wuji-vefps-D/wuji-il/yijie/locoman_mvp/datasets/locoman_2tasks_base')
    ap.add_argument('--out-dataset-dir', required=True)
    ap.add_argument('--target-rescued-share', type=float, default=0.34)
    ap.add_argument('--epochs', type=int, default=36)
    args = ap.parse_args()

    npzs = [Path(x.strip()) for x in args.critic_npzs.split(',') if x.strip()]
    merged_npz = Path(args.merged_npz)
    merge_npz_files(npzs, merged_npz)
    train_differentiable_critic(merged_npz, Path(args.critic_ckpt), device='cuda:0', epochs=args.epochs, batch_size=128, lr=4e-4)

    sdirs = [Path(x.strip()) for x in args.shard_dirs.split(',') if x.strip()]
    build_balanced_manifold_dataset(
        Path(args.base_dataset_dir),
        sdirs,
        Path(args.out_dataset_dir),
        target_rescued_share=args.target_rescued_share,
    )


if __name__ == '__main__':
    main()
