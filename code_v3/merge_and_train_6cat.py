"""Six-Category Dataset Merger & Differentiable Viability Critic Trainer (for both Ours & Fair RFT)."""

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

from locoman_6cat_env import SIX_CAT_SPECS
from viability_critic_6cat import train_differentiable_critic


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
    print(f'[MergeCritic6Cat] {out_npz}: {len(save_kw["imgs"])} samples, {n_pairs} continuous counterfactual pairs', flush=True)


def build_balanced_6cat_dataset(
    base_dataset_dir: Path,
    shard_dirs: list[Path],
    out_dataset_dir: Path,
    target_new_share: float = 0.34,
) -> dict[str, int]:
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
    for extra_meta in ('stats.json', 'relative_stats.json', 'episodes_stats.jsonl'):
        src_m = base_dataset_dir / 'meta' / extra_meta
        if src_m.exists() and extra_meta != 'episodes_stats.jsonl':
            shutil.copy2(src_m, out_dataset_dir / 'meta' / extra_meta)

    ep_lines = [l for l in (base_dataset_dir / 'meta/episodes.jsonl').read_text().splitlines() if l.strip()]
    info = json.loads((base_dataset_dir / 'meta/info.json').read_text())
    next_ep = int(info['total_episodes'])
    global_idx = int(info['total_frames'])

    base_ep_objs = [json.loads(l) for l in ep_lines]
    base_frames_by_task = {t: 0 for t in SIX_CAT_SPECS}
    for bep in base_ep_objs:
        if bep['task_id'] in base_frames_by_task:
            base_frames_by_task[bep['task_id']] += int(bep['length'])

    pkls: list[Path] = []
    for sd in shard_dirs:
        if sd.exists():
            pkls.extend(sorted(sd.glob('*.pkl')))

    items_by_task: dict[str, list[dict]] = {t: [] for t in SIX_CAT_SPECS}
    for pkl_p in pkls:
        with open(pkl_p, 'rb') as pf:
            item = pickle.load(pf)
        frames = item.get('rec_frames', [])
        mp4_src = Path(item['mp4_path']).resolve()
        if not frames or len(frames) < 35 or not mp4_src.exists():
            continue
        tid = item['task_id']
        if tid in items_by_task:
            items_by_task[tid].append(item)

    counts = {}
    for tid, items in items_by_task.items():
        counts[tid] = len(items)
        if not items:
            continue
        rec_raw_frames = sum(len(it['rec_frames']) for it in items)
        desired_rec_frames = int(base_frames_by_task[tid] * (target_new_share / max(0.05, 1.0 - target_new_share)))
        n_copies = int(np.clip(round(desired_rec_frames / max(1, rec_raw_frames)), 1, 6))
        print(f'[PostTrain6Cat] {tid}: {len(items)} unique rollouts ({rec_raw_frames} frames) x {n_copies} copies', flush=True)

        t_idx = int(SIX_CAT_SPECS[tid]['task_index'])
        prompt = SIX_CAT_SPECS[tid]['prompt']
        pitch = int(SIX_CAT_SPECS[tid]['pitch_deg'])
        rot_off = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        for item in items:
            frames = item['rec_frames']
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

                df = pd.DataFrame({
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
                })
                df.to_parquet(out_dataset_dir / f'data/chunk-000/episode_{ep_id:06d}.parquet', index=False)
                ep_lines.append(json.dumps({
                    'episode_index': ep_id,
                    'source_episode_index': -1,
                    'task_id': tid,
                    'camera_downward_pitch_deg': pitch,
                    'tasks': [prompt],
                    'length': n,
                }))
                next_ep += 1
                global_idx += n

    (out_dataset_dir / 'meta/episodes.jsonl').write_text('\n'.join(ep_lines) + '\n')
    info['total_episodes'] = next_ep
    info['total_frames'] = global_idx
    info['total_videos'] = next_ep
    info['total_chunks'] = 1
    info['chunks_size'] = max(5000, next_ep + 100)
    info['splits'] = {'train': f'0:{next_ep}'}
    (out_dataset_dir / 'meta/info.json').write_text(json.dumps(info, indent=2) + '\n')
    print(f'[PostTrain6Cat] Built {out_dataset_dir}: total_episodes={next_ep}, total_frames={global_idx}, counts={counts}', flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--critic-npzs', default='', help='Comma-separated critic npz files (omit for RFT-only)')
    ap.add_argument('--merged-npz', default='')
    ap.add_argument('--critic-ckpt', default='')
    ap.add_argument('--shard-dirs', required=True)
    ap.add_argument('--base-dataset-dir', default='/wuji-vefps-D/wuji-il/yijie/locoman_mvp/datasets/locoman_6cat_base')
    ap.add_argument('--out-dataset-dir', required=True)
    ap.add_argument('--target-new-share', type=float, default=0.34)
    ap.add_argument('--epochs', type=int, default=38)
    args = ap.parse_args()

    if args.critic_npzs and args.merged_npz and args.critic_ckpt:
        npzs = [Path(x.strip()) for x in args.critic_npzs.split(',') if x.strip()]
        merged_npz = Path(args.merged_npz)
        merge_npz_files(npzs, merged_npz)
        train_differentiable_critic(merged_npz, Path(args.critic_ckpt), device='cuda:0', epochs=args.epochs, batch_size=128, lr=4e-4)

    sdirs = [Path(x.strip()) for x in args.shard_dirs.split(',') if x.strip()]
    build_balanced_6cat_dataset(
        Path(args.base_dataset_dir),
        sdirs,
        Path(args.out_dataset_dir),
        target_new_share=args.target_new_share,
    )


if __name__ == '__main__':
    main()
