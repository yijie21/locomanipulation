"""Merge parallel counterfactual shards -> build post-training LeRobot v2.1 dataset + train 50 Hz ViabilityCritic V_phi."""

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

from locoman_sonic_env import TASK_SPECS
from locoman_viability_critic import train_viability_critic


def merge_npz_files(npz_paths: list[Path], out_npz: Path) -> None:
    base_keys = ["imgs", "props", "acts", "y_dyn", "y_prog"]
    pair_keys = ["pair_imgs", "pair_props", "pair_act_pos", "pair_act_neg", "pair_is_dyn"]
    merged: dict[str, list[np.ndarray]] = {k: [] for k in base_keys + pair_keys}

    for p in npz_paths:
        if not p.exists():
            continue
        d = np.load(p)
        for k in base_keys:
            if k in d and len(d[k]) > 0:
                merged[k].append(d[k])
        if "pair_imgs" in d and len(d["pair_imgs"]) > 0:
            for k in pair_keys:
                merged[k].append(d[k])

    save_kw = {k: np.concatenate(merged[k], axis=0) for k in base_keys if merged[k]}
    if merged["pair_imgs"]:
        for k in pair_keys:
            save_kw[k] = np.concatenate(merged[k], axis=0)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **save_kw)
    n_pairs = len(save_kw.get("pair_imgs", []))
    print(f"[MergeCriticNPZ] {out_npz}: {len(save_kw['imgs'])} samples, {n_pairs} counterfactual pairs", flush=True)


def build_posttrain_from_shards(
    base_dataset_dir: Path,
    shard_dirs: list[Path],
    out_dataset_dir: Path,
    upsample_factor: int = 3,
) -> int:
    if out_dataset_dir.exists():
        shutil.rmtree(out_dataset_dir)
    (out_dataset_dir / "meta").mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / "videos/chunk-000/observation.images.head_camera_left").mkdir(parents=True, exist_ok=True)

    for f in sorted((base_dataset_dir / "data/chunk-000").glob("*.parquet")):
        shutil.copy2(f, out_dataset_dir / "data/chunk-000" / f.name)
    for f in sorted((base_dataset_dir / "videos/chunk-000/observation.images.head_camera_left").glob("*.mp4")):
        dst = out_dataset_dir / "videos/chunk-000/observation.images.head_camera_left" / f.name
        dst.symlink_to(f.resolve())

    shutil.copy2(base_dataset_dir / "meta/tasks.jsonl", out_dataset_dir / "meta/tasks.jsonl")
    shutil.copy2(base_dataset_dir / "meta/modality.json", out_dataset_dir / "meta/modality.json")
    for extra_meta in ("stats.json", "relative_stats.json"):
        src_m = base_dataset_dir / "meta" / extra_meta
        if src_m.exists():
            shutil.copy2(src_m, out_dataset_dir / "meta" / extra_meta)

    ep_lines = [l for l in (base_dataset_dir / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
    info = json.loads((base_dataset_dir / "meta/info.json").read_text())
    next_ep = int(info["total_episodes"])
    global_idx = int(info["total_frames"])

    task_id_to_idx = {
        "Bimanual-Coordination/task6": 0,
        "Whole-Body-Coordination/task2": 1,
    }

    # Also balance base wbc_task2 frame count against longer bc_task6 episodes by duplicating wbc_task2 base parquets 1x
    base_ep_objs = [json.loads(l) for l in ep_lines]
    for bep in base_ep_objs:
        if bep.get("task_id") == "Whole-Body-Coordination/task2":
            src_id = int(bep["episode_index"])
            ep_id = next_ep
            df_b = pd.read_parquet(base_dataset_dir / f"data/chunk-000/episode_{src_id:06d}.parquet")
            n_b = len(df_b)
            df_b["episode_index"] = np.full(n_b, ep_id, dtype=np.int64)
            df_b["index"] = np.arange(global_idx, global_idx + n_b, dtype=np.int64)
            df_b.to_parquet(out_dataset_dir / f"data/chunk-000/episode_{ep_id:06d}.parquet", index=False)
            mp4_b_src = (base_dataset_dir / f"videos/chunk-000/observation.images.head_camera_left/episode_{src_id:06d}.mp4").resolve()
            (out_dataset_dir / f"videos/chunk-000/observation.images.head_camera_left/episode_{ep_id:06d}.mp4").symlink_to(mp4_b_src)
            new_bep = dict(bep)
            new_bep["episode_index"] = ep_id
            ep_lines.append(json.dumps(new_bep))
            next_ep += 1
            global_idx += n_b

    pkls: list[Path] = []
    for sd in shard_dirs:
        if sd.exists():
            pkls.extend(sorted(sd.glob("*.pkl")))

    unique_rescued = 0
    for pkl_p in pkls:
        with open(pkl_p, "rb") as pf:
            item = pickle.load(pf)
        frames = item["rec_frames"]
        mp4_src = Path(item["mp4_path"]).resolve()
        if not frames or len(frames) < 45 or not mp4_src.exists():
            continue
        tid = item["task_id"]
        # For delicate open-hand C-cage wbc_task2, trim the pre-C-cage bridge prefix (where hold_upper_body held +0.40 rad standing wrist roll)
        # so wbc_task2 post-training only learns from clean post-alignment C-cage cradle-and-drawer trajectories!
        trim_start = 0
        if not tid.startswith("Bimanual"):
            last_br = -1
            for fi, fr in enumerate(frames):
                if fr.get("is_bridge", False):
                    last_br = fi
            if last_br >= 0:
                trim_start = last_br + 1
            frames = frames[trim_start:]
            if len(frames) < 45:
                continue
        unique_rescued += 1
        t_idx = task_id_to_idx[tid]
        prompt = TASK_SPECS[tid]["prompt"]
        pitch = TASK_SPECS[tid]["pitch_deg"]
        n = len(frames)
        init_q = frames[0]["root_quat"]
        rot_off = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        n_copies = upsample_factor if tid.startswith("Bimanual") else max(1, upsample_factor // 2)
        for copy_i in range(n_copies):
            ep_id = next_ep
            mp4_dst = out_dataset_dir / f"videos/chunk-000/observation.images.head_camera_left/episode_{ep_id:06d}.mp4"
            if copy_i == 0:
                rdr = imageio.get_reader(str(mp4_src))
                all_vframes = [np.asarray(fr) for fr in rdr]
                rdr.close()
                if trim_start > 0:
                    all_vframes = all_vframes[trim_start : trim_start + n]
                if all_vframes[0].shape[0] != 376 or all_vframes[0].shape[1] != 672 or trim_start > 0:
                    fixed_frames = [
                        cv2.resize(fr, (672, 376), interpolation=cv2.INTER_AREA) if (fr.shape[0] != 376 or fr.shape[1] != 672) else fr
                        for fr in all_vframes
                    ]
                    imageio.mimsave(str(mp4_dst), fixed_frames, fps=50, codec="libx264", quality=8, macro_block_size=8)
                else:
                    shutil.copy2(mp4_src, mp4_dst)
            else:
                mp4_dst.symlink_to(mp4_dst.parent / f"episode_{next_ep - copy_i:06d}.mp4")

            df = pd.DataFrame(
                {
                    "observation.state": [f["state43"] for f in frames],
                    "observation.eef_state": [f["eef14"] for f in frames],
                    "observation.root_orientation": [f["root_quat"] for f in frames],
                    "observation.projected_gravity": [f["proj_grav"] for f in frames],
                    "observation.cpp_rotation_offset": [rot_off for _ in range(n)],
                    "observation.init_base_quat": [init_q for _ in range(n)],
                    "action.motion_token": [f["motion_token"] for f in frames],
                    "action.left_hand_close": [np.array([f["lhc"]], dtype=np.float32) for f in frames],
                    "action.right_hand_close": [np.array([f["rhc"]], dtype=np.float32) for f in frames],
                    "timestamp": (np.arange(n, dtype=np.float32) * 0.02),
                    "frame_index": np.arange(n, dtype=np.int64),
                    "episode_index": np.full(n, ep_id, dtype=np.int64),
                    "index": np.arange(global_idx, global_idx + n, dtype=np.int64),
                    "task_index": np.full(n, t_idx, dtype=np.int64),
                }
            )
            df.to_parquet(out_dataset_dir / f"data/chunk-000/episode_{ep_id:06d}.parquet", index=False)
            ep_lines.append(
                json.dumps(
                    {
                        "episode_index": ep_id,
                        "source_episode_index": -1,
                        "task_id": tid,
                        "camera_downward_pitch_deg": pitch,
                        "tasks": [prompt],
                        "length": n,
                    }
                )
            )
            next_ep += 1
            global_idx += n

    (out_dataset_dir / "meta/episodes.jsonl").write_text("\n".join(ep_lines) + "\n")
    info["total_episodes"] = next_ep
    info["total_frames"] = global_idx
    info["total_videos"] = next_ep
    info["splits"] = {"train": f"0:{next_ep}"}
    (out_dataset_dir / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[PostTrainDataset] Built {out_dataset_dir}: base + {unique_rescued} unique rescued x{upsample_factor} -> {next_ep} episodes ({global_idx} frames)", flush=True)
    return unique_rescued


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--critic-npzs", required=True, help="Comma-separated .npz paths")
    ap.add_argument("--merged-npz", required=True)
    ap.add_argument("--critic-ckpt", required=True)
    ap.add_argument("--shard-dirs", required=True, help="Comma-separated rescued shard directories")
    ap.add_argument("--base-dataset-dir", default="/wuji-vefps-D/wuji-il/yijie/locoman_mvp/datasets/locoman_2tasks_base")
    ap.add_argument("--out-dataset-dir", required=True)
    ap.add_argument("--upsample-factor", type=int, default=4)
    args = ap.parse_args()

    npzs = [Path(x.strip()) for x in args.critic_npzs.split(",") if x.strip()]
    merged_npz = Path(args.merged_npz)
    merge_npz_files(npzs, merged_npz)
    train_viability_critic(merged_npz, Path(args.critic_ckpt), device="cuda:0", epochs=32, batch_size=128, lr=4e-4)

    sdirs = [Path(x.strip()) for x in args.shard_dirs.split(",") if x.strip()]
    build_posttrain_from_shards(Path(args.base_dataset_dir), sdirs, Path(args.out_dataset_dir), upsample_factor=args.upsample_factor)


if __name__ == "__main__":
    main()
