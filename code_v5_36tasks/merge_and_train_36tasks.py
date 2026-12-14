"""36-Task Agent-Guided Critic Training, Priority-Weighted Clean Dataset Builder, & WiSE-FT Proximal Merger."""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
sys.path.insert(0, str(MVP / "code_v5_36tasks"))
sys.path.insert(0, str(MVP / "code_v4"))
sys.path.insert(0, str(MVP / "code_v3"))
sys.path.insert(0, str(MVP / "code_v2"))
sys.path.insert(0, str(MVP / "code"))

from merge_and_train_6cat import merge_npz_files
from viability_critic_36tasks import train_differentiable_critic_36


def build_agent_weighted_36task_dataset(
    base_dataset_dir: Path,
    shard_dirs: list[Path],
    out_dataset_dir: Path,
    plan_json: Path,
    task_index_map_json: Path = MVP / "code_v5_36tasks/task_index_map_36tasks.json",
    target_new_share: float = 0.16,
) -> dict[str, int]:
    if out_dataset_dir.exists():
        shutil.rmtree(out_dataset_dir)
    (out_dataset_dir / "meta").mkdir(parents=True)
    (out_dataset_dir / "data").mkdir(parents=True)
    (out_dataset_dir / "videos").mkdir(parents=True)

    for fn in ("modality.json", "stats.json", "tasks.jsonl"):
        src = base_dataset_dir / "meta" / fn
        if src.exists():
            shutil.copy2(src, out_dataset_dir / "meta" / fn)

    info = json.loads((base_dataset_dir / "meta/info.json").read_text())
    chunks_size = int(info.get("chunks_size", 1000))
    ep_lines = [x for x in (base_dataset_dir / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
    base_eps = [json.loads(x) for x in ep_lines]
    base_counts = Counter(e["task_id"] for e in base_eps)
    n_base = len(ep_lines)
    last_base_chunk = (n_base - 1) // chunks_size

    # Directory-symlink full base chunks 0 .. last_base_chunk-1
    for ch in range(last_base_chunk):
        (out_dataset_dir / f"data/chunk-{ch:03d}").symlink_to(base_dataset_dir / f"data/chunk-{ch:03d}")
        (out_dataset_dir / f"videos/chunk-{ch:03d}").symlink_to(base_dataset_dir / f"videos/chunk-{ch:03d}")

    # File-symlink partial last base chunk so new rescued episodes append seamlessly
    (out_dataset_dir / f"data/chunk-{last_base_chunk:03d}").mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / f"videos/chunk-{last_base_chunk:03d}/observation.images.head_camera_left").mkdir(parents=True, exist_ok=True)
    for pq_src in sorted((base_dataset_dir / f"data/chunk-{last_base_chunk:03d}").glob("episode_*.parquet")):
        (out_dataset_dir / f"data/chunk-{last_base_chunk:03d}" / pq_src.name).symlink_to(pq_src)
    for mp4_src in sorted((base_dataset_dir / f"videos/chunk-{last_base_chunk:03d}/observation.images.head_camera_left").glob("episode_*.mp4")):
        (out_dataset_dir / f"videos/chunk-{last_base_chunk:03d}/observation.images.head_camera_left" / mp4_src.name).symlink_to(mp4_src)

    next_ep = n_base
    last_pq = pq.read_table(base_dataset_dir / f"data/chunk-{last_base_chunk:03d}/episode_{n_base - 1:06d}.parquet", columns=["index"])
    global_idx = int(last_pq["index"][-1].as_py()) + 1

    tmap = json.loads(task_index_map_json.read_text())
    all_36_tasks = sorted(tmap.keys())
    plan = json.loads(plan_json.read_text()) if (plan_json and plan_json.exists()) else {"tasks": {}}

    # Deduplicate by (task_id, scene_idx, suite, round_tag) or keep shortest clean rescued trajectory per (task_id, scene_key)
    pkls_by_task: dict[str, list[Path]] = defaultdict(list)
    for sdir in shard_dirs:
        if not sdir.exists():
            continue
        for pkl_p in sorted(sdir.glob("harvest_*.pkl")):
            try:
                with open(pkl_p, "rb") as pf:
                    item = pickle.load(pf)
            except Exception:
                continue
            mp4_p = Path(item.get("mp4_path", ""))
            if mp4_p.exists() and len(item.get("rec_frames", [])) >= 35:
                pkls_by_task[item["task_id"]].append(pkl_p)

    counts = {tid: 0 for tid in all_36_tasks}
    rot_off = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for tid in all_36_tasks:
        t_pkls = pkls_by_task.get(tid, [])
        counts[tid] = len(t_pkls)
        if not t_pkls:
            continue
        boost = float(plan.get("tasks", {}).get(tid, {}).get("replay_boost", 1.0))
        base_n = max(45, int(base_counts.get(tid, 110)))
        eff_share = min(0.30, max(0.08, target_new_share * boost))
        target_copies_total = int(round((eff_share / max(1e-3, 1.0 - eff_share)) * base_n))
        n_copies = max(1, min(4, int(round(target_copies_total / max(1, len(t_pkls))))))

        t_meta = tmap[tid]
        native_t_idx = int(t_meta["task_index"])  # 0..34 matching meta/tasks.jsonl!
        prompt = str(t_meta["prompt"])
        pitch = int(t_meta["pitch_deg"])

        for pkl_p in t_pkls:
            with open(pkl_p, "rb") as pf:
                item = pickle.load(pf)
            frames = item["rec_frames"]
            mp4_src = Path(item["mp4_path"])
            n = len(frames)
            init_q = frames[0]["root_quat"]
            first_mp4_path: Path | None = None

            for copy_i in range(n_copies):
                ep_id = next_ep
                ch = ep_id // chunks_size
                pq_dir = out_dataset_dir / f"data/chunk-{ch:03d}"
                vid_dir = out_dataset_dir / f"videos/chunk-{ch:03d}/observation.images.head_camera_left"
                pq_dir.mkdir(parents=True, exist_ok=True)
                vid_dir.mkdir(parents=True, exist_ok=True)

                mp4_dst = vid_dir / f"episode_{ep_id:06d}.mp4"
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
                        imageio.mimsave(str(mp4_dst), fixed, fps=50, codec="libx264", quality=8, macro_block_size=8)
                    else:
                        shutil.copy2(mp4_src, mp4_dst)
                    first_mp4_path = mp4_dst
                else:
                    assert first_mp4_path is not None
                    mp4_dst.symlink_to(first_mp4_path)

                df = pd.DataFrame({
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
                    "task_index": np.full(n, native_t_idx, dtype=np.int64),
                })
                df.to_parquet(pq_dir / f"episode_{ep_id:06d}.parquet", index=False)
                ep_lines.append(json.dumps({
                    "episode_index": ep_id,
                    "source_episode_index": -1,
                    "category": tid.split("/")[0],
                    "task_id": tid,
                    "camera_downward_pitch_deg": pitch,
                    "tasks": [prompt],
                    "length": n,
                }))
                next_ep += 1
                global_idx += n

    (out_dataset_dir / "meta/episodes.jsonl").write_text("\n".join(ep_lines) + "\n")
    info["total_episodes"] = next_ep
    info["total_frames"] = global_idx
    info["total_videos"] = next_ep
    info["total_chunks"] = (next_ep - 1) // chunks_size + 1
    info["chunks_size"] = chunks_size
    info["splits"] = {"train": f"0:{next_ep}"}
    (out_dataset_dir / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    tot_resc = sum(counts.values())
    active_t = sum(1 for v in counts.values() if v > 0)
    print(f"[PostTrain36] Built {out_dataset_dir}: total_episodes={next_ep}, total_frames={global_idx}, raw_rescued={tot_resc} across {active_t}/36 tasks", flush=True)
    return counts


def build_wise_ft_proximal_ckpt(anchor_ckpt: Path, tuned_ckpt: Path, out_ckpt: Path, alpha: float = 0.45) -> None:
    if out_ckpt.exists():
        shutil.rmtree(out_ckpt)
    shutil.copytree(tuned_ckpt, out_ckpt)
    proc_sub = out_ckpt / "processor"
    if proc_sub.exists():
        for item in proc_sub.iterdir():
            dst = out_ckpt / item.name
            if not dst.exists():
                if item.is_dir():
                    shutil.copytree(item, dst)
                else:
                    shutil.copy2(item, dst)

    for sf_tuned in sorted(out_ckpt.glob("model*.safetensors")):
        sf_anc = anchor_ckpt / sf_tuned.name
        assert sf_anc.exists(), f"Missing anchor shard {sf_anc}"
        w_t = load_file(str(sf_tuned))
        w_a = load_file(str(sf_anc))
        merged = {}
        for k, vt in w_t.items():
            if k in w_a and vt.is_floating_point():
                va = w_a[k].to(dtype=torch.float32)
                vf = ((1.0 - alpha) * va + alpha * vt.to(dtype=torch.float32)).to(dtype=vt.dtype)
                merged[k] = vf
            else:
                merged[k] = vt
        save_file(merged, str(sf_tuned))
    print(f"[WiSE-FT-36] Built {out_ckpt} (alpha={alpha:.2f} * {tuned_ckpt.name} + {1-alpha:.2f} * {anchor_ckpt.name})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep_dataset_and_critic", "prox_merge"], default="prep_dataset_and_critic")
    ap.add_argument("--critic-npzs", default="")
    ap.add_argument("--merged-npz", default="")
    ap.add_argument("--critic-ckpt", default="")
    ap.add_argument("--shard-dirs", default="")
    ap.add_argument("--base-dataset-dir", default=str(MVP / "datasets/locoman_36tasks_base"))
    ap.add_argument("--out-dataset-dir", default="")
    ap.add_argument("--plan-json", default="")
    ap.add_argument("--target-new-share", type=float, default=0.16)
    ap.add_argument("--epochs", type=int, default=42)
    ap.add_argument("--anchor-ckpt", default="")
    ap.add_argument("--tuned-ckpt", default="")
    ap.add_argument("--out-ckpt", default="")
    ap.add_argument("--alpha", type=float, default=0.45)
    args = ap.parse_args()

    if args.mode == "prox_merge":
        build_wise_ft_proximal_ckpt(Path(args.anchor_ckpt), Path(args.tuned_ckpt), Path(args.out_ckpt), alpha=args.alpha)
        return

    if args.critic_npzs and args.merged_npz and args.critic_ckpt:
        npzs = [Path(x.strip()) for x in args.critic_npzs.split(",") if x.strip() and Path(x.strip()).exists()]
        merged_npz = Path(args.merged_npz)
        merge_npz_files(npzs, merged_npz)
        train_differentiable_critic_36(merged_npz, Path(args.critic_ckpt), device="cuda:0", epochs=args.epochs, batch_size=256, lr=4e-4)

    if args.shard_dirs and args.out_dataset_dir:
        sdirs = [Path(x.strip()) for x in args.shard_dirs.split(",") if x.strip()]
        p_json = Path(args.plan_json) if args.plan_json else MVP / "code_v5_36tasks/nonexistent.json"
        build_agent_weighted_36task_dataset(
            Path(args.base_dataset_dir),
            sdirs,
            Path(args.out_dataset_dir),
            p_json,
            target_new_share=args.target_new_share,
        )


if __name__ == "__main__":
    main()
