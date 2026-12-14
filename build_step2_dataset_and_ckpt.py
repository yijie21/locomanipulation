"""Build balanced 50/50 Rescued + 36-Task Anchor LeRobot v2 Dataset for Step 2 70k Fine-Tuning,
and prepare fine-tuned (plus optional WiSE-FT proximal) runtime checkpoints for Official Gr00tPolicy eval.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file, save_file

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
REF_DIR = MVP / "evals_v5_36tasks/e1e_70000_20261212"
sys.path.insert(0, str(REF_DIR / "official"))
sys.path.insert(0, str(REF_DIR))


def build_step2_mixed_dataset(
    base_dataset_dir: Path,
    harvest_root: Path,
    out_dataset_dir: Path,
    task_index_map_json: Path = MVP / "code_v5_36tasks/task_index_map_36tasks.json",
    anchors_per_task: int = 8,
    target_anchors_per_task: int = 40,
    target_copies_per_rescued_task: int = 18,
    strict_zero_planner: bool = True,
) -> dict[str, int]:
    if out_dataset_dir.exists():
        shutil.rmtree(out_dataset_dir)
    (out_dataset_dir / "meta").mkdir(parents=True)
    (out_dataset_dir / "data/chunk-000").mkdir(parents=True)
    (out_dataset_dir / "videos/chunk-000/observation.images.head_camera_left").mkdir(parents=True)

    for fn in ("modality.json", "stats.json", "tasks.jsonl"):
        src = base_dataset_dir / "meta" / fn
        if src.exists():
            shutil.copy2(src, out_dataset_dir / "meta" / fn)

    info = json.loads((base_dataset_dir / "meta/info.json").read_text())
    chunks_size = 1000
    base_ep_lines = [x for x in (base_dataset_dir / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
    base_eps_by_task: dict[str, list[dict]] = defaultdict(list)
    for ln in base_ep_lines:
        e = json.loads(ln)
        base_eps_by_task[e["task_id"]].append(e)

    tmap = json.loads(task_index_map_json.read_text())
    all_36_tasks = sorted(tmap.keys())

    next_ep = 0
    global_idx = 0
    out_ep_lines: list[str] = []

    # First scan rescued tasks so target tasks receive richer nominal anchors (preventing ID nominal forgetting!)
    best_by_key: dict[tuple[str, int, str], tuple[int, Path, dict]] = {}
    for pkl_p in sorted(harvest_root.glob("harvest_*/rescued/harvest_step2_*.pkl")):
        try:
            with open(pkl_p, "rb") as pf:
                item = pickle.load(pf)
        except Exception:
            continue
        mp4_p = Path(item.get("mp4_path", ""))
        frames = item.get("rec_frames", [])
        if not mp4_p.exists() or len(frames) < 45:
            continue
        key = (str(item["task_id"]), int(item["scene_idx"]), str(item["suite"]))
        if key not in best_by_key or len(frames) < best_by_key[key][0]:
            best_by_key[key] = (len(frames), pkl_p, item)

    target_task_set = {tid for (tid, _, _) in best_by_key.keys()}

    # 1. Add evenly spaced official anchor episodes across ALL 36 tasks (richer nominal anchors on target tasks!)
    for tid in all_36_tasks:
        cands = base_eps_by_task.get(tid, [])
        if not cands:
            continue
        n_want = target_anchors_per_task if tid in target_task_set else anchors_per_task
        idxs = np.linspace(0, len(cands) - 1, min(n_want, len(cands)), dtype=int)
        seen_src: set[int] = set()
        for ii in idxs:
            src_e = cands[int(ii)]
            src_id = int(src_e["episode_index"])
            if src_id in seen_src:
                continue
            seen_src.add(src_id)
            src_ch = src_id // int(info.get("chunks_size", 1000))
            src_pq = base_dataset_dir / f"data/chunk-{src_ch:03d}/episode_{src_id:06d}.parquet"
            src_vid = base_dataset_dir / f"videos/chunk-{src_ch:03d}/observation.images.head_camera_left/episode_{src_id:06d}.mp4"
            if not src_pq.exists() or not src_vid.exists():
                continue

            ep_id = next_ep
            dst_ch = ep_id // chunks_size
            pq_dir = out_dataset_dir / f"data/chunk-{dst_ch:03d}"
            vid_dir = out_dataset_dir / f"videos/chunk-{dst_ch:03d}/observation.images.head_camera_left"
            pq_dir.mkdir(parents=True, exist_ok=True)
            vid_dir.mkdir(parents=True, exist_ok=True)

            df = pq.read_table(src_pq).to_pandas()
            n = len(df)
            df["episode_index"] = np.full(n, ep_id, dtype=np.int64)
            df["frame_index"] = np.arange(n, dtype=np.int64)
            df["index"] = np.arange(global_idx, global_idx + n, dtype=np.int64)
            df.to_parquet(pq_dir / f"episode_{ep_id:06d}.parquet", index=False)
            (vid_dir / f"episode_{ep_id:06d}.mp4").symlink_to(src_vid)

            meta_e = dict(src_e)
            meta_e["episode_index"] = ep_id
            meta_e["source_episode_index"] = src_id
            meta_e["length"] = n
            out_ep_lines.append(json.dumps(meta_e, ensure_ascii=False))
            next_ep += 1
            global_idx += n

    n_anchors = next_ep

    # 2. Filter/slice rescued trajectories (strict zero-planner on-manifold gate!)
    rescued_by_task: dict[str, list[tuple[dict, int]]] = defaultdict(list)
    for (tid, _, _), (_, _, item) in sorted(best_by_key.items()):
        wlbl = str(item.get("win_label", ""))
        frames = item["rec_frames"]
        start_t = 0
        if strict_zero_planner and ("step_align" in wlbl or "walk_push" in wlbl or "alt_planar" in wlbl):
            st_idx = [i for i, f in enumerate(frames) if f.get("is_steered", False)]
            if not st_idx:
                start_t = 0
            elif st_idx[-1] < 55 and (len(frames) - st_idx[-1]) >= 60:
                start_t = st_idx[-1] + 1  # slice initial frozen-arm walk prefix so 0 planner tokens enter DiT!
            else:
                continue  # reject mid-episode frozen-arm planner bridge!
        rescued_by_task[tid].append((item, start_t))

    rot_off = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    raw_counts: dict[str, int] = {}

    for tid, item_pairs in sorted(rescued_by_task.items()):
        raw_counts[tid] = len(item_pairs)
        if not item_pairs:
            continue
        n_copies = max(1, min(5, int(round(target_copies_per_rescued_task / len(item_pairs)))))
        t_meta = tmap[tid]
        native_t_idx = int(t_meta["task_index"])
        prompt = str(t_meta["prompt"])
        pitch = int(t_meta["pitch_deg"])

        for item, start_t in item_pairs:
            frames_full = item["rec_frames"]
            mp4_src = Path(item["mp4_path"])
            rdr = imageio.get_reader(str(mp4_src))
            vframes_full = [np.asarray(fr) for fr in rdr]
            rdr.close()
            n0 = min(len(frames_full), len(vframes_full))
            frames = frames_full[start_t:n0]
            vframes = vframes_full[start_t:n0]
            n = len(frames)
            if n < 45:
                continue
            init_q = frames[0]["root_quat"]
            first_mp4_path: Path | None = None

            for copy_i in range(n_copies):
                ep_id = next_ep
                dst_ch = ep_id // chunks_size
                pq_dir = out_dataset_dir / f"data/chunk-{dst_ch:03d}"
                vid_dir = out_dataset_dir / f"videos/chunk-{dst_ch:03d}/observation.images.head_camera_left"
                pq_dir.mkdir(parents=True, exist_ok=True)
                vid_dir.mkdir(parents=True, exist_ok=True)

                mp4_dst = vid_dir / f"episode_{ep_id:06d}.mp4"
                if copy_i == 0:
                    if start_t == 0 and len(vframes_full) == len(frames_full) and vframes[0].shape[0] == 376 and vframes[0].shape[1] == 672:
                        shutil.copy2(mp4_src, mp4_dst)
                    else:
                        fixed = [
                            cv2.resize(fr, (672, 376), interpolation=cv2.INTER_AREA)
                            if (fr.shape[0] != 376 or fr.shape[1] != 672)
                            else fr
                            for fr in vframes
                        ]
                        imageio.mimsave(str(mp4_dst), fixed, fps=50, codec="libx264", quality=8, macro_block_size=8)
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
                out_ep_lines.append(json.dumps({
                    "episode_index": ep_id,
                    "source_episode_index": -1,
                    "category": tid.split("/")[0],
                    "task_id": tid,
                    "camera_downward_pitch_deg": pitch,
                    "tasks": [prompt],
                    "length": n,
                }, ensure_ascii=False))
                next_ep += 1
                global_idx += n

    n_resc_copies = next_ep - n_anchors
    (out_dataset_dir / "meta/episodes.jsonl").write_text("\n".join(out_ep_lines) + "\n", encoding="utf-8")
    info["total_episodes"] = next_ep
    info["total_frames"] = global_idx
    info["total_videos"] = next_ep
    info["total_chunks"] = (next_ep - 1) // chunks_size + 1
    info["chunks_size"] = chunks_size
    info["splits"] = {"train": f"0:{next_ep}"}
    (out_dataset_dir / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    summary = {
        "anchor_episodes": n_anchors,
        "rescued_episode_copies": n_resc_copies,
        "total_episodes": next_ep,
        "total_frames": global_idx,
        "rescued_share_pct": round(100.0 * n_resc_copies / max(1, next_ep), 2),
        "raw_rescued_per_task": raw_counts,
        "raw_rescued_total": sum(raw_counts.values()),
    }
    (out_dataset_dir / "step2_mix_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Step2Dataset] Built {out_dataset_dir}: {json.dumps(summary)}", flush=True)
    return raw_counts


def prepare_finetuned_for_eval(
    tuned_ckpt: Path,
    base_70k_ckpt: Path = MVP / "checkpoints/locoman_official/checkpoint-70000",
    cosmos_dir: Path = MVP / "checkpoints/locoman_official/nvidia/Cosmos-Reason2-2B",
    wise_alpha: float = 1.0,
    out_ckpt: Path | None = None,
) -> Path:
    """Promote processor files, optionally apply WiSE-FT interpolation with base 70k, and run official prepare()."""
    from eval.sync_eval_mujoco_gr00t.checkpoint import prepare

    if out_ckpt is None:
        out_ckpt = tuned_ckpt if wise_alpha >= 0.999 else tuned_ckpt.parent / f"{tuned_ckpt.name}_wise{int(round(wise_alpha*100))}"

    if out_ckpt != tuned_ckpt:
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

    # Ensure statistics.json, embodiment_id.json, processor_config.json exist at root
    for fn in ("statistics.json", "embodiment_id.json", "processor_config.json"):
        if not (out_ckpt / fn).exists() and (base_70k_ckpt / fn).exists():
            shutil.copy2(base_70k_ckpt / fn, out_ckpt / fn)

    if wise_alpha < 0.999:
        for sf_tuned in sorted(out_ckpt.glob("model*.safetensors")):
            sf_anc = base_70k_ckpt / sf_tuned.name
            assert sf_anc.exists(), f"Missing base shard {sf_anc}"
            w_t = load_file(str(sf_tuned))
            w_a = load_file(str(sf_anc))
            merged = {}
            for k, vt in w_t.items():
                if k in w_a and vt.is_floating_point():
                    va = w_a[k].to(dtype=torch.float32)
                    merged[k] = ((1.0 - wise_alpha) * va + wise_alpha * vt.to(dtype=torch.float32)).to(dtype=vt.dtype)
                else:
                    merged[k] = vt
            save_file(merged, str(sf_tuned))

    import os
    os.environ["XDG_CACHE_HOME"] = str(out_ckpt.parent / "runtime_cache")
    runtime_dir = prepare(out_ckpt, cosmos_dir)
    print(f"[Step2Prepare] Prepared runtime checkpoint (wise_alpha={wise_alpha:.2f}): {runtime_dir}", flush=True)
    return runtime_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["build_dataset", "prepare_ckpt"], required=True)
    ap.add_argument("--base-dataset-dir", type=Path, default=MVP / "datasets/locoman_36tasks_base")
    ap.add_argument("--harvest-root", type=Path, default=MVP / "rsi_70k_step2_20261214")
    ap.add_argument("--out-dataset-dir", type=Path, default=MVP / "datasets/locoman_70k_step2_mixed")
    ap.add_argument("--anchors-per-task", type=int, default=8)
    ap.add_argument("--target-anchors-per-task", type=int, default=40)
    ap.add_argument("--target-copies-per-task", type=int, default=18)
    ap.add_argument("--strict-zero-planner", action="store_true", default=True)
    ap.add_argument("--tuned-ckpt", type=Path, default=None)
    ap.add_argument("--wise-alpha", type=float, default=1.0)
    ap.add_argument("--out-runtime-file", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "build_dataset":
        build_step2_mixed_dataset(
            args.base_dataset_dir,
            args.harvest_root,
            args.out_dataset_dir,
            anchors_per_task=args.anchors_per_task,
            target_anchors_per_task=args.target_anchors_per_task,
            target_copies_per_rescued_task=args.target_copies_per_task,
            strict_zero_planner=args.strict_zero_planner,
        )
    else:
        assert args.tuned_ckpt is not None
        rt = prepare_finetuned_for_eval(args.tuned_ckpt, wise_alpha=args.wise_alpha)
        if args.out_runtime_file is not None:
            args.out_runtime_file.write_text(str(rt) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
