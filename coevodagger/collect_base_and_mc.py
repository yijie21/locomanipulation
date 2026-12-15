"""Collect train_raw successes and label failed policy prefixes by independent continuation."""
import argparse
from collections import deque
import json
from pathlib import Path
import pickle
import random
import shutil
import subprocess

import numpy as np
import torch

from .det_snapshot import capture_snapshot, det_diffusion_noise, restore_snapshot, state_hash
from .manifest import TARGET_TASKS, job_key, seed
from .physical_monitor import PhysicalMonitor
from .risk_predictor import PROP_HIST, pool_visual_tokens

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
RUNTIME = MVP / "checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8"


def build_base(source, out, base):
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(source.glob("*.pkl"))
    assert files, source
    out.mkdir(parents=True)
    (out / "meta").mkdir()
    meta = base / "meta"
    for name in ("modality.json", "stats.json", "tasks.jsonl"):
        shutil.copy2(meta / name, out / "meta" / name)
    info = json.loads((meta / "info.json").read_text())
    examples = {e["task_id"]: e for e in map(json.loads, (meta / "episodes.jsonl").read_text().splitlines())}
    tasks = {t["task"]: t["task_index"] for t in map(json.loads, (meta / "tasks.jsonl").read_text().splitlines())}
    schema = pq.read_schema(base / "data/chunk-000/episode_000000.parquet")
    index = 0
    episodes = []
    for i, file in enumerate(files):
        record = pickle.loads(file.read_bytes())
        tid, scene, suite = job_key(record)
        assert tid in TARGET_TASKS and record["verified"]
        example = examples[tid]
        cols = record["columns"]
        n = len(cols["action.motion_token"])
        parts = dict(episode_chunk=i//info["chunks_size"], episode_index=i, video_key="observation.images.head_camera_left")
        video = out / info["video_path"].format(**parts)
        data = out / info["data_path"].format(**parts)
        video.parent.mkdir(parents=True, exist_ok=True)
        data.parent.mkdir(parents=True, exist_ok=True)
        video.symlink_to(file.with_suffix(".mp4").resolve(strict=True))
        actual = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                          "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(video)])
        assert int(actual) == n, video
        cols.update(timestamp=np.arange(n, dtype=np.float32)*.02, frame_index=range(n),
                    index=range(index, index+n), episode_index=[i]*n,
                    task_index=[tasks[example["tasks"][0]]]*n)
        pq.write_table(pa.table(cols, schema=schema), data)
        episodes.append(dict(episode_index=i, source_episode_index=-1, category=example["category"],
                             camera_downward_pitch_deg=example["camera_downward_pitch_deg"], task_id=tid,
                             tasks=example["tasks"], length=n, scene_idx=scene, suite=suite))
        index += n
    count = len(episodes)
    info.update(total_episodes=count, total_videos=count, total_frames=index,
                total_chunks=parts["episode_chunk"]+1, splits={"train": f"0:{count}"})
    (out / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))


def mc_indices(records, count, alert_tick):
    indices = set(np.linspace(0, len(records)-1, min(count, len(records)), dtype=int))
    if alert_tick is not None:
        indices.add(max(i for i, r in enumerate(records) if r["tick"] < alert_tick))
    return sorted(indices)


@torch.inference_mode()
def collect_episode(env, steerer, judge_cls, job, offset, args):
    ep_seed = seed("phase2", *job_key(job))
    random.seed(ep_seed)
    np.random.seed(ep_seed)
    torch.manual_seed(ep_seed)
    env.reset(stance_offset_xy_yaw=offset, settle_ticks=30)
    hist = deque([env.get_zero_oracle_50hz_vec()]*PROP_HIST, maxlen=PROP_HIST)
    initial = capture_snapshot(env, judge_cls(env), hist, deque(), 0, 0)
    monitor = PhysicalMonitor(env)
    records, actions, hashes, tokens = [], [], [], []
    alert_tick = alert_reason = None
    physical = dict(alert=False, reason=None)

    def rollout(snap, stream):
        nonlocal physical, alert_tick, alert_reason
        judge, history, queue, query, tick = restore_snapshot(env, snap)
        obs = env._last_obs
        on_policy = stream == "student"
        stream_seed = seed(ep_seed, snap.tick)
        while judge.stop is None:
            if not queue:
                if on_policy:
                    root = initial if tick == 0 else capture_snapshot(env, judge, history, queue, query, tick)
                noise = det_diffusion_noise(stream_seed, query, (1, 40, steerer.ah.action_dim), stream)
                chunks, _ = steerer.sample_flow_chunks(obs, init_noise=noise, apply_fsq=False)
                if on_policy:
                    records.append(dict(**job, tick=tick, tick_frac=tick/env.spec["max_steps_50hz"],
                                        stage=judge.completed_steps, total_stages=judge.total_steps,
                                        phys_alert=physical["alert"], phys_reason=physical["reason"],
                                        vis_tokens=tokens.pop(), prop_hist=torch.from_numpy(np.stack(history)).half(),
                                        action_chunk=torch.from_numpy(chunks[0]).half(), snapshot=root))
                queue.extend(chunks[0, :10])
                query += 1
            action = queue.popleft()
            obs, _, _, _ = env.step(action, render_obs=not queue)
            judge.update(env)
            tick += 1
            if on_policy:
                history.append(env.get_zero_oracle_50hz_vec())
                actions.append(action)
                hashes.append(state_hash(env))
                physical = monitor.update(env, judge)
                if physical["alert"] and alert_tick is None:
                    alert_tick, alert_reason = tick, physical["reason"]
        return judge.stop

    # Capture the frozen tokens before the action head replaces backbone_features.
    hook = steerer.model.backbone.register_forward_hook(
        lambda module, inputs, out: tokens.append(pool_visual_tokens(out["backbone_features"], out["image_mask"]).cpu()))
    stop = rollout(initial, "student")
    hook.remove()
    summary = dict(**job, policy_seed=ep_seed, stop=stop, ticks=len(actions),
                   alert_tick=alert_tick, alert_reason=alert_reason)
    samples = []
    if stop == "success":
        count = min(args.mc_snapshots_per_success, len(records)-1)
        indices = np.linspace(0, len(records), count+2, dtype=int)[1:-1]
    else:
        indices = mc_indices(records, args.mc_snapshots_per_fail, alert_tick)
    chosen = [records[i] for i in indices]
    records.clear()
    for row in chosen:
        snap = row.pop("snapshot")
        wins = sum(rollout(snap, f"mc_{m}") == "success" for m in range(args.mc_rollouts))
        samples.append(dict(**row, wins=wins, trials=args.mc_rollouts, y=1 - wins/args.mc_rollouts))
    if stop != "success":
        return summary, samples

    import imageio.v2 as imageio
    from locoman_36tasks_env import projected_gravity

    tid, scene, suite = job_key(job)
    path = args.out_dir / "base_successes" / f"{tid.replace('/', '_')}_s{scene:02d}_{suite}"
    judge, *_ = restore_snapshot(env, initial)
    obs = env._last_obs
    d = env.mjData
    n = len(actions)
    cols = {"observation.cpp_rotation_offset": [[1, 0, 0, 0]]*n,
            "observation.init_base_quat": [d.qpos[3:7].copy()]*n,
            "observation.state": [], "observation.eef_state": [],
            "observation.root_orientation": [], "observation.projected_gravity": [],
            "action.motion_token": [a[:64] for a in actions], "action.left_hand_close": [a[64:65] for a in actions],
            "action.right_hand_close": [a[65:66] for a in actions]}
    with imageio.get_writer(path.with_suffix(".mp4"), fps=50, codec="libx264", macro_block_size=8) as writer:
        for action, expected in zip(actions, hashes, strict=True):
            writer.append_data(obs["_raw_ego_rgb"])
            cols["observation.state"].append(env.get_flat_state43())
            cols["observation.eef_state"].append(np.r_[d.xpos[env._lw_id], d.xquat[env._lw_id],
                                                        d.xpos[env._rw_id], d.xquat[env._rw_id]])
            cols["observation.root_orientation"].append(d.qpos[3:7].copy())
            cols["observation.projected_gravity"].append(projected_gravity(d.qpos[3:7]))
            obs, _, _, _ = env.step(action)
            judge.update(env)
            assert state_hash(env) == expected, (job, env.step_50hz)
    assert judge.stop == "success", job
    path.with_suffix(".pkl").write_bytes(pickle.dumps(dict(**summary, verified=True, columns=cols)))
    return summary, samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--build-onpolicy-base", action="store_true")
    p.add_argument("--out-base-dir", type=Path)
    p.add_argument("--runtime-ckpt", type=Path, default=RUNTIME)
    p.add_argument("--scenes-per-task", type=int, default=24)
    p.add_argument("--suites", default="nominal,perturbed")
    p.add_argument("--mc-rollouts", type=int, default=4)
    p.add_argument("--mc-snapshots-per-fail", type=int, default=5)
    p.add_argument("--mc-snapshots-per-success", type=int, default=2)
    p.add_argument("--num-shards", type=int, default=10)
    p.add_argument("--shard-idx", type=int)
    args = p.parse_args()
    out = args.out_dir
    if args.build_onpolicy_base:
        if not args.out_base_dir:
            p.error("provide --out-base-dir")
        build_base(out / "base_successes", args.out_base_dir, MVP / "datasets/locoman_36tasks_base")
        return
    suites = args.suites.split(",")
    if args.shard_idx is None or not 0 <= args.shard_idx < args.num_shards:
        p.error("provide a valid shard index")
    if not set(suites) <= {"nominal", "perturbed"} or min(args.mc_rollouts, args.mc_snapshots_per_fail) < 1:
        p.error("use nominal or perturbed suites and positive MC counts")

    if args.mc_snapshots_per_success < 0:
        p.error("success snapshot count must be nonnegative")

    from . import runtime_bridge as ref

    manifest = ref.locoman_36tasks_env.get_disjoint_36_manifest()
    assert 0 < args.scenes_per_task < min(len(manifest[t]) for t in TARGET_TASKS)
    jobs = [dict(task_id=t, scene_idx=i, suite=s) for t in TARGET_TASKS
            for i in range(args.scenes_per_task) for s in suites]
    for directory in ("base_successes", "mc_shards", "rollout_shards"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    stem = f"shard_{args.shard_idx:02d}"
    log = out / "rollout_shards" / (stem + ".jsonl")
    shard = out / "mc_shards" / (stem + ".pt")
    summaries = list(map(json.loads, log.read_text().splitlines())) if log.exists() else []
    done = set(map(job_key, summaries))
    # Commit the log last. Ignore any samples ahead of the last committed episode.
    samples = [r for r in torch.load(shard, weights_only=True) if job_key(r) in done] if done else []
    pending = [j for j in jobs[args.shard_idx::args.num_shards] if job_key(j) not in done]
    if not pending:
        return
    policy = ref.Gr00tPolicy(embodiment_tag=ref.EmbodimentTag.UNITREE_G1_SONIC,
                             model_path=str(args.runtime_ckpt), device="cuda:0")
    steerer = ref.Gr00tFlowSteerer(policy)
    for job in pending:
        tid, scene, suite = job_key(job)
        env = ref.LocoMan36TasksEnv(tid, scene_idx=scene, split="train_raw", render_dual=False)
        offset = ref.deterministic_stance_perturbation(scene) if suite == "perturbed" else None
        summary, labeled = collect_episode(env, steerer, ref.OfficialJudge, job, offset, args)
        env.close()
        samples.extend(labeled)
        summaries.append(dict(**summary, mc_samples=len(labeled)))
        torch.save(samples, shard.with_suffix(".tmp"))
        shard.with_suffix(".tmp").replace(shard)
        log.with_suffix(".tmp").write_text("".join(json.dumps(s) + "\n" for s in summaries))
        log.with_suffix(".tmp").replace(log)
        print(summaries[-1], flush=True)
    ref.locoman_36tasks_env._cleanup_cached_renderers_36()


if __name__ == "__main__":
    main()
