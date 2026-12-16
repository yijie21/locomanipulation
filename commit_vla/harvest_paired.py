"""Paired branches on an exec-10 spine and conversion of verified successes to LeRobot v2.1."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .eval_commit_vla import Rollout, det_seed, plan_metrics, policy_query, scene_jobs
from .features import ACTIONS, OBS, build_suffix_features

CAMERA = "observation.images.head_camera_left"
AUX = ("commit_track_err", "commit_suffix_66", "commit_suffix_mask", "commit_suffix_age",
       "commit_delta_label", "commit_has_delta_label", "commit_sample_weight")
SHAPES = dict(zip(OBS + ACTIONS + AUX, [(43,), (4,), (3,), (64,), (1,), (1,), (3,),
                                       (40, 66), (40,), (), (), (), ()], strict=True))


def channel_stats(x):
    return dict(min=x.min(0).tolist(), max=x.max(0).tolist(), mean=x.mean(0, dtype=float).tolist(),
                std=x.std(0, dtype=float).tolist())


def build_commit_lerobot_dataset(harvest_dir, out_dataset_dir):
    import pyarrow as pa
    import pyarrow.parquet as pq

    paths = sorted(Path(harvest_dir).glob("episodes/*/*.npz"))
    if not paths:
        raise ValueError("No successful episodes")
    out = Path(out_dataset_dir)
    meta = out / "meta"
    meta.mkdir(parents=True)
    data = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    video = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    features = {k: dict(dtype="float32", shape=list(s or (1,)), names=None) for k, s in SHAPES.items()}
    features["timestamp"] = dict(dtype="float32", shape=[1], names=None)
    for key in ("episode_index", "frame_index", "index", "task_index"):
        features[key] = dict(dtype="int64", shape=[1], names=None)
    features[CAMERA] = dict(dtype="video", shape=[376, 672, 3], names=["height", "width", "rgb"],
                            info={"video.fps": 50, "video.codec": "h264", "video.pix_fmt": "yuv420p",
                                  "video.height": 376, "video.width": 672, "video.channels": 3,
                                  "video.is_depth_map": False, "has_audio": False})
    tasks, episodes, episode_stats, index = {}, [], [], 0
    raw = {k: [] for k in OBS + ACTIONS}
    for i, path in enumerate(paths):
        fmt = dict(episode_chunk=i//1000, episode_index=i, video_key=CAMERA)
        dest, parquet = out / video.format(**fmt), out / data.format(**fmt)
        dest.parent.mkdir(parents=True, exist_ok=True)
        parquet.parent.mkdir(parents=True, exist_ok=True)
        with np.load(path) as z:
            prompt, task = str(z["prompt"]), str(z["task_id"])
            n = len(z[OBS[0]])
            columns = {}
            for k, shape in SHAPES.items():
                x = z[k]
                if x.shape != (n, *shape) or not np.isfinite(x).all():
                    raise ValueError(f"{path} invalid {k} {x.shape}")
                if k in raw:
                    raw[k].append(x)
                values = pa.array(x.ravel(), type=pa.float32())
                for width in reversed(shape):
                    values = pa.FixedSizeListArray.from_arrays(values, width)
                columns[k] = values
            episodes.append(dict(episode_index=i, tasks=[prompt], task_id=task, length=n,
                                 rec_name=str(z["rec_name"]), branch_tick=int(z["branch_tick"])))
            stats = {k: dict(**channel_stats(xs[-1]), count=[n]) for k, xs in raw.items()}
            episode_stats.append(dict(episode_index=i, stats=stats))
        frames = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,nb_frames", "-of", "json", path.with_suffix(".mp4")])
        stream, = json.loads(frames)["streams"]
        if stream != dict(width=672, height=376, r_frame_rate="50/1", nb_frames=str(n)):
            raise ValueError(f"Invalid video for {path}: {stream}")
        shutil.copyfile(path.with_suffix(".mp4"), dest)
        columns.update(timestamp=np.arange(n, dtype=np.float32)*.02, frame_index=np.arange(n),
                       episode_index=np.full(n, i), index=np.arange(index, index+n),
                       task_index=np.full(n, tasks.setdefault(prompt, len(tasks))))
        pq.write_table(pa.table(columns), parquet, compression="zstd")
        index += n
    total = len(paths)
    info = dict(codebase_version="v2.1", robot_type="unitree_g1_sonic", fps=50, chunks_size=1000,
                total_episodes=total, total_frames=index, total_tasks=len(tasks), total_videos=total,
                total_chunks=(total+999)//1000, splits={"train": f"0:{total}"}, data_path=data,
                video_path=video, features=features)
    groups = ("left_leg", "right_leg", "waist", "left_arm", "left_hand", "right_arm", "right_hand")
    state = {key: dict(original_key=OBS[0], start=a, end=b)
             for key, a, b in zip(groups, (0, 6, 12, 15, 22, 29, 36), (6, 12, 15, 22, 29, 36, 43))}
    state["projected_gravity"] = dict(original_key=OBS[2], start=0, end=3)
    modality = dict(state=state, video={"head_camera_left": dict(original_key=CAMERA)},
                    action={k[7:]: dict(original_key=k, start=0, end=SHAPES[k][0]) for k in ACTIONS},
                    annotation={"human.task_description": dict(original_key="task_index")})
    stats = {}
    for k in OBS + ACTIONS:
        x = np.concatenate(raw.pop(k))
        lo, hi = np.quantile(x, [.01, .99], axis=0)
        stats[k] = dict(**channel_stats(x), q01=lo.tolist(), q99=hi.tolist())
    for key, obj in (("info", info), ("modality", modality), ("stats", stats)):
        (meta / f"{key}.json").write_text(json.dumps(obj, indent=2) + "\n")
    task_rows = [dict(task=k, task_index=v) for k, v in tasks.items()]
    for key, rows in (("episodes", episodes), ("episodes_stats", episode_stats), ("tasks", task_rows)):
        (meta / f"{key}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def record_tick(run, action, prior, age):
    suffix = build_suffix_features(prior, age)
    return (*run.buffer.obs[-1], action[:64], action[64:65], action[65:], run.buffer.track, *suffix)


def episode_arrays(rows, tick, delta, both_ok=False):
    cols = {k: np.asarray(v, np.float32) for k, v in zip(OBS + ACTIONS + AUX[:4], zip(*rows), strict=True)}
    valid = np.zeros(len(rows), np.float32)
    w_boost = np.zeros(len(rows), np.float32)
    if abs(delta) > 0:
        valid[tick:tick+10] = 1.0
        w_boost[tick:tick+10] = 2.0
    elif both_ok:
        valid[tick:tick+10] = 1.0
    return dict(**cols, commit_has_delta_label=valid, commit_delta_label=valid*delta,
                commit_sample_weight=1 + w_boost)


def _should_retain(mode, plan, age, fresh):
    if mode != "pr_gate_r1" or plan is None or age >= 40:
        return False
    m = plan_metrics(plan, fresh, age)
    return m["step_norm"] > 0.05 and m["alpha"] < 0.5


def harvest(env, judge, steerer, job, args, log, folder):
    from coevodagger.det_snapshot import capture_snapshot, restore_snapshot, state_hash

    seed = job["seed"]
    mode = getattr(args, "downstream_mode", "fixed10")
    run = Rollout(env, judge)
    plan, age, prefix, candidates = None, 0, [], []
    while not judge.stop and env.step_50hz <= max(args.branch_ticks):
        tick = env.step_50hz
        obs = env.get_gr00t_obs()
        fresh, _ = policy_query(steerer, obs, seed, tick)
        if tick in args.branch_ticks and plan is not None and 0 < age < 40:
            metrics = plan_metrics(plan, fresh, age)
            snap = capture_snapshot(env, judge, [], [], tick//10, tick)
            audit = run.bad_ticks, run.phys_fell
            candidates.append((metrics, snap, state_hash(env), deepcopy(run.buffer), audit, plan, age, fresh))
        if tick == max(args.branch_ticks):
            break
        prev_ctx, prev_off = (plan, age) if (plan is not None and age < 40) else (None, 0)
        if not _should_retain(mode, plan, age, fresh):
            plan, age = fresh, 0
        step_n = min(10, 40 - age)
        for j, action in enumerate(plan[age:age+step_n]):
            frame = env.render_ego_rgb() if j else obs["_raw_ego_rgb"]
            prefix.append((record_tick(run, action, prev_ctx, prev_off + j), frame))
            run.advance(env, action)
            age += 1
            if judge.stop:
                break
    resets = sorted((c for c in candidates if c[0]["alpha"] < .5 and c[0]["step_norm"] > .05),
                    key=lambda c: (c[6] > 20, c[0]["alpha"]))
    controls = sorted((c for c in candidates if c[0]["alpha"] >= .5),
                      key=lambda c: (c[6] > 20, -c[0]["hand_diff"], -c[0]["step_norm"]))
    selected = []
    for pool, cap in ((resets, 2), (controls, 2)):
        added = 0
        for cand in pool:
            if added >= cap or len(selected) >= args.max_branches_per_ep:
                break
            if all(abs(cand[1].tick - s[1].tick) >= 30 for s in selected):
                selected.append(cand)
                added += 1
    if not selected and candidates:
        selected = sorted(candidates, key=lambda c: c[0]["alpha"])[:1]
    for metrics, snap, digest, buf, audit, prior, prior_age, fresh in selected:
        tick = snap.tick
        results, successes = {}, {}
        with TemporaryDirectory(dir=folder) as tmp:
            for label in ("cont", "repl"):
                restored, *_ = restore_snapshot(env, snap)
                if state_hash(env) != digest:
                    raise RuntimeError("Snapshot did not restore bit-exactly")
                run = Rollout(env, restored)
                run.buffer = deepcopy(buf)
                run.bad_ticks, run.phys_fell = audit
                b_plan, b_age = (prior, prior_age) if label == "cont" else (fresh, 0)
                limit = min(30 if args.use_cont30 else 10, 40 - b_age) if label == "cont" else 10
                video = Path(tmp) / f"{label}.mp4"
                rows = []
                cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "672x376",
                       "-r", "50", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2",
                       "-pix_fmt", "yuv420p", video]
                with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                    for row, frame in prefix[:tick]:
                        rows.append(row)
                        encoder.stdin.write(frame.tobytes())
                    # Hold the pre-decision plan for both labels throughout the branch decision window.
                    context, offset = prior, prior_age
                    while not restored.stop:
                        for j, action in enumerate(b_plan[b_age:b_age+limit]):
                            rows.append(record_tick(run, action, context, offset+j))
                            encoder.stdin.write(env.render_ego_rgb().tobytes())
                            run.advance(env, action)
                            b_age += 1
                            if restored.stop:
                                break
                        if not restored.stop:
                            fresh_next, _ = policy_query(steerer, env.get_gr00t_obs(), seed, env.step_50hz)
                            context, offset = (b_plan, b_age) if b_age < 40 else (None, 0)
                            if not _should_retain(mode, b_plan, b_age, fresh_next):
                                b_plan, b_age = fresh_next, 0
                            limit = min(10, 40 - b_age)
                if encoder.returncode:
                    raise subprocess.CalledProcessError(encoder.returncode, cmd)
                success = restored.stop == "success" and not run.phys_fell
                results[label] = dict(success=success, official_stop=restored.stop, phys_fell=run.phys_fell,
                                      completed_steps=restored.completed_steps, ticks=len(rows))
                if success:
                    successes[label] = rows, video
            delta = int(results["cont"]["success"]) - int(results["repl"]["success"])
            both_ok = results["cont"]["success"] and results["repl"]["success"]
            faster = "cont" if results["cont"]["ticks"] < results["repl"]["ticks"] else "repl"
            save_labels = [faster] if both_ok else list(successes.keys())
            for label in save_labels:
                rows, video = successes[label]
                stem = folder / f"{job['task_id'].replace('/', '_')}_{job['scene_idx']}_{job['pert_seed']}_{tick}_{label}"
                video.rename(stem.with_suffix(".mp4"))
                np.savez(stem.with_suffix(".npz"), **job, branch_tick=tick, prompt=env.spec["prompt"],
                         **episode_arrays(rows, tick, delta, both_ok=both_ok))
                results[label]["bundle"] = stem.name
            print(json.dumps(dict(**job, **metrics, **results, tick=tick, delta=delta,
                                  snapshot_hash=digest, cont_steps=30 if args.use_cont30 else 10,
                                  downstream_mode=mode)),
                  file=log, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runtime-ckpt")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--dataset-out-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--scenes-per-task", type=int, default=20)
    p.add_argument("--pert-seeds", type=int, nargs="+", default=[0])
    p.add_argument("--branch-ticks", type=lambda s: list(map(int, s.split(","))), default=[30, 70, 120, 200])
    p.add_argument("--max-branches-per-ep", type=int, default=4)
    p.add_argument("--use-cont30", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--downstream-mode", choices=("fixed10", "pr_gate_r1"), default="pr_gate_r1")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args()
    if a.build_only:
        if not a.dataset_out_dir:
            p.error("--build-only requires --dataset-out-dir")
        return build_commit_lerobot_dataset(a.out_dir, a.dataset_out_dir)
    if not a.runtime_ckpt:
        p.error("Harvesting requires --runtime-ckpt")
    if not 0 <= a.shard_idx < a.num_shards or any(t <= 0 or t % 10 for t in a.branch_ticks):
        p.error("Invalid shard or branch tick (expected positive multiples of 10)")
    if min(a.scenes_per_task, a.max_branches_per_ep) < 1 or len(set(a.pert_seeds)) != len(a.pert_seeds):
        p.error("Expected positive counts and distinct perturbation seeds")
    from coevodagger import runtime_bridge as ref

    manifest = ref.locoman_36tasks_env.get_disjoint_36_manifest()
    jobs = [(t, i, r, s) for t, i, r in scene_jobs(manifest, a.tasks, a.scenes_per_task, "harvest")
            for s in a.pert_seeds]
    policy = ref.Gr00tPolicy(embodiment_tag=ref.EmbodimentTag.UNITREE_G1_SONIC,
                             model_path=a.runtime_ckpt, device="cuda:0")
    steerer = ref.Gr00tFlowSteerer(policy)
    folder = a.out_dir / "episodes" / f"shard_{a.shard_idx:02}"
    folder.mkdir(parents=True)
    pairs = a.out_dir / "paired_branches"
    pairs.mkdir(parents=True, exist_ok=True)
    with (pairs / f"{folder.name}.jsonl").open("x") as log:
        for task, idx, name, pert in jobs[a.shard_idx::a.num_shards]:
            env = ref.LocoMan36TasksEnv(task, scene_idx=idx, split="train_raw")
            offset = None if pert < 0 else ref.deterministic_stance_perturbation(idx, pert)
            env.reset(stance_offset_xy_yaw=offset, settle_ticks=30)
            job = dict(task_id=task, scene_idx=idx, rec_name=name, pert_seed=pert, seed=det_seed(task, name, pert))
            harvest(env, ref.OfficialJudge(env), steerer, job, a, log, folder)
            env.close()


if __name__ == "__main__":
    main()
