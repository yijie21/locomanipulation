"""On-policy student episodes on `train_raw` scenes with Monte Carlo failure labels (from coevodagger/collect_base_and_mc.py).

For each job (task, scene, suite) the student runs once with records (one per policy query: snapshot, pooled VLM
tokens, proprioceptive history, the sampled chunk, stage, physical alert). A few records are then labelled by
continuing the student from their snapshot `mc_rollouts` times (`rollout.run_student` from the snapshot, noise
streams mc_0, mc_1, ... as in the legacy collection): y = 1 - wins / mc_rollouts (3 continuations: y = 1 - wins/3). Failed episodes label evenly spaced records plus the last one before the
physical alert; successful ones label `mc_snapshots_per_success` interior records and are exported (replayed from
the first snapshot) as on-policy base episodes. `build-base` turns those exports into a LeRobot dataset.

Tasks default to `manifest.PILOT_TASKS` (BC1, BC3, BC6; decision Q22 A, tasks of 2026-12-16); every output path is an argument.

    python -m locomani.locoman.collect collect --out-dir OUT --shard 0/4 [--policy gr00t --locoman-set checkpoint=C]
    python -m locomani.locoman.collect build-base --out-dir OUT --base-dir BASE --out-base-dir OUT/onpolicy_base

Outputs under OUT: `rollout_shards/shard_XX.jsonl` (one summary per episode, committed last),
`mc_shards/shard_XX.pt` (labelled samples, the input of `train_risk`), `base_successes/*.pkl|mp4`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

COLLECT_SPLIT = "train_raw"
SUITES = ("nominal", "perturbed")
SEED_TAG = "phase2"  # episode seed = manifest.seed(SEED_TAG, task, scene, suite), the legacy collection's rule


def job_key(row):
    return row["task_id"], row["scene_idx"], row["suite"]


def collect_jobs(tasks, scenes_per_task, suites=SUITES):
    """Per task its first `scenes_per_task` train_raw scenes, each in every suite (perturbed: the legacy offset)."""
    from .manifest import scenes, stance_perturbation

    return [
        dict(
            task_id=t,
            split=COLLECT_SPLIT,
            scene_idx=i,
            suite=s,
            pert_seed=0,
            stance_offset=[float(x) for x in stance_perturbation(i)] if s != "nominal" else [0.0, 0.0, 0.0],
        )
        for t in tasks
        for i in scenes(t, COLLECT_SPLIT)[:scenes_per_task]
        for s in suites
    ]


def mc_indices(records, count, alert_tick):
    """Evenly spaced record indices plus the last record before the alert tick."""
    indices = set(np.linspace(0, len(records) - 1, min(count, len(records)), dtype=int).tolist())
    if alert_tick is not None:
        before = [i for i, r in enumerate(records) if r["tick"] < alert_tick]
        if before:
            indices.add(max(before))
    return sorted(indices)


def success_indices(records, count):
    count = min(count, len(records) - 1)
    return np.linspace(0, len(records), count + 2, dtype=int)[1:-1].tolist() if count > 0 else []


def _physical_monitor(env):
    from .monitor import PhysicalMonitor

    return PhysicalMonitor(env)


class _LastState:
    """Wraps the physical monitor: keeps its last result, the state a query record reports (legacy behaviour)."""

    def __init__(self, monitor):
        self.monitor = monitor
        self.last = {"alert": False, "reason": None}

    def update(self, env, judge):
        self.last = self.monitor.update(env, judge)
        return self.last


def on_policy_episode(env, judge, policy, *, ep_seed, monitor, exec_steps=None, hashes=False, run=None, snapshot=None):
    """The student's episode from the env's current state, one `run_student` segment per policy query.

    Each segment starts with an empty action queue, so it is preceded by a `snapshot.capture_snapshot` of the loop
    state (the record's `snapshot`, the root of its MC continuations) and holds exactly one query; segments continue
    the same carry and noise stream, so the episode equals a single `run_student` call. Returns the records (query
    rows with `snapshot` and the physical state before the query), the executed actions, the state hashes (when
    asked), the judge's stop and the first physical alert. `exec_steps` None: the env config's
    (`rollout.student_exec_steps`).
    """
    if run is None or snapshot is None:
        from .rollout import run_student
        from .snapshot import capture_snapshot

        run, snapshot = run or run_student, snapshot or capture_snapshot
    from collections import deque

    from .manifest import seed
    from .rollout import initial_history, student_exec_steps

    exec_steps = student_exec_steps(env) if exec_steps is None else int(exec_steps)
    tick = int(env.step_50hz)
    carry = dict(
        judge=judge,
        history=initial_history(env),
        queue=deque(),
        query_idx=0,
        tick=tick,
        stream_seed=seed(ep_seed, tick),
    )
    monitor = _LastState(monitor)
    records, actions, tick_hashes = [], [], []
    alert_tick = alert_reason = None
    while True:
        snap = snapshot(env, carry["judge"], carry["history"], carry["queue"], carry["query_idx"], carry["tick"])
        physical = monitor.last
        out = run(
            env,
            None,
            policy,
            ep_seed=ep_seed,
            max_ticks=exec_steps,
            exec_steps=exec_steps,
            start=carry,
            record=True,
            monitor=monitor,
            hashes=hashes,
        )
        if len(out["queries"]) != 1:
            raise RuntimeError(f"a {exec_steps}-tick segment made {len(out['queries'])} policy queries, expected 1")
        row = out["queries"][0]
        if "vis_tokens" not in row:
            raise ValueError("collect needs a policy whose features() returns vis_tokens (the risk predictor input)")
        records.append(dict(row, phys_alert=bool(physical["alert"]), phys_reason=physical["reason"], snapshot=snap))
        actions.extend(out["actions"])
        tick_hashes.extend(out["hashes"])
        if alert_tick is None and out["alert_tick"] is not None:
            alert_tick, alert_reason = out["alert_tick"], out["alert_reason"]
        carry = out["carry"]
        if out["stop"] != "max_ticks":
            return dict(
                records=records,
                actions=actions,
                hashes=tick_hashes,
                stop=out["stop"],
                ticks=carry["tick"] - tick,
                alert_tick=alert_tick,
                alert_reason=alert_reason,
            )


def mc_wins(env, policy, snap, *, ep_seed, trials, run=None):
    """Successes of `trials` student continuations from `snap`: noise seed(ep_seed, snapshot tick), streams mc_<m>."""
    if run is None:
        from .rollout import run_student as run
    return sum(
        run(env, None, policy, ep_seed=ep_seed, start=snap, record=False, stream=f"mc_{m}")["stop"] == "success"
        for m in range(trials)
    )


SAMPLE_FIELDS = (
    "tick",
    "stage",
    "total_stages",
    "phys_alert",
    "phys_reason",
    "vis_tokens",
    "prop_hist",
    "action_chunk",
)


def labelled_sample(row, job, wins, trials, max_ticks):
    """An MC sample: fp16 tensors and plain scalars, so `torch.load(weights_only=True)` reads the shard back."""
    sample = {k: row[k] for k in SAMPLE_FIELDS}
    for k in ("vis_tokens", "prop_hist", "action_chunk"):
        value = sample[k] if torch.is_tensor(sample[k]) else torch.as_tensor(np.asarray(sample[k]))
        sample[k] = value.detach().cpu().half()
    sample.update(
        tick=int(row["tick"]),
        stage=int(row["stage"]),
        total_stages=int(row["total_stages"]),
        phys_alert=bool(row["phys_alert"]),
    )
    sample.update({k: v for k, v in job.items() if k not in sample})
    sample.update(tick_frac=int(row["tick"]) / max_ticks, wins=int(wins), trials=trials, y=1 - wins / trials)
    return sample


def collect_episode(
    env,
    policy,
    job,
    *,
    ep_seed,
    judge_factory,
    monitor_factory=_physical_monitor,
    mc_rollouts=3,
    mc_snapshots_per_fail=4,
    mc_snapshots_per_success=2,
    exec_steps=None,
    export_dir=None,
    run=None,
    snapshot=None,
):
    """One on-policy episode (env already reset) and its MC-labelled samples: `(summary, samples)`.

    A successful episode is exported to `export_dir` when given (replayed from its first snapshot and checked
    against the recorded state hashes). `run` and `snapshot` default to `rollout.run_student` and
    `snapshot.capture_snapshot`.
    """
    max_ticks = int(env.spec["max_steps_50hz"])
    with torch.inference_mode():
        episode = on_policy_episode(
            env,
            judge_factory(env),
            policy,
            ep_seed=ep_seed,
            monitor=monitor_factory(env),
            exec_steps=exec_steps,
            hashes=export_dir is not None,
            run=run,
            snapshot=snapshot,
        )
        records, stop = episode["records"], episode["stop"]
        summary = dict(
            **job,
            policy_seed=ep_seed,
            stop=stop,
            ticks=episode["ticks"],
            alert_tick=episode["alert_tick"],
            alert_reason=episode["alert_reason"],
        )
        if stop == "success":
            indices = success_indices(records, mc_snapshots_per_success)
        else:
            indices = mc_indices(records, mc_snapshots_per_fail, episode["alert_tick"])
        samples = []
        for i in indices:
            wins = mc_wins(env, policy, records[i]["snapshot"], ep_seed=ep_seed, trials=mc_rollouts, run=run)
            samples.append(labelled_sample(records[i], job, wins, mc_rollouts, max_ticks))
        if stop == "success" and export_dir is not None:
            export_success(env, records[0]["snapshot"], episode["actions"], summary, export_dir, episode["hashes"])
    return summary, samples


def export_success(env, initial, actions, summary, export_dir, hashes=None):
    """Replay a successful episode from its first snapshot, writing the LeRobot columns (.pkl) and the ego video."""
    import imageio.v2 as imageio

    from .g1 import projected_gravity
    from .snapshot import restore_snapshot, state_hash

    tid, scene, suite = job_key(summary)
    path = Path(export_dir) / f"{tid.replace('/', '_')}_s{scene:02d}_{suite}"
    judge, *_ = restore_snapshot(env, initial)
    obs = env._last_obs
    d = env.mjData
    quat = slice(env.im.base_qpos + 3, env.im.base_qpos + 7)  # the pelvis free joint's wxyz
    n = len(actions)
    cols = {
        "observation.cpp_rotation_offset": [[1, 0, 0, 0]] * n,
        "observation.init_base_quat": [d.qpos[quat].copy()] * n,
        "observation.state": [],
        "observation.eef_state": [],
        "observation.root_orientation": [],
        "observation.projected_gravity": [],
        "action.motion_token": [np.asarray(a)[:64] for a in actions],
        "action.left_hand_close": [np.asarray(a)[64:65] for a in actions],
        "action.right_hand_close": [np.asarray(a)[65:66] for a in actions],
    }
    with imageio.get_writer(path.with_suffix(".mp4"), fps=50, codec="libx264", macro_block_size=8) as writer:
        for i, action in enumerate(actions):
            writer.append_data(obs["_raw_ego_rgb"])
            cols["observation.state"].append(env.get_flat_state43())
            cols["observation.eef_state"].append(
                np.r_[d.xpos[env._lw_id], d.xquat[env._lw_id], d.xpos[env._rw_id], d.xquat[env._rw_id]]
            )
            cols["observation.root_orientation"].append(d.qpos[quat].copy())
            cols["observation.projected_gravity"].append(projected_gravity(d.qpos[quat]))
            obs, _, _, _ = env.step(action)
            judge.update(env)
            if hashes and state_hash(env) != hashes[i]:
                raise RuntimeError(f"replay of {path.name} diverged at tick {i + 1}")
    if judge.stop != "success":
        raise RuntimeError(f"replay of {path.name} ended {judge.stop!r}, not success")
    path.with_suffix(".pkl").write_bytes(pickle.dumps(dict(**summary, verified=True, columns=cols)))
    return path


def build_base(source, out, base, tasks):
    """LeRobot dataset of the exported successes under `source`, with `base`'s meta files and parquet schema."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    source, out, base = Path(source), Path(out), Path(base)
    files = sorted(source.glob("*.pkl"))
    if not files:
        raise FileNotFoundError(f"no exported successes under {source}")
    out.mkdir(parents=True)
    (out / "meta").mkdir()
    meta = base / "meta"
    for name in ("modality.json", "stats.json", "tasks.jsonl"):
        shutil.copy2(meta / name, out / "meta" / name)
    info = json.loads((meta / "info.json").read_text())
    examples = {e["task_id"]: e for e in map(json.loads, (meta / "episodes.jsonl").read_text().splitlines())}
    task_index = {t["task"]: t["task_index"] for t in map(json.loads, (meta / "tasks.jsonl").read_text().splitlines())}
    schema = pq.read_schema(base / "data/chunk-000/episode_000000.parquet")
    index = 0
    episodes = []
    for i, file in enumerate(files):
        record = pickle.loads(file.read_bytes())
        tid, scene, suite = job_key(record)
        if tid not in tasks or not record["verified"]:
            raise ValueError(f"{file}: task {tid} not in {list(tasks)} or not verified")
        example = examples[tid]
        cols = record["columns"]
        n = len(cols["action.motion_token"])
        parts = dict(
            episode_chunk=i // info["chunks_size"], episode_index=i, video_key="observation.images.head_camera_left"
        )
        video = out / info["video_path"].format(**parts)
        data = out / info["data_path"].format(**parts)
        video.parent.mkdir(parents=True, exist_ok=True)
        data.parent.mkdir(parents=True, exist_ok=True)
        video.symlink_to(file.with_suffix(".mp4").resolve(strict=True))
        actual = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                str(video),
            ]
        )
        if int(actual) != n:
            raise RuntimeError(f"{video}: {int(actual)} frames, expected {n}")
        cols.update(
            timestamp=np.arange(n, dtype=np.float32) * 0.02,
            frame_index=range(n),
            index=range(index, index + n),
            episode_index=[i] * n,
            task_index=[task_index[example["tasks"][0]]] * n,
        )
        pq.write_table(pa.table(cols, schema=schema), data)
        episodes.append(
            dict(
                episode_index=i,
                source_episode_index=-1,
                category=example["category"],
                camera_downward_pitch_deg=example["camera_downward_pitch_deg"],
                task_id=tid,
                tasks=example["tasks"],
                length=n,
                scene_idx=scene,
                suite=suite,
            )
        )
        index += n
    count = len(episodes)
    info.update(
        total_episodes=count,
        total_videos=count,
        total_frames=index,
        total_chunks=parts["episode_chunk"] + 1,
        splits={"train": f"0:{count}"},
    )
    (out / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    return episodes


def run_shard(jobs, out_dir, stem, *, open_env, policy, collect, log=print):
    """Collect the shard's pending jobs; the sample file is saved before the summary log that commits it."""
    out_dir = Path(out_dir)
    for directory in ("base_successes", "mc_shards", "rollout_shards"):
        (out_dir / directory).mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "rollout_shards" / (stem + ".jsonl")
    shard = out_dir / "mc_shards" / (stem + ".pt")
    summaries = list(map(json.loads, log_path.read_text().splitlines())) if log_path.exists() else []
    done = set(map(job_key, summaries))
    # Ignore any samples ahead of the last committed episode.
    samples = [r for r in torch.load(shard, weights_only=True) if job_key(r) in done] if done else []
    for job in jobs:
        if job_key(job) in done:
            continue
        env = open_env(job)
        try:
            summary, labeled = collect(env, policy, job, export_dir=out_dir / "base_successes")
        finally:
            close = getattr(env, "close", None)
            if close is not None:
                close()
        samples.extend(labeled)
        summaries.append(dict(**summary, mc_samples=len(labeled)))
        torch.save(samples, shard.with_suffix(".tmp"))
        shard.with_suffix(".tmp").replace(shard)
        log_path.with_suffix(".tmp").write_text("".join(json.dumps(s) + "\n" for s in summaries))
        log_path.with_suffix(".tmp").replace(log_path)
        log(summaries[-1])
    return summaries, samples


def _tasks(tasks):
    if tasks:
        return tuple(tasks)
    from .manifest import PILOT_TASKS

    return tuple(PILOT_TASKS)


def main(argv=None):
    from .evaluate import parse_shard, policy_arg

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="I/N")
    c.add_argument("--tasks", nargs="+", help="task ids (default: manifest.PILOT_TASKS)")
    c.add_argument("--scenes-per-task", type=int, default=16)
    c.add_argument("--suites", default=",".join(SUITES))
    c.add_argument("--mc-rollouts", type=int, default=3)
    c.add_argument("--mc-snapshots-per-fail", type=int, default=4)
    c.add_argument("--mc-snapshots-per-success", type=int, default=2)
    c.add_argument("--policy", type=policy_arg, default="gr00t", help="gr00t, fake or a serve endpoint")
    c.add_argument("--locoman-config", type=Path)
    c.add_argument("--locoman-set", action="append", default=[], metavar="KEY=VALUE")
    b = sub.add_parser("build-base")
    b.add_argument("--out-dir", type=Path, required=True, help="the collect output folder")
    b.add_argument("--base-dir", type=Path, required=True, help="LeRobot base dataset whose meta and schema to use")
    b.add_argument("--out-base-dir", type=Path, required=True)
    b.add_argument("--tasks", nargs="+", help="task ids (default: manifest.PILOT_TASKS)")
    args = p.parse_args(argv)
    tasks = _tasks(args.tasks)
    if args.command == "build-base":
        episodes = build_base(args.out_dir / "base_successes", args.out_base_dir, args.base_dir, tasks)
        print(len(episodes), sum(e["length"] for e in episodes))
        return
    suites = tuple(args.suites.split(","))
    if not set(suites) <= set(SUITES):
        p.error(f"--suites must be drawn from {','.join(SUITES)}")
    if min(args.mc_rollouts, args.mc_snapshots_per_fail, args.scenes_per_task) < 1:
        p.error("--mc-rollouts, --mc-snapshots-per-fail and --scenes-per-task must be >= 1")
    if args.mc_snapshots_per_success < 0:
        p.error("--mc-snapshots-per-success must be >= 0")
    from .evaluate import _locoman_config, open_env, open_judge, open_policy
    from .manifest import seed

    cfg = _locoman_config(args)
    index, count = args.shard
    jobs = collect_jobs(tasks, args.scenes_per_task, suites)[index::count]
    policy, _ = open_policy(args.policy, cfg)

    def collect(env, policy, job, export_dir):
        return collect_episode(
            env,
            policy,
            job,
            ep_seed=seed(SEED_TAG, *job_key(job)),
            judge_factory=open_judge,
            mc_rollouts=args.mc_rollouts,
            mc_snapshots_per_fail=args.mc_snapshots_per_fail,
            mc_snapshots_per_success=args.mc_snapshots_per_success,
            export_dir=export_dir,
        )

    run_shard(
        jobs,
        args.out_dir,
        f"shard_{index:02d}",
        open_env=lambda job: open_env(cfg, job, split=COLLECT_SPLIT),
        policy=policy,
        collect=collect,
    )


if __name__ == "__main__":
    main()
