"""Correction data from an accepted teacher package: student failures on train_raw, the teacher's takeover, a verified replay.

    python -m locomani.bench.locoman harvest bc1 --skills PKG --out DIR [--reps 2] [--shard 0/4] [--set render=true ...]

The RSI loop accepts a package on its pools; this command then runs that package on fresh student failures and writes the
episodes `locomani.locoman.dataset` turns into the student's correction dataset (`--harvest-roots DIR/rescues`).

Jobs: every train_raw scene of the task (the stub's one scene on the stub) times `--reps` repetitions, policy seed
`manifest.seed(HARVEST_TAG, task, split, scene, rep)` -- a stream of its own, so no job repeats a pool entry's seed;
`--shard i/n` takes jobs i, i + n, ... One job:

    reset, snapshot S0 -> find_root (student from reset; None: the student succeeded, nothing to harvest)
    -> the student's actions from S0 to the root, as find_root recorded them (`Root.prefix_actions`), replayed from S0;
       the state there must hash like the root's snapshot ("prefix_diverged" otherwise). Not a fresh student run: its
       renders, and so its actions, would differ slightly (snapshot module doc)
    -> run_takeover(mode="full") with the package; not a rescue: a summary row only ("no_rescue")
    -> the whole episode's actions (student prefix + takeover) replayed from S0 with the ego camera on: one frame per tick
       (state43, eef14, root_quat, proj_grav, motion_token, lhc, rhc, controller_id, active_dim_mask) and one video frame;
       the replay has to end in success at the same tick ("replay_diverged" otherwise) -> rescues/<name>.pkl + .mp4

A rescue's pickle holds what `dataset.harvest` reads (task_id, scene_idx, suite "nominal", pert_seed = rep, mp4_path,
rec_frames), the judge that verified it (`judge`: the bed's `judge` setting, "official" or "placed"; the student's
failure, the takeover and the replay all run under it) and the teacher's account (tier, ticks, segments, package hash,
root info). Controller ids are the teacher's
(0 student, 1 repair, 2 handback, 3 recovery, 4 fallback). Every job leaves one line in shards/shard_XX.jsonl.
The official evaluation scenes are refused (`run.make_env`, `episodes.refuse_split`).
"""

from __future__ import annotations

import json
import pickle
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman import run as RUN
from locomani.bench.locoman.config import TASKS

HARVEST_TAG = "locoman_rsi_harvest"
SUITE = "nominal"  # train_raw scenes at their recorded stance (dataset.episode_key's suite)


def jobs(key: str, split: str, reps: int, shard: tuple[int, int] = (0, 1)) -> list[dict]:
    """The task's harvest jobs (scene, rep, ep_seed), shard i of n."""
    from locomani.locoman import manifest

    task = TASKS[key]
    scenes = manifest.scenes(task, EP.refuse_split(split, "harvest: "))
    out = [
        dict(scene_idx=s, rep=r, ep_seed=manifest.seed(HARVEST_TAG, task, split, s, r))
        for r in range(reps)
        for s in scenes
    ]
    i, n = shard
    return out[i::n]


def controller_ids(segments, end_tick: int) -> np.ndarray:
    """Per-tick controller ids 0..end_tick-1 from the takeover's segments [(id, t0, t1)]; a tick no segment covers
    raises (the segments of one episode cover it from tick 0)."""
    ids = np.full(int(end_tick), -1, np.int32)
    for c, t0, t1 in segments:
        ids[int(t0) : int(t1)] = int(c)
    if (ids < 0).any():
        raise ValueError(f"segments leave ticks {np.flatnonzero(ids < 0)[:5].tolist()} uncovered")
    return ids


def replay_frames(env, s0, actions, ids, masks, video_path: Path):
    """Replay `actions` from S0 with the ego camera: the frames and the judge's stop. One video frame per tick, taken
    before the tick's action (the LeRobot pairing: observation t, action t)."""
    import imageio.v2 as imageio

    from locomani.locoman.g1 import projected_gravity
    from locomani.locoman.snapshot import restore_snapshot

    judge, *_ = restore_snapshot(env, s0)
    d = env.mjData
    quat = slice(env.im.base_qpos + 3, env.im.base_qpos + 7)  # the pelvis free joint's wxyz
    frames = []
    with imageio.get_writer(video_path, fps=50, codec="libx264", macro_block_size=8) as writer:
        for i, action in enumerate(actions):
            if judge.stop is not None:
                break
            writer.append_data(env.render_ego_rgb())
            a = np.asarray(action, dtype=np.float32)
            frames.append(
                dict(
                    controller_id=int(ids[i]),
                    active_dim_mask=np.asarray(masks[i], np.float32),
                    state43=env.get_flat_state43(),
                    eef14=np.r_[d.xpos[env._lw_id], d.xquat[env._lw_id], d.xpos[env._rw_id], d.xquat[env._rw_id]],
                    root_quat=d.qpos[quat].copy(),
                    proj_grav=projected_gravity(d.qpos[quat]),
                    motion_token=a[:64].copy(),
                    lhc=float(a[64]),
                    rhc=float(a[65]),
                )
            )
            env.step(a, render_obs=False)
            judge.update(env)
    return frames, judge.stop


def harvest_one(bed: RUN.Bed, key: str, job: dict, setting: dict, out: Path) -> dict:
    """One job -> its summary line (and, for a verified rescue, rescues/<name>.pkl + .mp4)."""
    from locomani.locoman.rollout import initial_history
    from locomani.locoman.snapshot import capture_snapshot, replay_actions, restore_snapshot, state_hash

    cfg, task = bed.cfg, TASKS[key]
    split, scene, rep, ep_seed = cfg.split(), int(job["scene_idx"]), int(job["rep"]), int(job["ep_seed"])
    name = f"{task.replace('/', '_')}_s{scene:02d}_r{rep}"
    row = dict(task=task, key=key, split=split, scene_idx=scene, rep=rep, ep_seed=ep_seed, name=name)
    t0 = time.time()
    try:
        T = bed.contract()
        env = bed.env_for(task, split, scene)
        env.reset()
        judge = bed.judge(env)
        policy = bed.student(env)
        tick0 = int(env.step_50hz)
        s0 = capture_snapshot(env, judge, initial_history(env), deque(), 0, tick0)
        root = T.find_root(env, judge, policy, task=task, scene_idx=scene, split=split, ep_seed=ep_seed,
                           cfg=bed.teacher_config())  # fmt: skip
        if root is None:
            return dict(row, outcome="student_ok", wall_s=round(time.time() - t0, 2))
        row.update(takeover_tick=int(root.tick), student_outcome=root.student_outcome, root_info=root.info)
        prefix = root.prefix_actions
        if prefix is None or len(prefix) != int(root.tick) - tick0:
            n = None if prefix is None else len(prefix)
            raise RuntimeError(f"the root carries {n} prefix actions for ticks {tick0}..{root.tick}")
        h_prefix = replay_actions(env, s0, prefix)
        restore_snapshot(env, root.snapshot)
        if state_hash(env) != h_prefix:
            return dict(row, outcome="prefix_diverged", wall_s=round(time.time() - t0, 2))
        K = bed.pkg.apply_set(setting, task)
        flow: dict = {}
        res = T.run_takeover(env, judge, policy, RUN.package_runner(bed.pkg, K, flow), root, bed.teacher_config(),
                             mode="full")  # fmt: skip
        row.update(tier=res.tier, handback_tick=res.handback_tick, end_tick=int(res.end_tick),
                   teacher_ticks=int(res.teacher_ticks), fallback_ticks=int(res.fallback_ticks),
                   sampled_ticks=int(res.sampled_ticks), segments=[list(map(int, s)) for s in res.segments],
                   takeover_outcome=res.outcome, error=res.error)  # fmt: skip
        if not res.success or res.actions is None or not int(res.teacher_ticks):
            return dict(row, outcome="no_rescue", wall_s=round(time.time() - t0, 2))
        actions = np.concatenate([np.asarray(prefix, np.float32), np.asarray(res.actions, np.float32)])
        if len(actions) != int(res.end_tick) - tick0:
            raise RuntimeError(f"{len(actions)} actions for ticks {tick0}..{res.end_tick}")
        ids = controller_ids(res.segments, int(res.end_tick))[tick0:]
        tail = np.ones((len(res.actions), 66), np.float32) if res.masks is None else np.asarray(res.masks, np.float32)
        masks = np.concatenate([np.ones((len(prefix), 66), np.float32), tail])
        rescues = out / "rescues"
        rescues.mkdir(parents=True, exist_ok=True)
        video = rescues / f"{name}.mp4"
        frames, stop = replay_frames(env, s0, actions, ids, masks, video)
        if stop != "success" or len(frames) != len(actions):
            video.unlink(missing_ok=True)  # our own partial video of this job, nothing else
            return dict(row, outcome="replay_diverged", replay_stop=stop, replay_ticks=len(frames),
                        wall_s=round(time.time() - t0, 2))  # fmt: skip
        item = dict(task_id=task, scene_idx=scene, suite=SUITE, pert_seed=rep, ep_seed=ep_seed,
                    mp4_path=str(video.resolve()), rec_frames=frames, verified=True, judge=cfg.judge,
                    package=RUN.package_hash(bed.pkg), flow=flow,
                    **{k: row[k] for k in ("tier", "takeover_tick", "handback_tick", "end_tick", "teacher_ticks",
                                           "fallback_ticks", "sampled_ticks", "segments", "root_info")})  # fmt: skip
        (rescues / f"{name}.pkl").write_bytes(pickle.dumps(item))
        return dict(row, outcome="rescued", frames=len(frames), wall_s=round(time.time() - t0, 2))
    except Exception:  # noqa: BLE001 - a summary line says what happened
        return dict(row, outcome="error", error=traceback.format_exc(), wall_s=round(time.time() - t0, 2))


def harvest(bed: RUN.Bed, key: str, job_list: list[dict], setting: dict, out: Path, shard_idx: int, log=print) -> dict:
    """Every job of the shard under the machine's one-LocoMan lock; returns the outcome counts."""
    out = Path(out)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    lines = out / "shards" / f"shard_{shard_idx:02d}.jsonl"
    counts: dict[str, int] = {}
    with RUN.Lock(bed.cfg.lock_path(), bed.cfg.lock_wait_s), lines.open("a") as fh:
        for job in job_list:
            r = harvest_one(bed, key, job, setting, out)
            fh.write(json.dumps(r, default=str) + "\n")
            fh.flush()
            counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
            log(f"{r['name']}: {r['outcome']} tier={r.get('tier')} takeover={r.get('takeover_tick')} "
                f"handback={r.get('handback_tick')} {r['wall_s']}s")  # fmt: skip
    bed.close()
    return dict(jobs=len(job_list), **dict(sorted(counts.items())), shard=str(lines))
