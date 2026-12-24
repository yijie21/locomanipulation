"""Replay GR00T training prefixes and rescue failures with a CPU flow teacher."""

import argparse
import json
import math
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from priv_features import (
    ALL_TASKS,
    TASKS,
    OnnxFlowPolicy,
    build_state46_indices,
    compute_static_frac,
    environment,
    extract_live_priv_obs80,
    pack_obs_history,
    verify_official_success,
)

from locomani.bench.humanoiddojo.config import HumanoidDojoConfig, TeacherConfig
from locomani.bench.humanoiddojo.handback import _is_fell

FALL_THRESHOLDS = TeacherConfig()
policy_for = cache(OnnxFlowPolicy)


def build_takeover_candidates(
    t_fail: int, n_actions: int, rewind_offsets: Sequence[int], min_takeover_tick: int
) -> list[int]:
    if min(n_actions - 1, t_fail) < min_takeover_tick:
        return []
    ticks = {min(n_actions - 1, t_fail - offset) for offset in rewind_offsets}
    return sorted((t for t in ticks if t >= min_takeover_tick), reverse=True) or [min_takeover_tick]


def rescue_root(job):
    args, path = job
    with np.load(path) as root:
        task, idx = str(root["task"]), int(root["idx"])
        spatial_seed, ep_seed = int(root["spatial_seed"]), int(root["ep_seed"])
        t_fail, reason = int(root["t_fail"]), str(root["fail_reason"])
        prefix = root["actions"]
    name, number = path.stem.split("_f")
    if (name, int(number)) != (task, idx):
        raise ValueError(f"Root identity mismatch in {path}")
    if prefix.ndim != 2 or prefix.shape[1] != 78 or not np.isfinite(prefix).all() or not 0 <= t_fail <= len(prefix):
        raise ValueError(f"Invalid failure prefix in {path}")
    candidates = build_takeover_candidates(t_fail, len(prefix), args.rewind_offsets, args.min_takeover_tick)
    trials = []
    seeds = dict(spatial_seed=spatial_seed, ep_seed=ep_seed, t_fail=t_fail, fail_reason=reason)
    result = dict(
        task=task,
        idx=idx,
        **seeds,
        trials=trials,
        won=False,
        fluid_won=False,
        fell=False,
        takeover_tick=None,
        prefix_frac=None,
        static_frac=None,
        best_score=None,
    )
    if not candidates:
        return dict(result, status="skipped_too_early")
    if candidates[0] >= args.max_ticks:
        raise ValueError(f"Prefix leaves no teacher ticks in {path}")
    policy = policy_for(args.onnx, args.meta)
    env = environment(task, args.eval_config, args.max_ticks)
    for take in candidates:
        for branch in range(args.k_branches):
            env.reset(spatial_seed=spatial_seed)
            goal = env.view.goal()
            indices = build_state46_indices(env.adapter.names, env.adapter.qa)
            prev, history, actions, stage = None, [], [], 0
            for tick in range(args.max_ticks):
                obs, prev = extract_live_priv_obs80(env, indices, task, goal["pos"], goal["surface_z"], prev)
                history.append(obs)
                if tick < take:
                    action = prefix[tick]
                else:
                    offset = (tick - take) % args.exec_steps
                    if offset == 0:
                        chunk = policy.predict(
                            pack_obs_history(history, ablation=policy.ablation),
                            [ep_seed, take, branch, tick],
                            args.flow_steps,
                            args.noise_scale,
                        )
                    action = chunk[offset]
                actions.append(action)
                progress = env.step_50hz(action)
                stage = max(stage, int(progress["stage"]))
                fallen = _is_fell(env, FALL_THRESHOLDS)
                if fallen or progress["success"]:
                    break
            won, score = verify_official_success(env)
            obs80 = np.asarray(history, dtype=np.float32)
            states = obs80[:, :46]
            static = compute_static_frac(states)
            fluid = bool(won and static <= args.max_static)
            trials.append(
                dict(
                    takeover_tick=take,
                    branch=branch,
                    won=won,
                    fluid_won=fluid,
                    score=score,
                    stage=stage,
                    fell=fallen,
                    static_frac=static,
                    ticks=len(actions),
                )
            )
            result["fell"] |= fallen
            result["won"] |= won
            if fluid:
                winner = args.out_dir / "winners" / f"{task}_r{idx:04d}.npz"
                winner.parent.mkdir(parents=True, exist_ok=True)
                metrics = dict(takeover_tick=take, prefix_frac=take / len(actions), static_frac=static)
                np.savez_compressed(
                    winner,
                    actions=np.asarray(actions, np.float32),
                    states46=states,
                    priv_obs=obs80,
                    **seeds,
                    **metrics,
                    score=score,
                    branch=branch,
                    source="gr00t_failure_recovery",
                )
                return dict(result, status="rescued", fluid_won=True, best_score=score, **metrics)
    return dict(
        result,
        status="won_too_static" if result["won"] else "failed",
        best_score=max(t["score"] for t in trials),
        static_frac=fmean(t["static_frac"] for t in trials),
    )


def summarize(rows, seconds):
    winners = [r for r in rows if r["fluid_won"]]
    n, wins = len(rows), len(winners)
    attempted = sum(r["status"] != "skipped_too_early" for r in rows)
    return dict(
        n_roots=n,
        attempted=attempted,
        skipped_too_early=n - attempted,
        fluid_wins=wins,
        fluid_sr_all=wins / n,
        fluid_sr_attempted=wins / max(1, attempted),
        any_wins=sum(r["won"] for r in rows),
        won_too_static=sum(r["status"] == "won_too_static" for r in rows),
        fall_rate=fmean(r["fell"] for r in rows),
        roots_per_hour=n * 3600 / seconds,
        **{
            f"winner_median_{key}": median(r[key] for r in winners) if winners else None
            for key in ("static_frac", "takeover_tick", "prefix_frac")
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("roots-dir", "onnx", "meta", "out-dir"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(TASKS))
    p.add_argument("--rewind-offsets", nargs="+", type=int, default=[100, 250, 450])
    p.add_argument("--min-takeover-tick", type=int, default=50)
    p.add_argument("--k-branches", type=int, default=4)
    p.add_argument("--max-static", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--max-ticks", type=int, default=4500)
    p.add_argument("--exec-steps", type=int, default=10)
    p.add_argument("--flow-steps", type=int, default=8)
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--eval-config", default=HumanoidDojoConfig.eval_config)
    args = p.parse_args()
    if min(args.workers, args.k_branches, args.max_ticks, args.flow_steps, args.exec_steps) < 1 or args.exec_steps > 40:
        p.error("Require positive counts and 1–40 execution steps")
    if min(args.rewind_offsets) < 0 or not 0 <= args.min_takeover_tick < args.max_ticks:
        p.error("Require nonnegative offsets and a takeover tick within the rollout")
    if not 0 <= args.max_static <= 1 or not 0 <= args.noise_scale < math.inf:
        p.error("Require static fraction in [0, 1] and finite nonnegative noise")

    if (args.roots_dir / "roots").is_dir():
        args.roots_dir /= "roots"
    pending = {}
    for task in sorted(set(args.tasks)):
        for root in sorted(args.roots_dir.glob(f"{task}_f*.npz")):
            key = task, int(root.stem.split("_f")[1])
            if key in pending:
                p.error(f"Duplicate root {key}")
            pending[key] = root
    if not pending:
        p.error("No matching failure roots")
    settings = dict(
        roots_dir=str(args.roots_dir.resolve()),
        onnx=str(args.onnx.resolve()),
        meta=str(args.meta.resolve()),
        rewind_offsets=args.rewind_offsets,
        min_takeover_tick=args.min_takeover_tick,
        k_branches=args.k_branches,
        max_static=args.max_static,
        max_ticks=args.max_ticks,
        exec_steps=args.exec_steps,
        flow_steps=args.flow_steps,
        noise_scale=args.noise_scale,
        eval_config=args.eval_config,
    )
    path = args.out_dir / "rescue_results.json"
    tmp = path.with_suffix(".tmp")
    rows, elapsed = [], {}
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["settings"] != settings:
            p.error("Saved rescue settings differ")
        rows, elapsed = saved["episodes"], saved["elapsed"]
        for row in rows:
            if not pending.pop((row["task"], row["idx"]), None):
                p.error("Unexpected or duplicate saved episode")
        if not pending:
            return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for task in sorted({t for t, i in pending}):
            jobs = [(args, root) for (t, i), root in pending.items() if t == task]
            start, previous = perf_counter(), elapsed.get(task, 0)
            for row in pool.map(rescue_root, jobs):
                pending.pop((row["task"], row["idx"]))
                rows.append(row)
                elapsed[task] = previous + (perf_counter() - start)
                per_task = {t: summarize([r for r in rows if r["task"] == t], s) for t, s in elapsed.items()}
                report = dict(
                    settings=settings,
                    complete=not pending,
                    episodes=rows,
                    elapsed=elapsed,
                    overall=summarize(rows, sum(elapsed.values())),
                    per_task=per_task,
                )
                tmp.write_text(json.dumps(report, indent=2))
                tmp.replace(path)


if __name__ == "__main__":
    main()
