"""Evaluate a CPU ONNX teacher on Pool P resets or stored failure prefixes."""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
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


def evaluate_priv_verdict(n_eps, k1_wins, k4_wins, mean_static_frac, eps_per_hour):
    k1_sr, k4_sr = k1_wins / max(n_eps, 1), k4_wins / max(n_eps, 1)
    if k4_sr >= 0.30 and mean_static_frac <= 0.10 and eps_per_hour >= 100:
        verdict = "STRONG_GO"
    elif k4_sr >= 0.10:
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "NO_GO"
    return dict(k1_sr=k1_sr, k4_sr=k4_sr, verdict=verdict)


policy_for = cache(OnnxFlowPolicy)


def evaluate(job):
    from probe_route_b_human_retarget import fell

    from locomani.bench.humanoiddojo.pools import PoolStore, candidate_seeds
    from locomani.bench.humanoiddojo.snapshot import capture_snapshot, restore_snapshot

    args, task, idx = job
    policy = policy_for(args.onnx, args.meta)
    env = environment(task, args.eval_config, args.max_ticks)
    if args.pool == "TRAIN":
        from locomani.bench.humanoiddojo.config import deterministic_seed

        spatial = deterministic_seed("priv_train_spatial", task, idx)
        seed = deterministic_seed("priv_train_ep", task, idx)
    else:
        spatial, seed = candidate_seeds(task, args.pool, idx)
    prefix = ()
    if args.failure_roots_dir:
        root = PoolStore(args.failure_roots_dir, task, "P").load_root(idx)
        spatial, seed, prefix = root.spatial_seed, root.ep_seed, root.prefix_actions
        if len(prefix) >= args.max_ticks:
            raise ValueError("Failure prefix leaves no policy ticks")
    trials = []
    for branch in range(args.k_branches):
        env.reset(spatial_seed=spatial)
        if args.failure_roots_dir:
            restore_snapshot(env, root.start_snapshot)
        goal = env.view.goal()
        indices = build_state46_indices(env.adapter.names, env.adapter.qa)
        prev = None
        history, actions = [], []
        stage = 0
        for tick in range(args.max_ticks):
            obs, prev = extract_live_priv_obs80(env, indices, task, goal["pos"], goal["surface_z"], prev)
            history.append(obs)
            if tick < len(prefix):
                action = prefix[tick]
            else:
                if args.failure_roots_dir and tick == len(prefix):
                    if capture_snapshot(env).state_sha256 != root.snapshot.state_sha256:
                        raise RuntimeError("Failure prefix replay diverged")
                offset = (tick - len(prefix)) % args.exec_steps
                if offset == 0:
                    chunk = policy.predict(
                        pack_obs_history(history, ablation=policy.ablation),
                        [seed, branch, tick],
                        args.flow_steps,
                        args.noise_scale,
                    )
                action = chunk[offset]
            actions.append(action)
            progress = env.step_50hz(action)
            stage = max(stage, progress["stage"])
            fallen = fell(env.view.pelvis())
            if fallen or progress["success"]:
                break
        won, score = verify_official_success(env)
        states = np.asarray(history)[:, :46]
        static = compute_static_frac(states)
        trials.append(
            dict(branch=branch, won=won, score=score, stage=stage, fell=fallen, static_frac=static, ticks=len(actions))
        )
        if won:
            np.savez_compressed(
                args.out_dir / "winners" / f"{task}_p{idx}.npz",
                actions=actions,
                states46=states,
                priv_obs=history,
                spatial_seed=spatial,
                score=score,
                static_frac=static,
                branch=branch,
            )
            break
    return dict(
        task=task,
        idx=idx,
        spatial_seed=spatial,
        k1_win=trials[0]["won"],
        k4_win=won,
        phase1_ok=any(t["stage"] >= 1 for t in trials),
        best_score=max(t["score"] for t in trials),
        fell=any(t["fell"] for t in trials),
        static_frac=float(np.mean([t["static_frac"] for t in trials])),
        ticks=sum(t["ticks"] for t in trials),
        trials=trials,
    )


def summarize(rows, seconds):
    n = len(rows)
    rate = n * 3600 / seconds
    static = float(np.mean([r["static_frac"] for r in rows]))
    wins = evaluate_priv_verdict(n, sum(r["k1_win"] for r in rows), sum(r["k4_win"] for r in rows), static, rate)
    winner_statics = [t["static_frac"] for r in rows for t in r["trials"] if t["won"]]
    return dict(
        n_eps=n,
        **wins,
        phase1_rate=sum(r["phase1_ok"] for r in rows) / n,
        fall_rate=sum(r["fell"] for r in rows) / n,
        mean_static_frac=static,
        winner_mean_static_frac=float(np.mean(winner_statics)) if winner_statics else None,
        winner_median_static_frac=float(np.median(winner_statics)) if winner_statics else None,
        eps_per_hour=rate,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(TASKS))
    p.add_argument("--pool", choices=["P", "A", "S", "TRAIN"], default="P")
    p.add_argument("--episodes-per-task", type=int, default=20)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--k-branches", type=int, default=4)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--max-ticks", type=int, default=4500)
    p.add_argument("--exec-steps", type=int, default=10)
    p.add_argument("--flow-steps", type=int, default=8)
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--eval-config")
    p.add_argument("--failure-roots-dir", type=Path)
    args = p.parse_args()
    if (
        min(args.episodes_per_task, args.k_branches, args.max_ticks, args.exec_steps, args.flow_steps) < 1
        or args.start_index < 0
        or args.exec_steps > 40
    ):
        p.error("Counts must be positive and exec-steps must be at most 40")
    from locomani.bench.humanoiddojo.config import HumanoidDojoConfig

    args.eval_config = args.eval_config or HumanoidDojoConfig.eval_config
    (args.out_dir / "winners").mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    rows, per_task = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        for task in args.tasks:
            then = perf_counter()
            batch = list(
                pool.map(evaluate, [(args, task, i) for i in range(args.start_index, args.start_index + args.episodes_per_task)])
            )
            per_task[task] = summarize(batch, perf_counter() - then)
            rows.extend(batch)
    overall = summarize(rows, perf_counter() - start)
    report = dict(
        overall=overall,
        per_task=per_task,
        episodes=rows,
        k_branches=args.k_branches,
        failure_prefixes=bool(args.failure_roots_dir),
    )
    (args.out_dir / "priv_probe_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(overall))


if __name__ == "__main__":
    main()
