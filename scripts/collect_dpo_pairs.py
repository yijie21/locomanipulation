"""Collect online paired Flow-DPO preference trajectories in pure CPU MuJoCo physics.

Runs a reference PrivFlowDiT policy on TRAIN-split scenes with k branches and collects:
1. Exact same-state hesitation-escape pairs: when a rollout stalls in pre-grasp or at-basket,
   branch from that exact MuJoCo snapshot; if a branch escapes and wins while the stall persists,
   pair (s_stall, a_escape_win > a_stall_lose) with high weight (3.0).
2. Same-scene matched-phase pairs: on scenes having both a fast decisive winner and a hesitant
   or failed branch, pair stagnant loser windows with advancing winner windows from the same
   physical task phase (pre_grasp / at_basket / approach).
"""

from __future__ import annotations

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from priv_features import (
    ALL_TASKS,
    OnnxFlowPolicy,
    build_state46_indices,
    compute_static_frac,
    environment,
    extract_live_priv_obs80,
    pack_obs_history,
    verify_official_success,
)
from retime_hover_free import max_contiguous_pause_sec

HORIZON = 40
HIST_LAGS = (15, 10, 5, 0)
policy_for = cache(OnnxFlowPolicy)


def classify_phase(obs80: np.ndarray) -> str:
    hdist = min(float(np.linalg.norm(obs80[68:71])), float(np.linalg.norm(obs80[71:74])))
    lifted = float(obs80[61]) > 0.05
    gxy = float(np.linalg.norm(obs80[65:67]))
    if gxy < 0.35:
        return "at_basket"
    if lifted:
        return "carry"
    if hdist <= 0.22:
        return "pre_grasp"
    return "approach"


def extract_obs_hist(priv_obs: np.ndarray, tick: int) -> np.ndarray:
    idx = [max(0, tick - lag) for lag in HIST_LAGS]
    return priv_obs[idx].reshape(320).astype(np.float32)


def extract_act_chunk(actions: np.ndarray, tick: int) -> np.ndarray:
    n = len(actions)
    idx = np.minimum(tick + np.arange(HORIZON), n - 1)
    return actions[idx].astype(np.float32)


def rollout_branch(env, policy, task: str, indices, goal, spatial: int, seed_tag: list[int], max_ticks: int, exec_steps: int, flow_steps: int, noise_scale: float, *, start_snapshot=None, init_history=None):
    from probe_route_b_human_retarget import fell

    from locomani.bench.humanoiddojo.snapshot import capture_snapshot, restore_snapshot

    env.reset(spatial_seed=spatial)
    if start_snapshot is not None:
        restore_snapshot(env, start_snapshot)
    prev = None
    history = list(init_history) if init_history is not None else []
    actions = []
    stage = 0
    fallen = False
    stall_snap = None
    stall_tick = None
    stall_hist_prefix = None
    consec_static = 0
    prev_q29 = None

    for tick in range(max_ticks):
        obs, prev = extract_live_priv_obs80(env, indices, task, goal["pos"], goal["surface_z"], prev)
        if prev_q29 is not None:
            if float(np.linalg.norm(obs[:29] - prev_q29)) < 0.008:
                consec_static += 1
            else:
                consec_static = 0
        prev_q29 = obs[:29].copy()
        history.append(obs)

        # Capture first significant contact-boundary stall snapshot (for exact-state escape branching)
        if (
            start_snapshot is None
            and stall_snap is None
            and consec_static == 30
            and classify_phase(obs) in ("pre_grasp", "at_basket")
            and tick + 200 < max_ticks
        ):
            stall_snap = capture_snapshot(env)
            stall_tick = tick
            stall_hist_prefix = [h.copy() for h in history[-20:]]

        offset = tick % exec_steps
        if offset == 0:
            chunk = policy.predict(
                pack_obs_history(history, ablation=policy.ablation),
                [*seed_tag, tick],
                flow_steps,
                noise_scale,
            )
        action = chunk[offset]
        actions.append(action)
        progress = env.step_50hz(action)
        stage = max(stage, progress["stage"])
        fallen = fell(env.view.pelvis())
        if fallen or progress["success"]:
            break

    won, score = (False, 0.0) if fallen else verify_official_success(env)
    # Trim init_history prefix if forked
    own_obs = np.asarray(history[len(init_history) if init_history else 0 :], dtype=np.float32)
    own_act = np.asarray(actions, dtype=np.float32)
    sf = compute_static_frac(own_obs[:, :46])
    mp = max_contiguous_pause_sec(own_obs[:, :46])
    return dict(
        won=won,
        score=score,
        stage=stage,
        fell=fallen,
        static_frac=sf,
        max_pause_s=mp,
        ticks=len(own_act),
        priv_obs=own_obs,
        actions=own_act,
        stall_snap=stall_snap,
        stall_tick=stall_tick,
        stall_hist_prefix=stall_hist_prefix,
    )


def collect_scene(job):
    from locomani.bench.humanoiddojo.config import deterministic_seed

    args, task, idx = job
    policy = policy_for(args.onnx, args.meta)
    env = environment(task, args.eval_config, args.max_ticks)
    spatial = deterministic_seed("priv_train_spatial", task, idx)
    seed = deterministic_seed("priv_train_ep", task, idx)

    env.reset(spatial_seed=spatial)
    indices = build_state46_indices(env.adapter.names, env.adapter.qa)
    goal = env.view.goal()

    branches = []
    for b in range(args.k_branches):
        res = rollout_branch(
            env, policy, task, indices, goal, spatial, [seed, b], args.max_ticks, args.exec_steps, args.flow_steps, args.noise_scale
        )
        branches.append(res)
        # Stop early once we have BOTH a fast decisive winner AND a hesitant/failed branch (after >= 2 branches)
        has_fast_win = any(r["won"] and r["static_frac"] <= args.fast_sf and r["max_pause_s"] <= args.fast_pause for r in branches)
        has_loser = any((not r["won"]) or r["max_pause_s"] >= args.slow_pause or r["static_frac"] >= args.slow_sf for r in branches)
        if b >= 1 and has_fast_win and has_loser:
            break

    pairs_op, pairs_ap, pairs_on, pairs_an, pairs_w, pairs_type = [], [], [], [], [], []
    rng = np.random.default_rng([args.seed, idx])

    # 1. Exact same-state escape pairs from any stalled branch
    exact_pairs = 0
    for b_idx, br in enumerate(branches):
        if br["stall_snap"] is None or br["won"]:
            continue
        st_t = br["stall_tick"]
        neg_obs = extract_obs_hist(br["priv_obs"], st_t)
        neg_act = extract_act_chunk(br["actions"], st_t)
        rem_ticks = max(400, args.max_ticks - st_t)
        for fb in range(args.escape_branches):
            esc = rollout_branch(
                env,
                policy,
                task,
                indices,
                goal,
                spatial,
                [seed, 100 + b_idx, fb],
                rem_ticks,
                args.exec_steps,
                args.flow_steps,
                args.noise_scale,
                start_snapshot=br["stall_snap"],
                init_history=br["stall_hist_prefix"][:-1],
            )
            if esc["won"] and esc["max_pause_s"] <= args.fast_pause + 0.4:
                pos_act = extract_act_chunk(esc["actions"], 0)
                pairs_op.append(neg_obs)
                pairs_ap.append(pos_act)
                pairs_on.append(neg_obs)
                pairs_an.append(neg_act)
                pairs_w.append(3.0)
                pairs_type.append(1)  # exact same-state escape!
                exact_pairs += 1
                break
        if exact_pairs >= 2:
            break

    # 2. Same-scene matched-phase pairs (fast decisive winner vs stalled/failed loser on exact same scene)
    fast_wins = [r for r in branches if r["won"] and r["static_frac"] <= args.fast_sf and r["max_pause_s"] <= args.fast_pause]
    losers = [r for r in branches if (not r["won"]) or r["max_pause_s"] >= args.slow_pause or r["static_frac"] >= args.slow_sf]
    phase_pairs = 0
    if fast_wins and losers:
        win = min(fast_wins, key=lambda r: r["ticks"])
        lose = max(losers, key=lambda r: (not r["won"], r["static_frac"]))
        w_obs, w_act = win["priv_obs"], win["actions"]
        l_obs, l_act = lose["priv_obs"], lose["actions"]
        w_T, l_T = len(w_obs), len(l_obs)

        # Index advancing winner ticks by phase
        w_by_phase: dict[str, list[int]] = {"pre_grasp": [], "at_basket": [], "approach": [], "carry": []}
        for t in range(0, max(1, w_T - HORIZON), 5):
            disp = float(np.linalg.norm(w_obs[min(t + HORIZON, w_T - 1), :29] - w_obs[t, :29]))
            hand_disp = float(np.linalg.norm(w_obs[min(t + HORIZON, w_T - 1), 29:43] - w_obs[t, 29:43]))
            if disp >= 0.15 or hand_disp >= 0.25:
                w_by_phase[classify_phase(w_obs[t])].append(t)

        # Find stagnant / hesitating ticks in loser (excluding final 50 ticks if won)
        l_end = max(1, l_T - (60 if lose["won"] else HORIZON))
        l_stalls: list[tuple[str, int]] = []
        for t in range(15, l_end, 10):
            disp = float(np.linalg.norm(l_obs[min(t + HORIZON, l_T - 1), :29] - l_obs[t, :29]))
            ph = classify_phase(l_obs[t])
            if disp < 0.20 and ph in ("pre_grasp", "at_basket", "approach") and w_by_phase[ph]:
                l_stalls.append((ph, t))

        if l_stalls:
            chosen = rng.choice(len(l_stalls), size=min(args.max_pairs_per_scene, len(l_stalls)), replace=False)
            for ci in chosen:
                ph, lt = l_stalls[int(ci)]
                wt = int(rng.choice(w_by_phase[ph]))
                pairs_op.append(extract_obs_hist(w_obs, wt))
                pairs_ap.append(extract_act_chunk(w_act, wt))
                pairs_on.append(extract_obs_hist(l_obs, lt))
                pairs_an.append(extract_act_chunk(l_act, lt))
                pairs_w.append(1.5 if ph in ("pre_grasp", "at_basket") else 1.0)
                pairs_type.append(0)
                phase_pairs += 1

    # Save best fast winner for SFT anchor too
    saved_winner = False
    if fast_wins and args.save_winners:
        best_w = min(fast_wins, key=lambda r: r["ticks"])
        np.savez_compressed(
            args.out_dir / "winners" / f"{task}_p{idx}.npz",
            actions=best_w["actions"],
            states46=best_w["priv_obs"][:, :46],
            priv_obs=best_w["priv_obs"],
            spatial_seed=spatial,
            score=best_w["score"],
            static_frac=best_w["static_frac"],
            max_pause_s=best_w["max_pause_s"],
        )
        saved_winner = True

    return dict(
        idx=idx,
        k1_win=branches[0]["won"],
        any_win=any(r["won"] for r in branches),
        fell=any(r["fell"] for r in branches),
        saved_winner=saved_winner,
        exact_pairs=exact_pairs,
        phase_pairs=phase_pairs,
        op=pairs_op,
        ap=pairs_ap,
        on=pairs_on,
        an=pairs_an,
        w=pairs_w,
        ptype=pairs_type,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onnx", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--task", choices=ALL_TASKS, default="R04")
    p.add_argument("--start-index", type=int, default=100)
    p.add_argument("--episodes", type=int, default=240)
    p.add_argument("--k-branches", type=int, default=4)
    p.add_argument("--escape-branches", type=int, default=3)
    p.add_argument("--max-pairs-per-scene", type=int, default=16)
    p.add_argument("--fast-sf", type=float, default=0.22)
    p.add_argument("--fast-pause", type=float, default=1.2)
    p.add_argument("--slow-sf", type=float, default=0.30)
    p.add_argument("--slow-pause", type=float, default=1.6)
    p.add_argument("--max-ticks", type=int, default=2200)
    p.add_argument("--exec-steps", type=int, default=10)
    p.add_argument("--flow-steps", type=int, default=8)
    p.add_argument("--noise-scale", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-winners", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-config")
    args = p.parse_args()

    from locomani.bench.humanoiddojo.config import HumanoidDojoConfig

    args.eval_config = args.eval_config or HumanoidDojoConfig.eval_config
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_winners:
        (args.out_dir / "winners").mkdir(parents=True, exist_ok=True)

    t0 = perf_counter()
    jobs = [(args, args.task, i) for i in range(args.start_index, args.start_index + args.episodes)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(collect_scene, jobs))
    elapsed = perf_counter() - t0

    all_op, all_ap, all_on, all_an, all_w, all_pt = [], [], [], [], [], []
    for r in results:
        all_op.extend(r["op"])
        all_ap.extend(r["ap"])
        all_on.extend(r["on"])
        all_an.extend(r["an"])
        all_w.extend(r["w"])
        all_pt.extend(r["ptype"])

    if not all_op:
        raise RuntimeError("Collected 0 Flow-DPO preference pairs")

    pairs_path = args.out_dir / f"dpo_pairs_{args.task}.npz"
    np.savez_compressed(
        pairs_path,
        obs_pos=np.stack(all_op).astype(np.float32),
        act_pos=np.stack(all_ap).astype(np.float32),
        obs_neg=np.stack(all_on).astype(np.float32),
        act_neg=np.stack(all_an).astype(np.float32),
        pair_weight=np.asarray(all_w, dtype=np.float32),
        pair_type=np.asarray(all_pt, dtype=np.int8),
    )
    summary = dict(
        task=args.task,
        episodes=len(results),
        elapsed_s=round(elapsed, 1),
        k1_sr=sum(r["k1_win"] for r in results) / len(results),
        any_win_sr=sum(r["any_win"] for r in results) / len(results),
        fall_rate=sum(r["fell"] for r in results) / len(results),
        saved_fast_winners=sum(r["saved_winner"] for r in results),
        total_pairs=len(all_op),
        exact_state_pairs=sum(r["exact_pairs"] for r in results),
        matched_phase_pairs=sum(r["phase_pairs"] for r in results),
        pairs_path=str(pairs_path),
    )
    (args.out_dir / "collect_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
