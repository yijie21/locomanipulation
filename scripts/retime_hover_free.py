"""Physics-verified quasi-static hover compression (arc-length / progress retiming).

Compresses low-progress hovering segments in 50 Hz SONIC trajectories via smooth time-warping
while preserving 1.0x speed during bipedal locomotion, fast object motion, and the final
post-release stability hold, then replays every retimed trajectory closed-loop in 500 Hz
MuJoCo physics to keep only verified 100.0-score, 0-fall trajectories.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np


def max_contiguous_pause_sec(states46: np.ndarray, threshold: float = 0.008, fps: float = 50.0, tail_skip: int = 50) -> float:
    """Longest contiguous static body run (seconds), excluding the mandatory post-release hold tail."""
    arr = np.asarray(states46, dtype=np.float32)
    if len(arr) <= 2:
        return 0.0
    changes = np.linalg.norm(np.diff(arr[:, :29], axis=0), axis=1)
    if tail_skip > 0 and len(changes) > tail_skip:
        changes = changes[:-tail_skip]
    is_st = changes < threshold
    best = cur = 0
    for v in is_st:
        if v:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best / fps)


def compute_hover_rate(
    priv_obs: np.ndarray,
    *,
    hover_speedup: float = 2.5,
    protect_tail_ticks: int = 70,
    pelvis_vel_max: float = 0.08,
    box_vel_max: float = 0.12,
    body_delta_max: float = 0.014,
    hand_delta_max: float = 0.035,
    smooth_window: int = 15,
) -> np.ndarray:
    """Compute per-tick smooth playback rate >= 1.0 (1.0 in dynamic segments, up to hover_speedup in hover)."""
    obs = np.asarray(priv_obs, dtype=np.float32)
    n = len(obs)
    if n <= 2 or hover_speedup <= 1.0:
        return np.ones(n, dtype=np.float64)

    v_body = np.zeros(n, dtype=np.float32)
    v_hand = np.zeros(n, dtype=np.float32)
    v_body[:-1] = np.linalg.norm(np.diff(obs[:, :29], axis=0), axis=1)
    v_hand[:-1] = np.linalg.norm(np.diff(obs[:, 29:43], axis=0), axis=1)
    v_body[-1] = v_body[-2]
    v_hand[-1] = v_hand[-2]

    # priv_obs80: [47:50] pelvis_linvel, [56:59] box_linvel
    v_pelvis = np.linalg.norm(obs[:, 47:50], axis=1)
    v_box = np.linalg.norm(obs[:, 56:59], axis=1)

    is_hover = (
        (v_pelvis < pelvis_vel_max)
        & (v_box < box_vel_max)
        & (v_body < body_delta_max)
        & (v_hand < hand_delta_max)
    )
    if protect_tail_ticks > 0:
        is_hover[max(0, n - protect_tail_ticks) :] = False

    raw_rate = np.where(is_hover, float(hover_speedup), 1.0)
    if smooth_window > 1 and n >= smooth_window:
        pad = smooth_window // 2
        kernel = np.ones(smooth_window, dtype=np.float64) / smooth_window
        padded = np.pad(raw_rate, (pad, pad), mode="edge")
        rate = np.convolve(padded, kernel, mode="valid")[:n]
    else:
        rate = raw_rate
    if protect_tail_ticks > 0:
        rate[max(0, n - protect_tail_ticks) :] = 1.0
    return np.clip(rate, 1.0, float(hover_speedup))


def retime_actions(actions: np.ndarray, priv_obs: np.ndarray, hover_speedup: float = 2.5, **kwargs) -> np.ndarray:
    """Smoothly time-warp a 78D SONIC action trajectory through quasi-static hover segments."""
    act = np.asarray(actions, dtype=np.float32)
    n = len(act)
    if n <= 2 or hover_speedup <= 1.0:
        return act.copy()
    rate = compute_hover_rate(priv_obs, hover_speedup=hover_speedup, **kwargs)
    dt_out = 1.0 / rate[:-1]
    out_t = np.concatenate([[0.0], np.cumsum(dt_out)])
    new_n = max(2, int(np.floor(out_t[-1])) + 1)
    src_t = np.interp(np.arange(new_n, dtype=np.float64), out_t, np.arange(n, dtype=np.float64))
    idx0 = np.floor(src_t).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, n - 1)
    alpha = (src_t - idx0).astype(np.float32)[:, None]
    return ((1.0 - alpha) * act[idx0] + alpha * act[idx1]).astype(np.float32)


def replay_and_verify(job):
    from priv_features import (
        build_state46_indices,
        compute_static_frac,
        environment,
        extract_live_priv_obs80,
        verify_official_success,
    )
    from probe_route_b_human_retarget import fell

    args, fp_str = job
    fp = Path(fp_str)
    with np.load(fp) as w:
        orig_actions = np.asarray(w["actions"], dtype=np.float32)
        orig_obs = np.asarray(w["priv_obs"], dtype=np.float32)
        spatial_seed = int(w["spatial_seed"])
        orig_sf = float(w["static_frac"]) if "static_frac" in w else compute_static_frac(orig_obs[:, :46])
    orig_T = len(orig_actions)
    orig_pause = max_contiguous_pause_sec(orig_obs[:, :46])

    env = environment(args.task, args.eval_config, args.max_ticks)

    best = None
    for warp in args.warps:
        cand_actions = retime_actions(orig_actions, orig_obs, hover_speedup=warp)
        if len(cand_actions) >= orig_T - 10 and warp > 1.0:
            continue
        env.reset(spatial_seed=spatial_seed)
        indices = build_state46_indices(env.adapter.names, env.adapter.qa)
        goal = env.view.goal()
        prev = None
        history, exec_actions = [], []
        fallen = False
        # Replay retimed actions + up to 80 trailing hold ticks so official 1s release timer completes cleanly.
        total_steps = min(args.max_ticks, len(cand_actions) + 80)
        for tick in range(total_steps):
            obs, prev = extract_live_priv_obs80(env, indices, args.task, goal["pos"], goal["surface_z"], prev)
            history.append(obs)
            action = cand_actions[min(tick, len(cand_actions) - 1)]
            exec_actions.append(action)
            try:
                progress = env.step_50hz(action)
            except RuntimeError as exc:
                if "Simulation reset detected" not in str(exc):
                    raise
                fallen = True
                break
            fallen = fell(env.view.pelvis())
            if fallen or progress["success"]:
                break
        won, score = (False, 0.0) if fallen else verify_official_success(env)
        if not won:
            continue
        states = np.asarray(history, dtype=np.float32)[:, :46]
        new_sf = compute_static_frac(states)
        new_pause = max_contiguous_pause_sec(states)
        best = dict(
            actions=np.asarray(exec_actions, dtype=np.float32),
            states46=states,
            priv_obs=np.asarray(history, dtype=np.float32),
            spatial_seed=spatial_seed,
            score=score,
            static_frac=new_sf,
            max_pause_s=new_pause,
            orig_T=orig_T,
            orig_sf=orig_sf,
            orig_pause_s=orig_pause,
            warp=float(warp),
        )
        break  # warps ordered aggressive -> conservative; take fastest verified 100.0 winner

    if best is None:
        # Fallback: keep original ONLY if it already satisfies strict fluency & pause caps
        if orig_sf <= args.max_keep_sf and orig_pause <= args.max_keep_pause:
            best = dict(
                actions=orig_actions,
                states46=orig_obs[:, :46].astype(np.float32),
                priv_obs=orig_obs,
                spatial_seed=spatial_seed,
                score=100.0,
                static_frac=orig_sf,
                max_pause_s=orig_pause,
                orig_T=orig_T,
                orig_sf=orig_sf,
                orig_pause_s=orig_pause,
                warp=1.0,
            )
        else:
            return dict(stem=fp.stem, kept=False, orig_T=orig_T, orig_sf=orig_sf, orig_pause_s=orig_pause)

    out_path = args.out_dir / "winners" / f"{fp.stem}.npz"
    np.savez_compressed(out_path, **best)
    return dict(
        stem=fp.stem,
        kept=True,
        warp=best["warp"],
        orig_T=orig_T,
        new_T=len(best["actions"]),
        orig_sf=orig_sf,
        new_sf=best["static_frac"],
        orig_pause_s=orig_pause,
        new_pause_s=best["max_pause_s"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--winners-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--task", default="R04")
    p.add_argument("--warps", nargs="+", type=float, default=[3.5, 2.5, 1.8])
    p.add_argument("--max-keep-sf", type=float, default=0.22)
    p.add_argument("--max-keep-pause", type=float, default=1.2)
    p.add_argument("--max-ticks", type=int, default=2600)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--eval-config")
    args = p.parse_args()

    from locomani.bench.humanoiddojo.config import HumanoidDojoConfig

    args.eval_config = args.eval_config or HumanoidDojoConfig.eval_config
    (args.out_dir / "winners").mkdir(parents=True, exist_ok=True)

    # Deduplicate by stem across winners dirs
    seen = {}
    for wd in args.winners_dirs:
        for fp in sorted(wd.glob(f"{args.task}_*.npz")):
            seen.setdefault(fp.stem, str(fp))
    files = list(seen.values())
    if not files:
        raise FileNotFoundError(f"No {args.task}_*.npz winners found in {args.winners_dirs}")

    t0 = perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(replay_and_verify, [(args, f) for f in files]))
    elapsed = perf_counter() - t0

    kept = [r for r in rows if r["kept"]]
    warped = [r for r in kept if r["warp"] > 1.0]
    summary = dict(
        task=args.task,
        n_input=len(rows),
        n_kept=len(kept),
        n_warped_verified=len(warped),
        elapsed_s=round(elapsed, 1),
        orig_T_med=float(np.median([r["orig_T"] for r in kept])) if kept else 0.0,
        new_T_med=float(np.median([r["new_T"] for r in kept])) if kept else 0.0,
        orig_sf_med=float(np.median([r["orig_sf"] for r in kept])) if kept else 0.0,
        new_sf_med=float(np.median([r["new_sf"] for r in kept])) if kept else 0.0,
        orig_pause_med_s=float(np.median([r["orig_pause_s"] for r in kept])) if kept else 0.0,
        new_pause_med_s=float(np.median([r["new_pause_s"] for r in kept])) if kept else 0.0,
        new_pause_p90_s=float(np.percentile([r["new_pause_s"] for r in kept], 90)) if kept else 0.0,
    )
    (args.out_dir / "retime_summary.json").write_text(json.dumps(dict(summary=summary, episodes=rows), indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
