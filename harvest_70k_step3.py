"""Step 3 Agent-Guided Whole-Body + Sub-Stage Ratchet Trajectory Harvester on Official checkpoint-70000.

Strictly runs ONLY on split="train_raw" (disjoint >=8mm from all 20 eval_official test scenes).
Upgrades over V5:
  1. Official-Scorer Driven Harvesting (OfficialJudge full success required, no premature Legacy cutoff).
  2. Sub-Stage Milestone Ratcheting (locks completed sub-stages via deepcopy(OfficialJudge) + env snapshot).
  3. Full Whole-Body Actuation: combines 100% empirical SONIC bend/reach residuals (pelvis forward pitch +10..16 deg
     with optional 16-tick premature-closure gate) + continuous T_perp alignment + short planar SLOW_WALK step bridges.
  4. Saves ONLY genuine failure-to-success rescued trajectories (interventions > 0 and official_success == True).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import copy
import gc
import hashlib
import json
import pickle
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
REF_DIR = MVP / "evals_v5_36tasks/e1e_70000_20261212"
sys.path.insert(0, str(MVP / "code"))
sys.path.insert(0, str(MVP / "code_v2"))
sys.path.insert(0, str(MVP / "code_v3"))
sys.path.insert(0, str(MVP / "code_v4"))
sys.path.insert(0, str(MVP / "code_v5_36tasks"))
sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(REF_DIR / "official"))
sys.path.insert(0, str(REF_DIR / "upstream"))
sys.path.append("/wuji-vefps-D/wuji-il/yijie/ws/code/loco/src")

import g1_sonic_config  # noqa: F401
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
from eval.sync_eval_mujoco_gr00t.scoring import checker_for

import locoman_36tasks_env
from locoman_36tasks_env import THIRTY_SIX_SPECS, LocoMan36TasksEnv, projected_gravity
from flow_steerer_6cat import Gr00tFlowSteerer
from sonic_latent_manifold import build_or_load_sonic_manifold, fsq_project_np
from scriptfree_6cat_runner import deterministic_stance_perturbation
from semantic_stance_actuator import synthesize_semantic_stance_bridge
from clean_trajectory_gate import trim_dead_stalls
from episode_rescue_agent_36tasks import EpisodeVisualRescueAgent36
from viability_critic_36tasks import PROP_HIST
# Re-pin upstream gr00t at index 0 in case episode_rescue_agent_36tasks prepended loco/src
if sys.path[0] != str(REF_DIR / "upstream"):
    sys.path.insert(0, str(REF_DIR / "upstream"))

RUNTIME_70K = MVP / "checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8"
WB_BASIS_NPZ = MVP / "rsi_70k_step2_20261214/wholebody_empirical_basis.npz"


def det_seed(*parts: Any) -> int:
    return int(hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:8], 16) % (2**31)


class OfficialJudge:
    def __init__(self, env: LocoMan36TasksEnv) -> None:
        self.checker = checker_for(env.task_id)(env.mjModel, hold_seconds=0.0)
        self.falls = 0
        self.stop: str | None = None
        self.stop_step: int | None = None
        self.r: dict[str, Any] = {}
        self.update(env)

    @property
    def completed_steps(self) -> int:
        return int(self.r.get("completed_steps", 0))

    @property
    def total_steps(self) -> int:
        return int(self.r.get("total_steps", 1))

    def clone(self) -> "OfficialJudge":
        ctx = getattr(self.checker, "ctx", None)
        memo = {id(ctx): ctx} if ctx is not None else {}
        return copy.deepcopy(self, memo=memo)

    def update(self, env: LocoMan36TasksEnv) -> None:
        if self.stop is not None:
            return
        d = env.mjData
        r = self.r = self.checker.evaluate(d, env.step_50hz * 0.02)
        if env.step_50hz == 0:
            return
        fell = (not getattr(self.checker, "handles_fall_detection", False)) and (
            float(d.xpos[env._pelvis_id, 2]) < 0.40 or float(d.xmat[env._pelvis_id, 8]) < 0.25
        )
        self.falls = (self.falls + 1) if fell else 0
        if r.get("failure"):
            self.stop = "task_failure"
            self.stop_step = int(env.step_50hz)
        elif r.get("success"):
            self.stop = "success"
            self.stop_step = int(env.step_50hz)
        elif self.falls >= 25:
            self.stop = "robot_fell"
            self.stop_step = int(env.step_50hz)
        elif env.step_50hz >= int(env.spec["max_steps_50hz"]):
            self.stop = "timeout"
            self.stop_step = int(env.step_50hz)


def apply_wb_residual(
    base_chunk40: np.ndarray,
    psi40: np.ndarray,
    scale: float,
    tperp_delta48: np.ndarray | None = None,
    delay_grasp_ticks: int = 0,
) -> np.ndarray:
    out = np.asarray(base_chunk40, dtype=np.float32).copy()[:40]
    tok = out[:, :64] + float(scale) * psi40[:40]
    if tperp_delta48 is not None:
        tok = tok + tperp_delta48[:40, :64]
    out[:, :64] = fsq_project_np(tok)
    if delay_grasp_ticks > 0:
        k = min(delay_grasp_ticks, len(out))
        out[:k, 64] = np.minimum(out[:k, 64], 0.12)
        out[:k, 65] = np.minimum(out[:k, 65], 0.12)
    return out


def propose_wholebody_candidates(
    *,
    env: LocoMan36TasksEnv,
    agent: EpisodeVisualRescueAgent36,
    manifold,
    wb_basis: dict[str, np.ndarray],
    base_flows: np.ndarray,
    anc_rgb_u8: np.ndarray,
    fail_rgb_u8: np.ndarray,
    meta_anc: dict[str, Any],
    cur_stage: int,
    total_stages: int,
    cf_reason: str,
) -> tuple[list[tuple[np.ndarray, str]], dict[str, Any]]:
    tid = env.task_id
    tcfg = agent.get_task_cfg(tid)
    prompts = tcfg["secondary_prompts"] if cur_stage > 0 else tcfg["primary_prompts"]
    g_anc = agent.ground_target(anc_rgb_u8, prompts)

    vlm_out = agent.query_vlm_diagnosis(
        task_prompt=THIRTY_SIX_SPECS[tid]["prompt"],
        anc_rgb_u8=anc_rgb_u8,
        fail_rgb_u8=fail_rgb_u8,
        g_anc=g_anc,
        meta_anc=meta_anc,
        cf_reason=cf_reason,
        in_workspace_mode=(cur_stage > 0),
    )

    ideal_cy = float(tcfg.get("ideal_cy", 0.50))
    if g_anc["visible"]:
        err_x = float(g_anc["cx"] - 0.50)
        err_y = float(ideal_cy - g_anc["cy"])
        dyaw_sam = float(np.clip(-28.0 * err_x, -16.0, 16.0))
        dy_sam = float(np.clip(-0.20 * err_x, -0.09, 0.09))
        if bool(tcfg.get("outward_door", False)) and cur_stage == 0 and tid != "Whole-Body-Coordination/task2":
            dx_sam = -0.08 if g_anc["cy"] > (ideal_cy + 0.04) else +0.075
        elif g_anc.get("y_max", 0.5) > 0.93:
            dx_sam = -0.09
        else:
            raw_dx = 0.52 * err_y
            if abs(raw_dx) < 0.075:
                raw_dx = 0.095 if err_y >= -0.02 else -0.085
            dx_sam = float(np.clip(raw_dx, -0.12, 0.13))
    else:
        dyaw_sam, dy_sam, dx_sam = 0.0, 0.0, (+0.10 if cur_stage > 0 else -0.085)

    vlm_dx = float(np.clip(float(vlm_out.get("dx_cm", 0.0)) * 0.01, -0.13, 0.13)) if isinstance(vlm_out.get("dx_cm"), (int, float)) else dx_sam
    vlm_dy = float(np.clip(float(vlm_out.get("dy_cm", 0.0)) * 0.01, -0.09, 0.09)) if isinstance(vlm_out.get("dy_cm"), (int, float)) else dy_sam
    vlm_yaw = float(np.clip(float(vlm_out.get("dyaw_deg", 0.0)), -16.0, 16.0)) if isinstance(vlm_out.get("dyaw_deg"), (int, float)) else dyaw_sam
    if abs(vlm_dx) < 0.02:
        vlm_dx = dx_sam

    dx_cmd = float(np.clip(0.75 * dx_sam + 0.25 * vlm_dx, -0.13, 0.14))
    dy_cmd = float(np.clip(0.78 * dy_sam + 0.22 * vlm_dy, -0.095, 0.095))
    dyaw_cmd = float(np.clip(0.78 * dyaw_sam + 0.22 * vlm_yaw, -16.5, 16.5))

    alpha_sem = agent.projector.project(
        dx_m=dx_cmd,
        dy_m=dy_cmd,
        dyaw_deg=dyaw_cmd,
        dz_m=(-0.05 if tcfg.get("needs_floor_squat") else 0.0),
        dpitch_deg=(8.0 if tcfg.get("needs_floor_squat") else 0.0),
        max_norm=2.50,
    )
    c_tperp = manifold.synthesize_steered_chunk_np(base_flows[0], alpha_sem)
    tperp_delta = c_tperp[:, :64] - manifold.pad_chunk_to_horizon(base_flows[0], manifold.horizon)[:, :64]

    # Infer active hand strictly from VLA chunk or 2D visual side (zero 3D oracle!)
    l_mean = float(np.mean(base_flows[0][:, 64]))
    r_mean = float(np.mean(base_flows[0][:, 65]))
    if l_mean > r_mean + 0.06 or (abs(l_mean - r_mean) <= 0.06 and g_anc["visible"] and g_anc["cx"] < 0.46):
        psi_side = wb_basis["psi_bend_left"]
        side_tag = "L"
    elif r_mean > l_mean + 0.06 or (abs(l_mean - r_mean) <= 0.06 and g_anc["visible"] and g_anc["cx"] > 0.54):
        psi_side = wb_basis["psi_bend_right"]
        side_tag = "R"
    else:
        psi_side = wb_basis["psi_bend_bi"]
        side_tag = "Bi"

    cands: list[tuple[np.ndarray, str]] = []

    anc_step = int(meta_anc.get("step", 0))
    if tid in ("Lower-Body-Control/task2", "Lower-Body-Control/task3"):
        psi_lp = wb_basis["psi_leg_push"]
        base60 = manifold.pad_chunk_to_horizon(base_flows[0], len(psi_lp)).copy()
        tperp_pad = np.zeros_like(base60[:, :64])
        tperp_pad[:40] = tperp_delta[:40, :64]
        base60[:, :64] = fsq_project_np(base60[:, :64] + psi_lp + tperp_pad)
        step_fwd = synthesize_semantic_stance_bridge(env, dx_m=max(0.14, dx_cmd), dy_m=dy_cmd, dyaw_deg=dyaw_cmd, squat_target_z=None, hold_upper_body=True)
        cands.append((base60, "wb_leg_kick_fwd"))
        cands.append((c_tperp[:40], "wb_tperp_fine"))
        cands.append((step_fwd[:38], "wb_planar_step_align"))

    elif cur_stage >= 1 and tid == "Whole-Body-Coordination/task2":
        psi_lp = wb_basis["psi_leg_push"]  # [60, 64] empirical SONIC lower-body drawer-kick/push delta
        base60 = manifold.pad_chunk_to_horizon(base_flows[0], len(psi_lp)).copy()
        base60[:, :64] = fsq_project_np(base60[:, :64] + 1.0 * psi_lp)
        walk_fwd = synthesize_semantic_stance_bridge(env, dx_m=0.22, dy_m=dy_cmd * 0.5, dyaw_deg=dyaw_cmd * 0.5, squat_target_z=None, hold_upper_body=True)
        c_push_arm = apply_wb_residual(base_flows[1], wb_basis["psi_push_fwd"], scale=0.85, tperp_delta48=tperp_delta)
        cands.append((base60, "wb_leg_kick_close_drawer"))
        cands.append((walk_fwd[:52], "wb_upright_walk_push_drawer"))
        cands.append((c_push_arm, "wb_empirical_push_close"))

    elif cur_stage >= 1 and tcfg["outward_door"] and cur_stage == total_stages - 1:
        c_push1 = apply_wb_residual(base_flows[0], wb_basis["psi_push_fwd"], scale=0.85, tperp_delta48=tperp_delta)
        cands.append((c_push1, "wb_empirical_push_close"))
        cands.append((c_tperp[:40], "wb_poststage_tperp"))
        cands.append((apply_wb_residual(base_flows[1], wb_basis["psi_push_fwd"], scale=1.10), "wb_empirical_push_strong"))

    elif tcfg["needs_floor_squat"]:
        delay_k = 16 if cur_stage == 0 else 0
        c_bend_delay = apply_wb_residual(base_flows[0], psi_side, scale=0.68, tperp_delta48=tperp_delta, delay_grasp_ticks=delay_k)
        cands.append((c_bend_delay, f"wb_bend_{side_tag}_delay{delay_k}"))
        try_opposite = side_tag != "Bi" and cur_stage == 0
        if try_opposite:
            opp_tag, opp_psi = ("R", wb_basis["psi_bend_right"]) if side_tag == "L" else ("L", wb_basis["psi_bend_left"])
            c_opp = apply_wb_residual(base_flows[1], opp_psi, scale=0.72, tperp_delta48=tperp_delta, delay_grasp_ticks=delay_k)
            cands.append((c_opp, f"wb_bend_{opp_tag}_delay{delay_k}"))
        if not try_opposite or anc_step >= 20:
            c_bend_deep = apply_wb_residual(base_flows[1], psi_side, scale=0.92)
            cands.append((c_bend_deep, f"wb_deep_bend_{side_tag}"))
        if anc_step < 20:
            step_align = synthesize_semantic_stance_bridge(env, dx_m=dx_cmd, dy_m=dy_cmd, dyaw_deg=dyaw_cmd, squat_target_z=None, hold_upper_body=True)
            cands.append((step_align[:34], "wb_planar_step_align"))
        elif not try_opposite:
            cands.append((c_tperp[:40], "wb_tperp_fine"))

    else:
        cands.append((c_tperp[:40], "wb_tperp_fine"))
        if anc_step < 20:
            step_align = synthesize_semantic_stance_bridge(env, dx_m=dx_cmd, dy_m=dy_cmd, dyaw_deg=dyaw_cmd, squat_target_z=None, hold_upper_body=True)
            cands.append((step_align[:34], "wb_planar_step_align"))
        c_reach = apply_wb_residual(base_flows[1], wb_basis["psi_push_fwd"], scale=0.55, tperp_delta48=tperp_delta)
        cands.append((c_reach, "wb_empirical_reach_fwd"))
        if anc_step >= 20:
            cands.append((apply_wb_residual(base_flows[2], psi_side, scale=0.50, tperp_delta48=tperp_delta), f"wb_mid_bend_{side_tag}"))

    diag = {
        "stage": cur_stage,
        "sam3_vis": bool(g_anc["visible"]),
        "sam3_prompt": g_anc.get("prompt", ""),
        "side": side_tag,
        "cmd": {"dx_m": round(dx_cmd, 3), "dy_m": round(dy_cmd, 3), "dyaw_deg": round(dyaw_cmd, 1)},
        "vlm_action": vlm_out.get("action", "fused"),
    }
    return cands, diag


def harvest_single_episode(
    *,
    env: LocoMan36TasksEnv,
    steerer: Gr00tFlowSteerer,
    manifold,
    wb_basis: dict[str, np.ndarray],
    agent: EpisodeVisualRescueAgent36,
    stance_offset: tuple[float, float, float] | None,
    policy_seed: int,
) -> dict[str, Any]:
    assert env.split == "train_raw", "FATAL: Interactive rescue harvesting is strictly limited to split=train_raw!"
    random.seed(policy_seed)
    np.random.seed(policy_seed)
    torch.manual_seed(policy_seed)

    obs = env.reset(stance_offset_xy_yaw=stance_offset, settle_ticks=30)
    init_snap = env.take_snapshot()
    judge = OfficialJudge(env)

    prop_deque: deque[np.ndarray] = deque(maxlen=PROP_HIST)
    for _ in range(PROP_HIST):
        prop_deque.append(env.get_zero_oracle_50hz_vec())

    stasis_deque: deque[tuple[np.ndarray, float, np.ndarray, float, float]] = deque(maxlen=125)
    snap_list: list[tuple[Any, OfficialJudge, int, np.ndarray, np.ndarray, dict[str, Any], int]] = []

    act_queue: deque[np.ndarray] = deque()
    steer_ticks_remaining = 0
    last_steer_end_step = -200
    rec_frames: list[dict[str, Any]] = []
    interventions: list[dict[str, Any]] = []

    best_stage = 0
    ratchet_snap_idx = 0
    stage_anchors_used = 0
    max_anchors_per_stage = 2
    total_anchors_used = 0
    max_total_anchors = 3
    branch_anchor = None
    branch_candidates: list[tuple[np.ndarray, str]] = []
    branch_cursor = 0
    cf_branches_attempted = 0
    sim_steps_consumed = 0
    post_success_hold = 0
    max_ep_steps = int(env.spec["max_steps_50hz"])
    ep_sim_budget = int(2.5 * max_ep_steps)
    branch_post_cap = int(0.78 * max_ep_steps)
    branch_start_step: int | None = None

    def record_snapshot(cur_obs: dict[str, Any] | None) -> None:
        if cur_obs is None:
            cur_obs = env.get_gr00t_obs()
        d = env.mjData
        _, tilt_d, _ = env.check_fall()
        meta_now = {
            "step": int(env.step_50hz),
            "p_xy": d.qpos[0:2].copy(),
            "p_z": float(d.qpos[2]),
            "w_vec": np.concatenate([d.xpos[env._lw_id] - d.xpos[env._pelvis_id], d.xpos[env._rw_id] - d.xpos[env._pelvis_id]]),
            "lhc": float(env.last_lhc),
            "rhc": float(env.last_rhc),
            "tilt": float(tilt_d),
        }
        snap_list.append((
            env.take_snapshot(),
            judge.clone(),
            len(rec_frames),
            cur_obs["_raw_ego_rgb"].copy(),
            np.stack(list(prop_deque), axis=0),
            meta_now,
            int(judge.completed_steps),
        ))

    record_snapshot(obs)
    done = False

    while not done:
        d = env.mjData
        p_xy = d.qpos[0:2].copy()
        p_z = float(d.qpos[2])
        w_vec = np.concatenate([d.xpos[env._lw_id] - d.xpos[env._pelvis_id], d.xpos[env._rw_id] - d.xpos[env._pelvis_id]])

        if steer_ticks_remaining == 0 and env.step_50hz > 0 and env.step_50hz % 5 == 0 and judge.stop is None:
            record_snapshot(obs)

        stasis_deque.append((p_xy, p_z, w_vec, float(env.last_lhc), float(env.last_rhc)))
        is_stalled = False
        if len(stasis_deque) >= 125 and env.step_50hz >= 145 and (env.step_50hz - last_steer_end_step) >= 115:
            p0, z0, w0, l0, r0 = stasis_deque[0]
            if (
                max(float(np.linalg.norm(px - p0)) for px, _, _, _, _ in stasis_deque) < 0.056
                and max(abs(pz - z0) for _, pz, _, _, _ in stasis_deque) < 0.048
                and max(float(np.linalg.norm(wv - w0)) for _, _, wv, _, _ in stasis_deque) < 0.055
                and max(max(abs(lh - l0), abs(rh - r0)) for _, _, _, lh, rh in stasis_deque) < 0.12
            ):
                is_stalled = True

        if len(act_queue) == 0:
            if obs is None:
                obs = env.get_gr00t_obs()
            chunks, _ = steerer.sample_flow_chunks(obs, num_particles=1, apply_fsq=False)
            for a in chunks[0, :10]:
                act_queue.append(a)

        action = act_queue.popleft()
        was_steered = steer_ticks_remaining > 0
        if steer_ticks_remaining > 0:
            steer_ticks_remaining -= 1
            if steer_ticks_remaining == 0:
                last_steer_end_step = int(env.step_50hz)

        rec_frames.append({
            "action66": action.copy().astype(np.float32),
            "is_steered": bool(was_steered),
        })

        # Fast-search optimization: only render EGL when VLA or snapshot needs RGB (~5-10x faster branch search!)
        need_rgb = (len(act_queue) == 0) or (steer_ticks_remaining == 1) or ((env.step_50hz + 1) % 5 == 0)
        obs, info, done_v5, reason_v5 = env.step(action, render_obs=need_rgb)
        sim_steps_consumed += 1
        prop_deque.append(env.get_zero_oracle_50hz_vec())
        judge.update(env)

        if judge.stop == "success":
            post_success_hold += 1
            if post_success_hold >= 5 or reason_v5 == "fall_down" or env.step_50hz >= max_ep_steps:
                done = True
                break
            continue

        if sim_steps_consumed >= ep_sim_budget:
            done = True
            break

        # Sub-Stage Milestone Ratcheting!
        if judge.completed_steps > best_stage and judge.stop is None and reason_v5 != "fall_down":
            best_stage = int(judge.completed_steps)
            record_snapshot(obs)
            ratchet_snap_idx = len(snap_list) - 1
            stage_anchors_used = 0
            branch_anchor = None
            branch_candidates = []
            branch_cursor = 0
            branch_start_step = None
            stasis_deque.clear()

        branch_timed_out = (branch_start_step is not None) and ((env.step_50hz - branch_start_step) >= branch_post_cap)
        fell_now = (reason_v5 == "fall_down") or (judge.stop == "robot_fell")
        failed_now = fell_now or (judge.stop in ("timeout", "task_failure")) or is_stalled or branch_timed_out

        if not failed_now:
            continue

        cf_reason = "fall_down" if fell_now else ("stance_deadlock" if is_stalled else str(judge.stop))
        if obs is None:
            obs = env.get_gr00t_obs()
        fail_rgb_now = obs["_raw_ego_rgb"].copy()

        if branch_anchor is None or branch_cursor >= len(branch_candidates):
            if (
                stage_anchors_used < max_anchors_per_stage
                and total_anchors_used < max_total_anchors
                and len(snap_list) > ratchet_snap_idx
            ):
                valid_n = len(snap_list)
                if best_stage > 0:
                    if stage_anchors_used == 0:
                        idx = min(valid_n - 1, ratchet_snap_idx + 1)
                    else:
                        idx = max(ratchet_snap_idx, valid_n - 14)
                else:
                    had_close = any(max(s[5]["lhc"], s[5]["rhc"]) > 0.35 for s in snap_list[ratchet_snap_idx:])
                    if stage_anchors_used == 0:
                        if had_close or cf_reason == "stance_deadlock":
                            close_idxs = [k for k in range(ratchet_snap_idx, valid_n) if max(snap_list[k][5]["lhc"], snap_list[k][5]["rhc"]) > 0.35]
                            if close_idxs:
                                idx = max(ratchet_snap_idx, close_idxs[0] - 8)
                            else:
                                idx = max(ratchet_snap_idx, valid_n - 14)
                        else:
                            idx = min(valid_n - 1, ratchet_snap_idx + 2)
                    else:
                        idx = min(valid_n - 1, ratchet_snap_idx + 2) if (had_close or cf_reason == "stance_deadlock") else max(ratchet_snap_idx, valid_n - 16)

                branch_anchor = snap_list[idx]
                snap_anc, judge_anc, rec_len, anc_rgb, anc_prop, anc_meta, anc_stage = branch_anchor
                stage_anchors_used += 1
                total_anchors_used += 1
                branch_cursor = 0

                obs_anc = env.restore_snapshot(snap_anc)
                judge = judge_anc.clone()
                base_flows, _ = steerer.sample_flow_chunks(obs_anc, num_particles=4, apply_fsq=False)
                branch_candidates, agent_diag = propose_wholebody_candidates(
                    env=env,
                    agent=agent,
                    manifold=manifold,
                    wb_basis=wb_basis,
                    base_flows=base_flows,
                    anc_rgb_u8=anc_rgb,
                    fail_rgb_u8=fail_rgb_now,
                    meta_anc=anc_meta,
                    cur_stage=anc_stage,
                    total_stages=judge.total_steps,
                    cf_reason=cf_reason,
                )
            else:
                done = True
                break

        if branch_anchor is not None and branch_cursor < len(branch_candidates):
            snap_anc, judge_anc, rec_len, anc_rgb, anc_prop, anc_meta, anc_stage = branch_anchor
            cand_seq, cand_label = branch_candidates[branch_cursor]
            branch_cursor += 1
            cf_branches_attempted += 1

            obs = env.restore_snapshot(snap_anc)
            judge = judge_anc.clone()
            best_stage = int(judge.completed_steps)
            branch_start_step = int(snap_anc.step_50hz)
            del rec_frames[rec_len:]
            while len(snap_list) > 1 and snap_list[-1][2] > rec_len:
                snap_list.pop()
            ratchet_snap_idx = min(ratchet_snap_idx, len(snap_list) - 1)

            prop_deque.clear()
            for row in anc_prop:
                prop_deque.append(row)
            stasis_deque.clear()
            post_success_hold = 0

            act_queue.clear()
            for a in cand_seq:
                act_queue.append(a)
            steer_ticks_remaining = len(cand_seq)
            last_steer_end_step = int(snap_anc.step_50hz)

            interventions.append({
                "anchor_step": int(snap_anc.step_50hz),
                "anchor_stage": int(anc_stage),
                "trigger": cf_reason,
                "label": cand_label,
                "try": branch_cursor,
                "ticks": len(cand_seq),
                "diag": agent_diag if branch_cursor == 1 and "agent_diag" in locals() else {},
            })
            done = False
        else:
            done = True

    off_succ = bool(judge.stop == "success")
    pure_succ = bool(off_succ and len(interventions) == 0)
    resc_succ = bool(off_succ and len(interventions) > 0)

    expected_len = int(round(0.55 * float(env.spec["max_steps_50hz"])))
    trim_info = {"raw_len": len(rec_frames), "clean_len": len(rec_frames), "removed_stall_frames": 0, "accepted": True}
    keep_frames = resc_succ
    full_50hz_frames: list[dict[str, Any]] | None = None
    if keep_frames:
        # Deterministic 50 Hz full-RGB replay ONLY for winning rescued trajectories!
        obs_rep = env.restore_snapshot(init_snap)
        jg_rep = OfficialJudge(env)
        rep_list: list[dict[str, Any]] = []
        for item_a in rec_frames:
            a66 = item_a["action66"]
            d_r = env.mjData
            rep_list.append({
                "ego_rgb": obs_rep["_raw_ego_rgb"].copy(),
                "state43": env.get_flat_state43().astype(np.float64),
                "eef14": np.concatenate(
                    [d_r.xpos[env._lw_id], d_r.xquat[env._lw_id], d_r.xpos[env._rw_id], d_r.xquat[env._rw_id]]
                ).astype(np.float64),
                "root_quat": d_r.qpos[3:7].copy().astype(np.float64),
                "proj_grav": projected_gravity(d_r.qpos[3:7]).astype(np.float64),
                "motion_token": a66[:64].copy().astype(np.float64),
                "lhc": float(a66[64]),
                "rhc": float(a66[65]),
                "is_steered": bool(item_a["is_steered"]),
            })
            obs_rep, _, _, _ = env.step(a66, render_obs=True)
            jg_rep.update(env)
        if jg_rep.stop != "success":
            keep_frames = False
        else:
            full_50hz_frames, trim_info = trim_dead_stalls(
                rep_list,
                max_len_ratio=1.80,
                expected_demo_len=max(260, expected_len),
            )
            if not trim_info["accepted"] or len(full_50hz_frames) < 45:
                keep_frames = False
                full_50hz_frames = None

    return {
        "task_id": env.task_id,
        "scene_idx": int(env.scene_idx),
        "official_success": off_succ,
        "pure_success": pure_succ,
        "rescued_success": resc_succ,
        "accepted_for_train": keep_frames,
        "official_score": float(judge.r.get("score", 0.0)),
        "official_max": float(judge.r.get("max_score", 1.0)),
        "best_stage_reached": int(max(best_stage, judge.completed_steps)),
        "steps_50hz": int(env.step_50hz),
        "sim_steps_consumed": int(sim_steps_consumed),
        "cf_branches_attempted": int(cf_branches_attempted),
        "win_label": interventions[-1]["label"] if resc_succ and interventions else "",
        "trim_info": trim_info,
        "interventions": interventions,
        "rec_frames": full_50hz_frames if keep_frames else None,
    }


def save_rescued_episode(out_dir: Path, tid: str, sc: int, suite: str, idx: int, rec_ep: list[dict[str, Any]], win_label: str) -> None:
    t_short = tid.replace("/", "_")
    mp4_path = out_dir / f"harvest_step3_{t_short}_s{sc:02d}_{suite}_{idx:04d}.mp4"
    pkl_path = out_dir / f"harvest_step3_{t_short}_s{sc:02d}_{suite}_{idx:04d}.pkl"
    imageio.mimsave(
        str(mp4_path),
        [f["ego_rgb"] for f in rec_ep],
        fps=50,
        codec="libx264",
        quality=8,
        macro_block_size=8,
    )
    clean_frames = []
    for f in rec_ep:
        fc = dict(f)
        fc.pop("ego_rgb", None)
        clean_frames.append(fc)
    lhc_mean = float(np.mean([f["lhc"] for f in clean_frames]))
    rhc_mean = float(np.mean([f["rhc"] for f in clean_frames]))
    with open(pkl_path, "wb") as pf:
        pickle.dump(
            {
                "task_id": tid,
                "scene_idx": sc,
                "suite": suite,
                "win_label": win_label,
                "active_hand": "L" if lhc_mean > rhc_mean + 0.08 else ("R" if rhc_mean > lhc_mean + 0.08 else "Bi"),
                "rec_frames": clean_frames,
                "mp4_path": str(mp4_path),
            },
            pf,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job-queue")
    mode.add_argument("--task" "-id")
    ap.add_argument("--scenes", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17")
    ap.add_argument("--suites", default="nominal,perturbed")
    ap.add_argument("--out-dir")
    ap.add_argument("--disable-vlm", action="store_true")
    args = ap.parse_args()

    if args.job_queue:
        jobs = [entry.split(":", 2) for entry in args.job_queue.split(";")]
    else:
        if args.out_dir is None:
            ap.error("--task" "-id requires --out-dir")
        jobs = [(args.task_id, args.scenes, args.out_dir)]

    wb_npz = np.load(WB_BASIS_NPZ)
    wb_basis = {k: wb_npz[k].astype(np.float32) for k in wb_npz.files}
    manifold = build_or_load_sonic_manifold(MVP / "checkpoints/sonic_manifold_basis.npz")
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.UNITREE_G1_SONIC,
        model_path=str(RUNTIME_70K),
        device="cuda:0",
    )
    steerer = Gr00tFlowSteerer(policy, manifold=manifold)
    agent = EpisodeVisualRescueAgent36(sam3_port=18832, vlm_device="cuda:0", enable_vlm=(not args.disable_vlm))
    suite_list = [x.strip() for x in args.suites.split(",") if x.strip()]

    cache_dir = locoman_36tasks_env.MJB_CACHE_36_DIR
    for tid, scenes, out_dir in jobs:
        # The shared task1 cache lacks the scorer's hand-truck board. Use the
        # compatible train_raw scene 1 model with each scene's own init_qpos.
        locoman_36tasks_env.MJB_CACHE_36_DIR = Path(__file__).parent if tid == "Bimanual-Coordination/task1" else cache_dir
        out_dir = Path(out_dir)
        rescued_dir = out_dir / "rescued"
        rescued_dir.mkdir(parents=True, exist_ok=True)
        metrics_jsonl = out_dir / "metrics.jsonl"

        done_keys: set[tuple[int, str]] = set()
        saved_count = len(list(rescued_dir.glob("harvest_step3_*.pkl")))
        if metrics_jsonl.exists():
            for ln in metrics_jsonl.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    done_keys.add((int(r["scene_idx"]), str(r["suite"])))

        print(f"[HarvestStep3] Task={tid} | VLM_HTTP={agent.vlm_http_url} | scenes={scenes}", flush=True)

        scene_list = list(map(int, scenes.split(",")))

        try:
            for sc in scene_list:
                for suite in suite_list:
                    if (sc, suite) in done_keys:
                        continue
                    t0 = time.time()
                    offset = deterministic_stance_perturbation(sc, pert_seed=0, pert_scale=1.0) if suite == "perturbed" else None
                    pseed = det_seed("step3_harvest_70k", tid, sc, suite)
                    env = LocoMan36TasksEnv(tid, scene_idx=sc, split="train_raw", render_dual=False)
                    res = harvest_single_episode(
                        env=env,
                        steerer=steerer,
                        manifold=manifold,
                        wb_basis=wb_basis,
                        agent=agent,
                        stance_offset=offset,
                        policy_seed=pseed,
                    )
                    env.close()
                    gc.collect()
                    rec_ep = res.pop("rec_frames")
                    res["suite"] = suite
                    res["wall_s"] = round(time.time() - t0, 2)

                    if res["accepted_for_train"] and rec_ep is not None:
                        save_rescued_episode(rescued_dir, tid, sc, suite, saved_count, rec_ep, res["win_label"])
                        saved_count += 1

                    with metrics_jsonl.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps(res, ensure_ascii=False) + "\n")

                    print(
                        f"[HarvestStep3] {tid:32s} s{sc:02d} {suite:9s} -> off={str(res['official_success']):5s} "
                        f"(pure={str(res['pure_success']):5s}, resc={str(res['rescued_success']):5s}, saved={str(res['accepted_for_train']):5s}) "
                        f"stage={res['best_stage_reached']}/{int(res['official_max'])} win={res['win_label'] or '-':24s} "
                        f"cf={res['cf_branches_attempted']} ({res['wall_s']:.1f}s)",
                        flush=True,
                    )
        finally:
            locoman_36tasks_env._cleanup_cached_renderers_36()

        print(f"[HarvestStep3] DONE {tid}! Total saved clean rescued episodes: {saved_count}", flush=True)


if __name__ == "__main__":
    main()
