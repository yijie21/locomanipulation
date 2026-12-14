"""Full 36-Task Agent-Guided Continuous Manifold RSI Runner & Official Blind Evaluator.

Enforces 100% Zero-Leakage & Strictly On-Manifold Protocol:
  - Interactive rescue mode ("agent_harvest") is STRICTLY restricted to split="train_raw"
    (disjoint 3D scenes >= 8mm from all 20 official eval scenes).
  - Test-time blind evaluation ("online_manifold_vphi", "baseline") runs on split="eval_official"
    with ZERO Agent calls, ZERO SAM 3, ZERO planner, and ZERO simulator rewinds.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import onnxruntime as _ort
_orig_ort_init = _ort.InferenceSession.__init__
def _capped_ort_init(self, path_or_bytes, sess_options=None, providers=None, **kwargs):
    if sess_options is None:
        sess_options = _ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    sess_options.inter_op_num_threads = 1
    return _orig_ort_init(self, path_or_bytes, sess_options=sess_options, providers=providers, **kwargs)
_ort.InferenceSession.__init__ = _capped_ort_init

import argparse
import json
import pickle
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
sys.path.insert(0, str(MVP / "code_v5_36tasks"))
sys.path.insert(0, str(MVP / "code_v4"))
sys.path.insert(0, str(MVP / "code_v3"))
sys.path.insert(0, str(MVP / "code_v2"))
sys.path.insert(0, str(MVP / "code"))

import locoman_modality_config  # noqa: F401
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy

from clean_trajectory_gate import trim_dead_stalls
from episode_rescue_agent_36tasks import EpisodeVisualRescueAgent36
from flow_steerer_6cat import Gr00tFlowSteerer
from locoman_36tasks_env import (
    ALL_36_TASKS,
    THIRTY_SIX_SPECS,
    LocoMan36Snapshot,
    LocoMan36TasksEnv,
    projected_gravity,
)
from scriptfree_6cat_runner import deterministic_stance_perturbation
from sonic_latent_manifold import SonicTangentManifold, build_or_load_sonic_manifold
from viability_critic_36tasks import (
    CRITIC_HORIZON,
    PROP_HIST,
    DifferentiableViabilityCritic36,
    pad_or_trim_40_np,
    preprocess_ego_thumb,
    summarize_action_chunk40_np,
)


def run_single_episode_36(
    *,
    env: LocoMan36TasksEnv,
    steerer: Gr00tFlowSteerer,
    manifold: SonicTangentManifold,
    mode: str,
    stance_offset: tuple[float, float, float] | None,
    pert_seed: int = 0,
    critic: DifferentiableViabilityCritic36 | None = None,
    agent: EpisodeVisualRescueAgent36 | None = None,
    critic_device: str = "cuda:0",
    flow_guidance_scale: float = 0.14,
    collect_buffers: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    obs = env.reset(stance_offset_xy_yaw=stance_offset, settle_ticks=30)

    prop_deque: deque[np.ndarray] = deque(maxlen=PROP_HIST)
    for _ in range(PROP_HIST):
        prop_deque.append(env.get_zero_oracle_50hz_vec())

    stasis_deque: deque[tuple[np.ndarray, float, np.ndarray, float, float]] = deque(maxlen=135)
    snap_list: list[tuple[LocoMan36Snapshot, int, np.ndarray, np.ndarray, np.ndarray, dict[str, Any], bool]] = []
    ever_engaged_pure = False

    act_queue: deque[np.ndarray] = deque()
    steer_ticks_remaining = 0
    last_steer_end_step = -200
    interventions: list[dict[str, Any]] = []
    used_alphas: list[np.ndarray] = []

    is_cf_mode = mode == "agent_harvest"
    branch_anchor = None
    prev_anchor_idx = -1
    branch_candidates: list[tuple[np.ndarray, np.ndarray | None, str]] = []
    branch_cursor = 0
    anchors_used = 0
    max_anchors = 2
    anchor_neg_feats: list[np.ndarray] = []
    active_cand_feat: np.ndarray | None = None
    pending_is_dyn: float = 0.0
    cf_branches_attempted = 0
    sim_steps_consumed = 0

    rec_frames: list[dict[str, Any]] = []
    branch_critic_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []

    v_dyn_live = 0.92
    v_prog_live = 0.88
    cliff_hold = 0
    done = False
    outcome = "running"
    max_ep_steps = int(env.spec["max_steps_50hz"])
    expected_demo_len = max(280, int(0.60 * max_ep_steps))
    branch_start_step: int | None = None
    branch_post_cap = max(500, int(0.55 * max_ep_steps))
    ep_sim_budget = max(2900, int(2.35 * max_ep_steps))
    min_stasis_online = min(265, max(185, int(0.35 * max_ep_steps)))

    def flush_branch_to_critic(branch_outcome: str, end_step: int) -> None:
        if collect_buffers is None:
            return
        fell_branch = branch_outcome == "fall_down"
        succ_branch = branch_outcome == "success"
        early_miss = (not succ_branch) and (anchors_used == 0) and (not ever_engaged_pure)
        for thumb, phist, afeat, s_idx in branch_critic_steps:
            yd = 0.0 if (fell_branch and (end_step - s_idx) <= 85) else 1.0
            if succ_branch:
                yp = 1.0
            elif (end_step - s_idx) <= 180 or (early_miss and s_idx <= 45):
                yp = 0.0
            else:
                yp = 0.5
            if yp != 0.5 or yd == 0.0:
                collect_buffers["imgs"].append(thumb)
                collect_buffers["props"].append(phist)
                collect_buffers["acts"].append(afeat)
                collect_buffers["y_dyn"].append(yd)
                collect_buffers["y_prog"].append(0.0 if yp == 0.5 else yp)
        branch_critic_steps.clear()

    while not done:
        d = env.mjData
        _, tilt_deg, roll_deg = env.check_fall()
        omega = float(np.linalg.norm(d.qvel[3:6]))
        p_xy = d.qpos[0:2].copy()
        p_z = float(d.qpos[2])
        w_vec = np.concatenate([d.xpos[env._lw_id] - d.xpos[env._pelvis_id], d.xpos[env._rw_id] - d.xpos[env._pelvis_id]])

        if is_cf_mode and anchors_used == 0 and steer_ticks_remaining == 0 and env.step_50hz % 5 == 0:
            if obs is None:
                obs = env.get_gr00t_obs()
            meta_now = {
                "step": int(env.step_50hz),
                "p_xy": p_xy,
                "p_z": p_z,
                "w_vec": w_vec,
                "lhc": float(env.last_lhc),
                "rhc": float(env.last_rhc),
                "tilt": float(tilt_deg),
            }
            snap_list.append((
                env.take_snapshot(),
                len(rec_frames),
                obs["_raw_ego_rgb"].copy(),
                preprocess_ego_thumb(obs["_raw_ego_rgb"]),
                np.stack(list(prop_deque), axis=0),
                meta_now,
                bool(ever_engaged_pure),
            ))

        stasis_deque.append((p_xy, p_z, w_vec, env.last_lhc, env.last_rhc))

        imu_cliff = (
            tilt_deg >= 63.0
            or (tilt_deg >= 54.0 and omega >= 1.85)
            or abs(roll_deg) >= 28.5
            or omega >= 3.6
        )
        cliff_hold = (cliff_hold + 1) if imu_cliff else 0

        is_stalled = False
        min_stasis_step = 155 if is_cf_mode else min_stasis_online
        if len(stasis_deque) >= 135 and env.step_50hz >= min_stasis_step and (env.step_50hz - last_steer_end_step) >= 135:
            p0, z0, w0, l0, r0 = stasis_deque[0]
            max_p_disp = max(float(np.linalg.norm(px - p0)) for px, _, _, _, _ in stasis_deque)
            max_z_disp = max(abs(pz - z0) for _, pz, _, _, _ in stasis_deque)
            max_w_disp = max(float(np.linalg.norm(wv - w0)) for _, _, wv, _, _ in stasis_deque)
            max_h_disp = max(max(abs(lh - l0), abs(rh - r0)) for _, _, _, lh, rh in stasis_deque)
            if max_p_disp < 0.062 and max_z_disp < 0.052 and max_w_disp < 0.058 and max_h_disp < 0.12:
                is_stalled = True

        # --- TEST-TIME ONLINE MANIFOLD + V_PHI (ZERO AGENT, ZERO REWIND!) ---
        if mode == "online_manifold_vphi" and steer_ticks_remaining == 0 and (env.step_50hz - last_steer_end_step) >= 80:
            prop_arr = np.stack(list(prop_deque), axis=0)
            if len(act_queue) == 0:
                if obs is None:
                    obs = env.get_gr00t_obs()
                _stressed = (env.step_50hz <= 150 or is_stalled or tilt_deg >= 34.0 or abs(roll_deg) >= 17.0 or omega >= 1.75)
                _, f_info = steerer.sample_flow_chunks(
                    obs,
                    num_particles=(4 if (_stressed and critic is not None and flow_guidance_scale > 0.0) else (2 if critic is not None else 1)),
                    critic=critic,
                    ego_rgb_u8=obs["_raw_ego_rgb"],
                    prop_hist_16=prop_arr,
                    flow_guidance_scale=(flow_guidance_scale if (_stressed and critic is not None) else 0.0),
                    apply_fsq=False,
                )
                chunk40 = f_info["best_chunk"]
                v_dyn_live, v_prog_live = f_info["best_v_dyn"], f_info["best_v_prog"]
                for a in chunk40[:10]:
                    act_queue.append(a)

            need_imu_check = critic is not None and len(act_queue) > 0 and (tilt_deg >= 40.0 or abs(roll_deg) >= 20.0 or omega >= 2.2)
            if need_imu_check:
                if obs is None:
                    obs = env.get_gr00t_obs()
                rem_arr = pad_or_trim_40_np(np.stack(list(act_queue), axis=0))
                vd_arr, vp_arr = critic.predict_probs(obs["_raw_ego_rgb"], prop_arr, [rem_arr], device=critic_device)
                v_dyn_live, v_prog_live = float(vd_arr[0]), float(vp_arr[0])

            if critic is not None and (
                cliff_hold >= 2
                or (v_dyn_live < 0.34 and ((tilt_deg >= 52.0 and omega >= 1.65) or abs(roll_deg) >= 25.0 or omega >= 2.5))
            ):
                if obs is None:
                    obs = env.get_gr00t_obs()
                cliff_hold = 0
                rem_arr = pad_or_trim_40_np(np.stack(list(act_queue), axis=0)) if len(act_queue) > 0 else np.zeros((40, 66), dtype=np.float32)
                cbf_res = critic.project_50hz_latent_cbf(
                    ego_rgb_u8=obs["_raw_ego_rgb"],
                    prop_hist_16=prop_arr,
                    rem_chunk=rem_arr,
                    manifold=manifold,
                    device=critic_device,
                )
                cbf_seq = cbf_res["cbf_chunk"]
                v_dyn_live, v_prog_live = cbf_res["v_dyn_after"], cbf_res["v_prog_after"]
                act_queue.clear()
                for a in cbf_seq:
                    act_queue.append(a)
                steer_ticks_remaining = len(cbf_seq)
                interventions.append({"step": env.step_50hz, "trigger": "latent_cbf_50hz", "v_dyn": round(v_dyn_live, 3)})

            elif is_stalled and len(interventions) < 3 and critic is not None:
                if obs is None:
                    obs = env.get_gr00t_obs()
                stasis_deque.clear()
                chunks_6, f6_info = steerer.sample_flow_chunks(
                    obs,
                    num_particles=6,
                    critic=critic,
                    ego_rgb_u8=obs["_raw_ego_rgb"],
                    prop_hist_16=prop_arr,
                    flow_guidance_scale=max(0.22, flow_guidance_scale * 1.5),
                    apply_fsq=False,
                )
                nom_v_score = float(f6_info["best_v_dyn"] * f6_info["best_v_prog"])
                tan_res = critic.optimize_tangent_steering(
                    ego_rgb_u8=obs["_raw_ego_rgb"],
                    prop_hist_16=prop_arr,
                    base_flow_chunks=chunks_6,
                    manifold=manifold,
                    prev_alphas=used_alphas,
                    num_particles=24,
                    grad_steps=18,
                    seed=env.task_index * 101 + env.scene_idx * 37 + len(interventions),
                    device=critic_device,
                )
                tan_v_score = float(tan_res["best_v_dyn"] * tan_res["best_v_prog"])
                if tan_v_score > nom_v_score + 0.055:
                    s_seq = tan_res["best_chunk"]
                    used_alphas.append(tan_res["best_alpha"])
                    act_queue.clear()
                    for a in s_seq:
                        act_queue.append(a)
                    steer_ticks_remaining = len(s_seq)
                    interventions.append({"step": env.step_50hz, "trigger": "manifold_tangent_grad"})

        if len(act_queue) == 0:
            if obs is None:
                obs = env.get_gr00t_obs()
            prop_arr = np.stack(list(prop_deque), axis=0)
            if mode == "online_manifold_vphi" and critic is not None:
                _stressed2 = (env.step_50hz <= 150 or is_stalled or tilt_deg >= 34.0 or abs(roll_deg) >= 17.0 or omega >= 1.75)
                _, f_info = steerer.sample_flow_chunks(
                    obs,
                    num_particles=(4 if (_stressed2 and flow_guidance_scale > 0.0) else 2),
                    critic=critic,
                    ego_rgb_u8=obs["_raw_ego_rgb"],
                    prop_hist_16=prop_arr,
                    flow_guidance_scale=(flow_guidance_scale if _stressed2 else 0.0),
                    apply_fsq=False,
                )
                chunk40 = f_info["best_chunk"]
            else:
                chunks_1, _ = steerer.sample_flow_chunks(obs, num_particles=1, apply_fsq=False)
                chunk40 = chunks_1[0]

            if collect_buffers is not None and steer_ticks_remaining == 0:
                branch_critic_steps.append((
                    preprocess_ego_thumb(obs["_raw_ego_rgb"]),
                    prop_arr,
                    summarize_action_chunk40_np(chunk40),
                    env.step_50hz,
                ))
            for a in chunk40[:10]:
                act_queue.append(a)

        act66 = act_queue.popleft()
        is_steered_tick = steer_ticks_remaining > 0
        if steer_ticks_remaining > 0:
            steer_ticks_remaining -= 1
            if steer_ticks_remaining == 0:
                last_steer_end_step = env.step_50hz

        d = env.mjData
        if is_cf_mode:
            if obs is None:
                obs = env.get_gr00t_obs()
            rec_frames.append({
                "ego_rgb": obs["_raw_ego_rgb"].copy(),
                "state43": env.get_flat_state43().astype(np.float64),
                "eef14": np.concatenate(
                    [d.xpos[env._lw_id], d.xquat[env._lw_id], d.xpos[env._rw_id], d.xquat[env._rw_id]]
                ).astype(np.float64),
                "root_quat": d.qpos[3:7].copy().astype(np.float64),
                "proj_grav": projected_gravity(d.qpos[3:7]).astype(np.float64),
                "motion_token": act66[:64].copy().astype(np.float64),
                "lhc": float(act66[64]),
                "rhc": float(act66[65]),
                "is_steered": is_steered_tick,
            })

        # Fast-eval optimization: skip intermediate 50Hz EGL renders when act_queue still has actions during blind eval!
        need_render = is_cf_mode or (len(act_queue) == 0)
        obs, info, done, outcome = env.step(act66, render_obs=need_render)
        sim_steps_consumed += 1
        if is_cf_mode and not done:
            if branch_start_step is not None and (env.step_50hz - branch_start_step) >= branch_post_cap:
                done = True
                outcome = "timeout"
            elif sim_steps_consumed >= ep_sim_budget:
                done = True
                outcome = "timeout"
        if anchors_used == 0 and info.get("ever_engaged", False):
            ever_engaged_pure = True
        prop_deque.append(env.get_zero_oracle_50hz_vec())

        # --- OFFLINE TRAIN_RAW AGENT-GUIDED TRAJECTORY RESCUE ---
        trigger_cf = False
        cf_reason = ""
        if is_cf_mode:
            if done and outcome in ("fall_down", "timeout"):
                trigger_cf = True
                cf_reason = outcome
            elif not done and is_stalled and steer_ticks_remaining == 0:
                trigger_cf = True
                cf_reason = "stance_deadlock"

        if trigger_cf and sim_steps_consumed < ep_sim_budget:
            if obs is None:
                obs = env.get_gr00t_obs()
            fail_rgb_now = obs["_raw_ego_rgb"].copy()
            flush_branch_to_critic("fall_down" if cf_reason == "fall_down" else "timeout", env.step_50hz)
            if branch_anchor is not None and active_cand_feat is not None:
                anchor_neg_feats.append(active_cand_feat)
                if collect_buffers is not None:
                    anc_thumb, anc_prop = branch_anchor[3], branch_anchor[4]
                    for _ in range(2):
                        collect_buffers["imgs"].append(anc_thumb)
                        collect_buffers["props"].append(anc_prop)
                        collect_buffers["acts"].append(active_cand_feat)
                        collect_buffers["y_dyn"].append(0.0 if cf_reason == "fall_down" else 1.0)
                        collect_buffers["y_prog"].append(0.0)
                active_cand_feat = None

            need_new_anchor = (branch_anchor is None) or (branch_cursor >= len(branch_candidates))
            if need_new_anchor and anchors_used < max_anchors and len(snap_list) >= 3:
                assert agent is not None
                idx, g_anc, stage1_done = agent.select_causal_anchor(
                    fail_rgb_u8=fail_rgb_now,
                    task_id=env.task_id,
                    snap_list=snap_list,
                    cf_reason=cf_reason,
                    anchors_used=anchors_used,
                    prev_anchor_idx=prev_anchor_idx,
                )
                prev_anchor_idx = idx
                branch_anchor = snap_list[idx]
                snap_anc, rec_len, anc_rgb, anc_thumb, anc_prop, anc_meta, _ = branch_anchor
                branch_cursor = 0
                anchors_used += 1
                anchor_neg_feats = []

                if len(rec_frames) > rec_len:
                    neg_seq = np.array(
                        [
                            np.concatenate([f["motion_token"], [f["lhc"], f["rhc"]]])
                            for f in rec_frames[rec_len : min(len(rec_frames), rec_len + CRITIC_HORIZON)]
                        ],
                        dtype=np.float32,
                    )
                    vla_neg_feat = summarize_action_chunk40_np(neg_seq)
                    anchor_neg_feats.append(vla_neg_feat)
                    pending_is_dyn = 1.0 if cf_reason == "fall_down" else 0.0
                    if collect_buffers is not None:
                        for _ in range(3):
                            collect_buffers["imgs"].append(anc_thumb)
                            collect_buffers["props"].append(anc_prop)
                            collect_buffers["acts"].append(vla_neg_feat)
                            collect_buffers["y_dyn"].append(0.0 if cf_reason == "fall_down" else 1.0)
                            collect_buffers["y_prog"].append(0.0)

                obs_anc = env.restore_snapshot(snap_anc)
                base_flows, _ = steerer.sample_flow_chunks(
                    obs_anc,
                    num_particles=4,
                    critic=critic,
                    ego_rgb_u8=obs_anc["_raw_ego_rgb"],
                    prop_hist_16=anc_prop,
                    flow_guidance_scale=0.20 if critic is not None else 0.0,
                    apply_fsq=False,
                )

                branch_candidates, agent_diag = agent.propose_rescue_candidates(
                    env=env,
                    task_id=env.task_id,
                    task_prompt=THIRTY_SIX_SPECS[env.task_id]["prompt"],
                    anc_rgb_u8=anc_rgb,
                    fail_rgb_u8=fail_rgb_now,
                    anc_prop16=anc_prop,
                    meta_anc=anc_meta,
                    g_anc=g_anc,
                    stage1_done=stage1_done,
                    base_flows=base_flows,
                    manifold=manifold,
                    critic=critic,
                    cf_reason=cf_reason,
                    critic_device=critic_device,
                    seed=env.task_index * 199 + env.scene_idx * 53 + pert_seed * 17 + anchors_used,
                )

            if branch_anchor is not None and branch_cursor < len(branch_candidates):
                snap_anc, rec_len, anc_rgb, anc_thumb, anc_prop, anc_meta, _ = branch_anchor
                cand_seq, _, cand_label = branch_candidates[branch_cursor]
                branch_cursor += 1
                cf_branches_attempted += 1

                obs = env.restore_snapshot(snap_anc)
                branch_start_step = int(snap_anc.step_50hz)
                last_steer_end_step = snap_anc.step_50hz
                del rec_frames[rec_len:]
                prop_deque.clear()
                for row in anc_prop:
                    prop_deque.append(row)
                stasis_deque.clear()
                cliff_hold = 0

                act_queue.clear()
                for a in cand_seq:
                    act_queue.append(a)
                steer_ticks_remaining = len(cand_seq)
                active_cand_feat = summarize_action_chunk40_np(cand_seq)

                iv_entry = {
                    "anchor_step": int(snap_anc.step_50hz),
                    "trigger": f"cf_{cf_reason}",
                    "label": cand_label,
                    "branch_try": branch_cursor,
                    "ticks": len(cand_seq),
                }
                if branch_cursor == 1 and "agent_diag" in locals() and agent_diag:
                    iv_entry["agent_cmd"] = agent_diag.get("cmd", {})
                    iv_entry["sam3_vis"] = agent_diag.get("sam3", {}).get("visible", False)
                interventions.append(iv_entry)
                done = False
                outcome = "running"

    flush_branch_to_critic(outcome, env.step_50hz)
    if collect_buffers is not None and outcome == "success" and branch_anchor is not None and active_cand_feat is not None:
        anc_thumb, anc_prop = branch_anchor[3], branch_anchor[4]
        for _ in range(4):
            collect_buffers["imgs"].append(anc_thumb)
            collect_buffers["props"].append(anc_prop)
            collect_buffers["acts"].append(active_cand_feat)
            collect_buffers["y_dyn"].append(1.0)
            collect_buffers["y_prog"].append(1.0)
        for nf in anchor_neg_feats:
            collect_buffers["pair_imgs"].append(anc_thumb)
            collect_buffers["pair_props"].append(anc_prop)
            collect_buffers["pair_act_pos"].append(active_cand_feat)
            collect_buffers["pair_act_neg"].append(nf)
            collect_buffers["pair_is_dyn"].append(pending_is_dyn)

    should_keep_frames = is_cf_mode and outcome == "success" and len(interventions) > 0
    trim_info = {"raw_len": len(rec_frames), "clean_len": len(rec_frames), "removed_stall_frames": 0, "accepted": True}
    if should_keep_frames:
        rec_frames, trim_info = trim_dead_stalls(
            rec_frames,
            max_len_ratio=1.60,
            expected_demo_len=expected_demo_len,
        )
        if not trim_info["accepted"]:
            should_keep_frames = False

    return {
        "task_id": env.task_id,
        "category": env.spec["category"],
        "split": env.split,
        "scene_idx": env.scene_idx,
        "pert_seed": pert_seed,
        "mode": mode,
        "success": outcome == "success",
        "pure_vla_success": (outcome == "success" and len(interventions) == 0),
        "pure_success": (outcome == "success" and len(interventions) == 0),
        "rescued_success": (outcome == "success" and len(interventions) > 0),
        "outcome": outcome,
        "steps_50hz": env.step_50hz,
        "sim_steps_consumed": sim_steps_consumed,
        "sim_time_s": round(env.step_50hz * 0.02, 2),
        "num_interventions": len(interventions),
        "cf_branches_attempted": cf_branches_attempted,
        "trim_info": trim_info,
        "interventions": interventions,
        "rec_frames": rec_frames if should_keep_frames else None,
    }


def save_harvested_episode(rescued_dir: Path, round_tag: str, t_short: str, sc: int, suite: str, pseed: int, idx: int, tid: str, rec_ep: list[dict[str, Any]]) -> None:
    ego_mp4 = rescued_dir / f"harvest_{round_tag}_{t_short}_s{sc:02d}_{suite}_p{pseed}_{idx:04d}.mp4"
    imageio.mimsave(
        str(ego_mp4),
        [f["ego_rgb"] for f in rec_ep],
        fps=50,
        codec="libx264",
        quality=8,
        macro_block_size=8,
    )
    pkl_path = rescued_dir / f"harvest_{round_tag}_{t_short}_s{sc:02d}_{suite}_p{pseed}_{idx:04d}.pkl"
    for f in rec_ep:
        f.pop("ego_rgb", None)
    with open(pkl_path, "wb") as pf:
        pickle.dump({"task_id": tid, "rec_frames": rec_ep, "mp4_path": str(ego_mp4)}, pf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--mode", choices=["baseline", "online_manifold_vphi", "agent_harvest"], required=True)
    ap.add_argument("--split", choices=["eval_official", "train_raw"], default="eval_official")
    ap.add_argument("--tasks", default=",".join(ALL_36_TASKS))
    ap.add_argument("--task" "-shard-idx", type=int, default=-1, help="0..num_shards-1 automatic sharding across ALL_36_TASKS")
    ap.add_argument("--num-task" "-shards", type=int, default=1)
    ap.add_argument("--scenes", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--suites", default="nominal,perturbed")
    ap.add_argument("--pert-seeds", default="0")
    ap.add_argument("--pert-scale", type=float, default=1.0)
    ap.add_argument("--flow-guidance-scale", type=float, default=0.14)
    ap.add_argument("--critic-ckpt", default="")
    ap.add_argument("--plan-json", default="")
    ap.add_argument("--round-tag", default="r1")
    ap.add_argument("--sam3-port", type=int, default=18832)
    ap.add_argument("--disable-vlm", action="store_true")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--save-critic-npz", default="")
    ap.add_argument("--save-rescued-dir", default="")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    is_harvest = args.mode == "agent_harvest"
    if is_harvest:
        assert args.split == "train_raw", "FATAL RED LINE: Interactive rescue/harvesting is STRICTLY FORBIDDEN on eval_official!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifold = build_or_load_sonic_manifold(MVP / "checkpoints/sonic_manifold_basis.npz")
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        model_path=args.model_path,
        device=args.device,
    )
    steerer = Gr00tFlowSteerer(policy, manifold=manifold)

    critic = None
    if args.critic_ckpt and Path(args.critic_ckpt).exists():
        critic = DifferentiableViabilityCritic36().to(args.device)
        critic.load_state_dict(torch.load(args.critic_ckpt, map_location=args.device))
        critic.eval()

    agent = None
    if is_harvest:
        p_path = Path(args.plan_json) if args.plan_json else None
        agent = EpisodeVisualRescueAgent36(
            plan_json=p_path,
            sam3_port=args.sam3_port,
            vlm_device=args.device,
            enable_vlm=(not args.disable_vlm),
        )

    collect_buffers = (
        {
            "imgs": [], "props": [], "acts": [], "y_dyn": [], "y_prog": [],
            "pair_imgs": [], "pair_props": [], "pair_act_pos": [], "pair_act_neg": [], "pair_is_dyn": [],
        }
        if is_harvest and args.save_critic_npz
        else None
    )

    rescued_dir = Path(args.save_rescued_dir) if args.save_rescued_dir else None
    if rescued_dir is not None:
        rescued_dir.mkdir(parents=True, exist_ok=True)

    full_tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if 0 <= args.task_shard_idx < args.num_task_shards:
        K = int(args.num_task_shards)
        sorted_by_dur = sorted(full_tasks, key=lambda x: (-THIRTY_SIX_SPECS[x]["max_steps_50hz"], x))
        buckets: list[list[str]] = [[] for _ in range(K)]
        for idx_t, t_item in enumerate(sorted_by_dur):
            row = idx_t // K
            col = (idx_t % K) if (row % 2 == 0) else (K - 1 - (idx_t % K))
            buckets[col].append(t_item)
        task_list = buckets[args.task_shard_idx]
    else:
        task_list = full_tasks

    scene_list = [int(x.strip()) for x in args.scenes.split(",") if x.strip()]
    suite_list = [x.strip() for x in args.suites.split(",") if x.strip()]
    pert_seeds = [int(x.strip()) for x in args.pert_seeds.split(",") if x.strip()]

    all_results: list[dict[str, Any]] = []
    sim_steps_by_task: dict[str, int] = defaultdict(int)
    rescued_idx = 0

    for tid in task_list:
        t_short = tid.replace("/", "_")
        for sc in scene_list:
            for suite in suite_list:
                seeds_for_suite = [0] if suite == "nominal" else pert_seeds
                for pseed in seeds_for_suite:
                    offset = (
                        deterministic_stance_perturbation(sc, pert_seed=pseed, pert_scale=args.pert_scale)
                        if suite == "perturbed"
                        else None
                    )
                    env = LocoMan36TasksEnv(tid, scene_idx=sc, split=args.split, render_dual=False)
                    res = run_single_episode_36(
                        env=env,
                        steerer=steerer,
                        manifold=manifold,
                        mode=args.mode,
                        stance_offset=offset,
                        pert_seed=pseed,
                        critic=critic,
                        agent=agent,
                        critic_device=args.device,
                        flow_guidance_scale=args.flow_guidance_scale,
                        collect_buffers=collect_buffers,
                    )
                    env.close()
                    sim_steps_by_task[tid] += int(res["sim_steps_consumed"])
                    rec_ep = res.pop("rec_frames")
                    res["suite"] = suite
                    all_results.append(res)

                    rm_st = res["trim_info"].get("removed_stall_frames", 0)
                    print(
                        "[%s|%s] %s s%02d %s(p=%d) -> succ=%s (pure=%s, resc=%s) steps=%d cf=%d trim=%d" % (args.mode, args.split, tid, sc, suite, pseed, res["success"], res["pure_success"], res["rescued_success"], res["sim_steps_consumed"], res["cf_branches_attempted"], rm_st),
                        flush=True,
                    )
                    if rec_ep is not None and rescued_dir is not None:
                        save_harvested_episode(rescued_dir, args.round_tag, t_short, sc, suite, pseed, rescued_idx, tid, rec_ep)
                        rescued_idx += 1

    (out_dir / "metrics.json").write_text(json.dumps(all_results, indent=2) + "\n")
    (out_dir / "sim_budget.json").write_text(json.dumps(dict(sim_steps_by_task), indent=2) + "\n")

    total = len(all_results)
    pure_n = sum(1 for r in all_results if r["pure_success"])
    resc_n = sum(1 for r in all_results if r["rescued_success"])
    failed_init = max(1, total - pure_n)
    tot_cf = sum(r["cf_branches_attempted"] for r in all_results)
    tot_sim = sum(sim_steps_by_task.values())
    print(
        f"=== SUMMARY [{args.mode}|{args.split}] Total={total} | Succ={pure_n+resc_n} ({100*(pure_n+resc_n)/max(1,total):.1f}%) "
        f"| Pure={pure_n} | Rescued={resc_n}/{failed_init} ({100*resc_n/failed_init:.1f}%) "
        f"| AvgTries={tot_cf/max(1,resc_n):.2f} | SimSteps={tot_sim} | Saved={rescued_idx} ===",
        flush=True,
    )
    if agent is not None:
        print(f"    Agent Calls: SAM3={agent.sam3_calls}, CosmosVLM={agent.vlm_calls}", flush=True)

    if is_harvest and args.save_critic_npz and collect_buffers is not None and len(collect_buffers["imgs"]) > 0:
        npz_path = Path(args.save_critic_npz)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        save_kw = {
            "imgs": np.stack(collect_buffers["imgs"], axis=0),
            "props": np.stack(collect_buffers["props"], axis=0),
            "acts": np.stack(collect_buffers["acts"], axis=0),
            "y_dyn": np.asarray(collect_buffers["y_dyn"], dtype=np.float32),
            "y_prog": np.asarray(collect_buffers["y_prog"], dtype=np.float32),
        }
        if len(collect_buffers["pair_imgs"]) > 0:
            save_kw["pair_imgs"] = np.stack(collect_buffers["pair_imgs"], axis=0)
            save_kw["pair_props"] = np.stack(collect_buffers["pair_props"], axis=0)
            save_kw["pair_act_pos"] = np.stack(collect_buffers["pair_act_pos"], axis=0)
            save_kw["pair_act_neg"] = np.stack(collect_buffers["pair_act_neg"], axis=0)
            save_kw["pair_is_dyn"] = np.asarray(collect_buffers["pair_is_dyn"], dtype=np.float32)
        np.savez_compressed(npz_path, **save_kw)
        print("[CriticData36] Saved %s: %d samples, %d pairs" % (npz_path, len(collect_buffers["imgs"]), len(collect_buffers["pair_imgs"])), flush=True)


if __name__ == "__main__":
    main()
