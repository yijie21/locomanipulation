"""Unified Closed-Loop Evaluator, Counterfactual Data Collector, and Online V_phi Runtime Shield for LocoMan.

Modes:
  - baseline: Pure GR00T-N1.7 closed-loop rollout (zero shield, zero rewind).
  - counterfactual_collect: Offline Stage-1 boundary-rewind + squat/U17-preserving SONIC v1.1 synthesis;
    harvests both (1) same-state counterfactual critic data D_critic and (2) spliced rescued episodes D_rec.
  - online_vphi: Zero-rewind runtime deployment using trained 50 Hz neural WholeBodyViabilityCritic V_phi
    for real-time pre-fall CoM shielding and one-shot best-of-5 posture-preserving micro-step selection.
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

import locoman_modality_config  # noqa: F401
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy

from locoman_sonic_env import (
    BODY29_QPOS_IDX,
    TASK_SPECS,
    LocoManSnapshot,
    LocoManSonicEnv,
    Sonic11PlannerEncoder,
    projected_gravity,
)
from locoman_viability_critic import (
    ACT_CHUNK_LEN,
    PROP_DIM,
    PROP_HIST,
    WholeBodyViabilityCritic,
    preprocess_ego_thumb,
    summarize_action_chunk,
)

BRIDGE_PRIMITIVES: tuple[dict[str, Any], ...] = (
    {"name": "com_stabilize", "kind": "stabilize", "ticks": 50},
    {"name": "micro_forward_12cm", "kind": "step", "dir": (1.0, 0.0, 0.0), "dyaw": 0.0, "vel": 0.24, "walk": 26, "settle": 10},
    {"name": "forward_stride_28cm", "kind": "step", "dir": (1.0, 0.0, 0.0), "dyaw": 0.0, "vel": 0.34, "walk": 48, "settle": 10},
    {"name": "micro_backstep_12cm", "kind": "step", "dir": (-1.0, 0.0, 0.0), "dyaw": 0.0, "vel": 0.24, "walk": 26, "settle": 10},
    {"name": "lateral_left_12cm", "kind": "step", "dir": (0.0, 1.0, 0.0), "dyaw": 0.0, "vel": 0.24, "walk": 28, "settle": 10},
    {"name": "lateral_right_12cm", "kind": "step", "dir": (0.0, -1.0, 0.0), "dyaw": 0.0, "vel": 0.24, "walk": 28, "settle": 10},
    {"name": "turn_left_11deg", "kind": "step", "dir": (0.08, 0.99, 0.0), "dyaw": 11.0, "vel": 0.20, "walk": 26, "settle": 10},
    {"name": "turn_right_11deg", "kind": "step", "dir": (0.08, -0.99, 0.0), "dyaw": -11.0, "vel": 0.20, "walk": 26, "settle": 10},
)


def deterministic_stance_perturbation(scene_idx: int) -> tuple[float, float, float]:
    """Reproducible OOD arrival stance misalignment (dx in [-0.16,-0.08] or [+0.07,+0.12], dy in [-0.14,+0.14], dyaw in [-16,+16])."""
    rng = np.random.default_rng(20261209 + scene_idx * 97)
    dx = float(rng.choice([-0.15, -0.12, 0.09, -0.14]))
    dy = float(rng.uniform(-0.14, 0.14))
    dyaw = float(rng.uniform(-16.0, 16.0))
    return dx, dy, dyaw


def synthesize_bridge_sequence(
    pe: Sonic11PlannerEncoder,
    env: LocoManSonicEnv,
    spec: dict[str, Any],
) -> np.ndarray:
    """Pre-roll planned kinematics into a [T_bridge, 66] native SONIC v1.1 action sequence."""
    base_quat = env.mjData.qpos[3:7].copy()
    body_q = env.mjData.qpos[BODY29_QPOS_IDX].copy()
    cur_z = float(env.mjData.qpos[2])
    lhc = float(env.last_lhc)
    rhc = float(env.last_rhc)
    left_closed = lhc > 0.45
    right_closed = rhc > 0.45

    seq = []
    if spec["kind"] == "stabilize":
        pe.plan_locomotion(
            base_quat=base_quat,
            body_q_mujoco=body_q,
            mode=0,
            target_vel=0.0,
            move_dir_local=(1.0, 0.0, 0.0),
            preserve_squat_z=False,
            hold_upper_body=False,
            hold_left_arm=left_closed,
            hold_right_arm=right_closed,
        )
        for _ in range(int(spec["ticks"])):
            tok = pe.encode_step(base_quat, advance=True)
            seq.append(np.concatenate([tok, [lhc if left_closed else 0.0, rhc if right_closed else 0.0]]))
    else:
        plan = pe.plan_locomotion(
            base_quat=base_quat,
            body_q_mujoco=body_q,
            current_pelvis_z=cur_z,
            mode=1,
            target_vel=float(spec["vel"]),
            move_dir_local=tuple(spec["dir"]),
            face_yaw_delta_rad=float(np.deg2rad(spec["dyaw"])),
            preserve_squat_z=True,
            hold_upper_body=True,
        )
        for _ in range(int(spec["walk"])):
            tok = pe.encode_step(base_quat, advance=True)
            seq.append(np.concatenate([tok, [lhc, rhc]]))
        pe.plan_locomotion(
            base_quat=plan.quat_world[min(int(spec["walk"]) - 1, plan.num_frames - 1)],
            body_q_mujoco=plan.final_q_mujoco,
            current_pelvis_z=plan.target_root_z,
            mode=0,
            target_vel=0.0,
            move_dir_local=(1.0, 0.0, 0.0),
            preserve_squat_z=True,
            hold_upper_body=True,
        )
        for _ in range(int(spec["settle"])):
            tok = pe.encode_step(base_quat, advance=True)
            seq.append(np.concatenate([tok, [lhc, rhc]]))
    return np.asarray(seq, dtype=np.float32)


def query_vla_chunk(policy: Gr00tPolicy, obs: dict[str, Any]) -> np.ndarray:
    clean_obs = {"video": obs["video"], "state": obs["state"], "language": obs["language"]}
    act_dict, _ = policy.get_action(clean_obs)
    tok = np.asarray(act_dict["motion_token"][0], dtype=np.float32)          # [40, 64]
    lhc = np.asarray(act_dict["left_hand_close"][0], dtype=np.float32)       # [40, 1]
    rhc = np.asarray(act_dict["right_hand_close"][0], dtype=np.float32)      # [40, 1]
    return np.concatenate([tok, np.clip(lhc, 0.0, 1.0), np.clip(rhc, 0.0, 1.0)], axis=-1)


def run_single_episode(
    *,
    env: LocoManSonicEnv,
    policy: Gr00tPolicy,
    pe: Sonic11PlannerEncoder,
    mode: str,
    stance_offset: tuple[float, float, float] | None,
    critic: WholeBodyViabilityCritic | None = None,
    critic_device: str = "cuda:0",
    record_video_path: Path | None = None,
    video_title: str = "",
    collect_buffers: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    obs = env.reset(stance_offset_xy_yaw=stance_offset, settle_ticks=30)

    prop_deque: deque[np.ndarray] = deque(maxlen=PROP_HIST)
    for _ in range(PROP_HIST):
        prop_deque.append(env.get_zero_oracle_50hz_vec())

    # Motion history for zero-oracle stasis detection (2.7s = 135 ticks @ 50Hz)
    stasis_deque: deque[tuple[np.ndarray, float, np.ndarray, float, float]] = deque(maxlen=135)
    # Full 10Hz snapshot list (~2.5 MB across an entire episode) so pre-contact arrival snapshots are never evicted!
    snap_list: list[tuple[LocoManSnapshot, int, np.ndarray, np.ndarray]] = []
    max_obj_z_pure = 0.0
    min_obj_z_pure = 99.0

    act_queue: deque[np.ndarray] = deque()
    bridge_ticks_remaining = 0
    active_bridge_name = ""
    last_bridge_end_step = -200
    interventions: list[dict[str, Any]] = []

    # Counterfactual multi-branch state
    branch_anchor: tuple[LocoManSnapshot, int, np.ndarray, np.ndarray] | None = None
    branch_order: tuple[int, ...] = (1, 4, 5, 3, 6, 7, 2)
    branch_cursor = 0
    anchors_used = 0
    max_anchors = 2
    anchor_neg_feats: list[np.ndarray] = []
    active_cand_feat: np.ndarray | None = None
    pending_is_dyn: float = 0.0

    # Trajectory recording for LeRobot post-training & critic dataset
    rec_frames: list[dict[str, Any]] = []
    branch_critic_steps: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    hud_frames: list[np.ndarray] = []

    v_dyn_live = 0.92
    v_prog_live = 0.88
    cliff_hold = 0

    done = False
    outcome = "running"
    info: dict[str, Any] = {}

    def flush_branch_to_critic(branch_outcome: str, end_step: int):
        if collect_buffers is None or not branch_critic_steps:
            return
        fell_branch = branch_outcome == "fall_down"
        succ_branch = branch_outcome == "success"
        engaged_pure = (max_obj_z_pure >= 0.45) if env.task_id.startswith("Bimanual") else (min_obj_z_pure <= 0.61)
        early_miss = (not succ_branch) and (anchors_used == 0) and (not engaged_pure)
        for thumb, phist, afeat, s_idx in branch_critic_steps:
            yd = 0.0 if (fell_branch and (end_step - s_idx) <= 85) else 1.0
            if succ_branch:
                yp = 1.0
            elif (end_step - s_idx) <= 180 or (early_miss and s_idx <= 45):
                yp = 0.0
            else:
                continue
            reps = 3 if (succ_branch and anchors_used == 0 and s_idx <= 15) else 1
            for _ in range(reps):
                collect_buffers["imgs"].append(thumb)
                collect_buffers["props"].append(phist)
                collect_buffers["acts"].append(afeat)
                collect_buffers["y_dyn"].append(yd)
                collect_buffers["y_prog"].append(yp)
        branch_critic_steps.clear()

    while not done:
        # Take 10Hz snapshot during pure baseline rollout in counterfactual_collect mode
        if mode == "counterfactual_collect" and anchors_used == 0 and bridge_ticks_remaining == 0 and env.step_50hz % 5 == 0:
            snap_list.append(
                (
                    env.take_snapshot(),
                    len(rec_frames),
                    preprocess_ego_thumb(obs["_raw_ego_rgb"]),
                    np.stack(list(prop_deque), axis=0),
                )
            )

        # Zero-oracle 50 Hz IMU / stasis check
        d = env.mjData
        _, tilt_deg, roll_deg = env.check_fall()
        omega = float(np.linalg.norm(d.qvel[3:6]))
        p_xy = d.qpos[0:2].copy()
        p_z = float(d.qpos[2])
        w_vec = np.concatenate([d.xpos[env._lw_id] - d.xpos[env._pelvis_id], d.xpos[env._rw_id] - d.xpos[env._pelvis_id]])
        stasis_deque.append((p_xy, p_z, w_vec, env.last_lhc, env.last_rhc))

        imu_cliff = (
            tilt_deg >= 52.0
            or abs(roll_deg) >= 27.5
            or omega >= 3.5
            or (tilt_deg >= 45.5 and omega >= 2.5)
        )
        cliff_hold = (cliff_hold + 1) if imu_cliff else 0

        is_stalled = False
        min_stasis_step = 175 if mode == "counterfactual_collect" else 285
        if len(stasis_deque) >= 135 and env.step_50hz >= min_stasis_step and (env.step_50hz - last_bridge_end_step) >= 140:
            p0, z0, w0, l0, r0 = stasis_deque[0]
            max_p_disp = max(float(np.linalg.norm(px - p0)) for px, _, _, _, _ in stasis_deque)
            max_z_disp = max(abs(pz - z0) for _, pz, _, _, _ in stasis_deque)
            max_w_disp = max(float(np.linalg.norm(wv - w0)) for _, _, wv, _, _ in stasis_deque)
            max_h_disp = max(max(abs(lh - l0), abs(rh - r0)) for _, _, _, lh, rh in stasis_deque)
            if max_p_disp < 0.095 and max_z_disp < 0.065 and max_w_disp < 0.072 and max_h_disp < 0.20:
                is_stalled = True

        # --- ONLINE V_PHI RUNTIME SHIELD & STASIS-TRIGGERED GUIDANCE (ZERO REWIND!) ---
        n_step_prims = len(BRIDGE_PRIMITIVES) - 1
        if mode == "online_vphi" and bridge_ticks_remaining == 0 and (env.step_50hz - last_bridge_end_step) >= 85:
            if len(act_queue) == 0:
                chunk40 = query_vla_chunk(policy, obs)
                cand_vla_16 = chunk40[:ACT_CHUNK_LEN]
                if critic is not None:
                    vd_arr, vp_arr = critic.predict_probs(
                        obs["_raw_ego_rgb"], np.stack(list(prop_deque), axis=0), [cand_vla_16], device=critic_device
                    )
                    v_dyn_live, v_prog_live = float(vd_arr[0]), float(vp_arr[0])
                for a in chunk40[:10]:
                    act_queue.append(a)

            # Re-evaluate V_phi at 50 Hz during dynamic balance transients even mid-chunk (<0.4 ms)
            if critic is not None and len(act_queue) > 0 and (tilt_deg >= 40.0 or abs(roll_deg) >= 20.0 or omega >= 2.2):
                rem = list(act_queue)
                while len(rem) < ACT_CHUNK_LEN:
                    rem.append(rem[-1])
                vd_arr, vp_arr = critic.predict_probs(
                    obs["_raw_ego_rgb"], np.stack(list(prop_deque), axis=0), [np.stack(rem[:ACT_CHUNK_LEN])], device=critic_device
                )
                v_dyn_live, v_prog_live = float(vd_arr[0]), float(vp_arr[0])

            # 1) Dynamic balance cliff interception (strictly above normal bc_task6 44.8deg squat & wbc_task2 24.8deg drawer lean)
            if cliff_hold >= 2 or (
                critic is not None
                and v_dyn_live < 0.34
                and (tilt_deg >= 46.0 or abs(roll_deg) >= 23.5 or omega >= 2.4)
            ):
                cliff_hold = 0
                b_seq = synthesize_bridge_sequence(pe, env, BRIDGE_PRIMITIVES[0])
                act_queue.clear()
                for a in b_seq:
                    act_queue.append(a)
                bridge_ticks_remaining = len(b_seq)
                active_bridge_name = BRIDGE_PRIMITIVES[0]["name"]
                interventions.append({"step": env.step_50hz, "trigger": "vphi_dyn_shield", "bridge": active_bridge_name, "v_dyn": round(v_dyn_live, 3)})

            # 2) Zero-oracle stasis-triggered V_phi best-of-7 posture-preserving micro-step guidance
            elif is_stalled and len(interventions) < 3:
                stasis_deque.clear()
                cand_seqs = [synthesize_bridge_sequence(pe, env, BRIDGE_PRIMITIVES[m]) for m in range(1, len(BRIDGE_PRIMITIVES))]
                if critic is not None:
                    vd_m, vp_m = critic.predict_probs(
                        obs["_raw_ego_rgb"],
                        np.stack(list(prop_deque), axis=0),
                        [s[:ACT_CHUNK_LEN] for s in cand_seqs],
                        device=critic_device,
                    )
                    scores = vd_m * vp_m
                    # Avoid repeating exact same bridge back-to-back if already used
                    used_names = {iv["bridge"] for iv in interventions}
                    for mi in range(n_step_prims):
                        if BRIDGE_PRIMITIVES[mi + 1]["name"] in used_names:
                            scores[mi] *= 0.80
                    best_i = int(np.argmax(scores))
                    v_dyn_live, v_prog_live = float(vd_m[best_i]), float(vp_m[best_i])
                else:
                    best_i = len(interventions) % n_step_prims
                chosen_spec = BRIDGE_PRIMITIVES[best_i + 1]
                b_seq = cand_seqs[best_i]
                act_queue.clear()
                for a in b_seq:
                    act_queue.append(a)
                bridge_ticks_remaining = len(b_seq)
                active_bridge_name = chosen_spec["name"]
                interventions.append(
                    {"step": env.step_50hz, "trigger": "vphi_prog_guidance", "bridge": active_bridge_name, "v_prog": round(v_prog_live, 3)}
                )

        # Standard VLA chunk query if queue empty
        if len(act_queue) == 0:
            chunk40 = query_vla_chunk(policy, obs)
            cand_16 = chunk40[:ACT_CHUNK_LEN]
            if critic is not None:
                vd_arr, vp_arr = critic.predict_probs(
                    obs["_raw_ego_rgb"], np.stack(list(prop_deque), axis=0), [cand_16], device=critic_device
                )
                v_dyn_live, v_prog_live = float(vd_arr[0]), float(vp_arr[0])
            if collect_buffers is not None and env.step_50hz % 10 == 0:
                branch_critic_steps.append(
                    (
                        preprocess_ego_thumb(obs["_raw_ego_rgb"]),
                        np.stack(list(prop_deque), axis=0),
                        summarize_action_chunk(cand_16),
                        env.step_50hz,
                    )
                )
            for a in chunk40[:10]:
                act_queue.append(a)

        act66 = act_queue.popleft()
        is_bridge_tick = bridge_ticks_remaining > 0
        if bridge_ticks_remaining > 0:
            bridge_ticks_remaining -= 1
            if bridge_ticks_remaining == 0:
                last_bridge_end_step = env.step_50hz
                active_bridge_name = ""

        # Record pre-step observation + action for LeRobot post-training export
        d = env.mjData
        rec_frames.append(
            {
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
                "is_bridge": is_bridge_tick,
            }
        )

        if record_video_path is not None and env.step_50hz % 2 == 0:  # 25 fps video
            badge = f"BRIDGE: {active_bridge_name}" if is_bridge_tick else "VLA POLICY"
            hud_frames.append(
                env.render_dual_hud(
                    ego_rgb=obs["_raw_ego_rgb"],
                    title=video_title,
                    v_dyn=v_dyn_live if critic is not None else None,
                    v_prog=v_prog_live if critic is not None else None,
                    badge=badge,
                )
            )

        obs, info, done, outcome = env.step(act66, render_obs=True)
        if anchors_used == 0:
            cur_oz = float(info.get("obj_z", 0.0))
            max_obj_z_pure = max(max_obj_z_pure, cur_oz)
            if env.step_50hz >= 5:
                min_obj_z_pure = min(min_obj_z_pure, cur_oz)
        prop_deque.append(env.get_zero_oracle_50hz_vec())

        # In counterfactual_collect mode, also treat severe stasis as a rewind trigger!
        trigger_cf = False
        cf_reason = ""
        if mode == "counterfactual_collect":
            if done and outcome in ("fall_down", "timeout"):
                trigger_cf = True
                cf_reason = outcome
            elif not done and is_stalled and bridge_ticks_remaining == 0:
                trigger_cf = True
                cf_reason = "stance_deadlock"

        if trigger_cf:
            flush_branch_to_critic("fall_down" if cf_reason == "fall_down" else "timeout", env.step_50hz)
            # If a bridge candidate just failed on the active anchor, record it as an explicit negative direction!
            if branch_anchor is not None and active_cand_feat is not None:
                anchor_neg_feats.append(active_cand_feat)
                if collect_buffers is not None:
                    anc_thumb, anc_prop = branch_anchor[2], branch_anchor[3]
                    for _ in range(2):
                        collect_buffers["imgs"].append(anc_thumb)
                        collect_buffers["props"].append(anc_prop)
                        collect_buffers["acts"].append(active_cand_feat)
                        collect_buffers["y_dyn"].append(0.0 if cf_reason == "fall_down" else 1.0)
                        collect_buffers["y_prog"].append(0.0)
                active_cand_feat = None

            need_new_anchor = (branch_anchor is None) or (branch_cursor >= len(branch_order))
            if need_new_anchor and anchors_used < max_anchors and len(snap_list) >= 3:
                engaged_pure = (max_obj_z_pure >= 0.45) if env.task_id.startswith("Bimanual") else (min_obj_z_pure <= 0.61)
                if anchors_used == 0 and cf_reason == "fall_down":
                    idx = max(1, len(snap_list) - 14)
                    branch_order = (0, 3, 1, 4, 5)
                elif anchors_used == 0 and engaged_pure:
                    # Object was already grasped/engaged; failure happened mid-task while carrying or guiding into drawer!
                    back_snaps = (20 if cf_reason == "stance_deadlock" else 48) if env.task_id.startswith("Bimanual") else 24
                    idx = max(1, len(snap_list) - back_snaps)
                    branch_order = (2, 1, 4, 5, 6, 7) if env.task_id.startswith("Bimanual") else (1, 4, 5, 3, 6, 7)
                else:
                    # Grasp missed early -> rewind directly to pre-contact arrival boundary (t=0.10s)!
                    idx = 1
                    branch_order = (1, 4, 5, 3, 6, 7, 2)
                    anchors_used = max_anchors - 1  # final arrival-boundary sweep
                branch_anchor = snap_list[idx]
                branch_cursor = 0
                anchors_used += 1
                anchor_neg_feats = []

            if branch_anchor is not None and branch_cursor < len(branch_order):
                snap, rec_len, anc_thumb, anc_prop = branch_anchor
                # Capture the failed pure-VLA action chunk at this anchor for same-state counterfactual pairing!
                if branch_cursor == 0 and len(rec_frames) > rec_len:
                    neg_seq = np.array(
                        [
                            np.concatenate([f["motion_token"], [f["lhc"], f["rhc"]]])
                            for f in rec_frames[rec_len : min(len(rec_frames), rec_len + ACT_CHUNK_LEN)]
                        ],
                        dtype=np.float32,
                    )
                    vla_neg_feat = summarize_action_chunk(neg_seq)
                    anchor_neg_feats.append(vla_neg_feat)
                    pending_is_dyn = 1.0 if cf_reason == "fall_down" else 0.0
                    if collect_buffers is not None:
                        for _ in range(3):
                            collect_buffers["imgs"].append(anc_thumb)
                            collect_buffers["props"].append(anc_prop)
                            collect_buffers["acts"].append(vla_neg_feat)
                            collect_buffers["y_dyn"].append(0.0 if cf_reason == "fall_down" else 1.0)
                            collect_buffers["y_prog"].append(0.0)

                spec_idx = branch_order[branch_cursor]
                branch_cursor += 1
                obs = env.restore_snapshot(snap)
                last_bridge_end_step = snap.step_50hz
                del rec_frames[rec_len:]
                prop_deque.clear()
                for row in anc_prop:
                    prop_deque.append(row)
                stasis_deque.clear()
                cliff_hold = 0

                chosen_spec = BRIDGE_PRIMITIVES[spec_idx]
                b_seq = synthesize_bridge_sequence(pe, env, chosen_spec)
                act_queue.clear()
                for a in b_seq:
                    act_queue.append(a)
                bridge_ticks_remaining = len(b_seq)
                active_bridge_name = chosen_spec["name"]
                active_cand_feat = summarize_action_chunk(b_seq[:ACT_CHUNK_LEN])

                interventions.append({"step": env.step_50hz, "trigger": f"cf_{cf_reason}", "bridge": active_bridge_name})
                done = False
                outcome = "running"

    # End of episode
    flush_branch_to_critic(outcome, env.step_50hz)
    if collect_buffers is not None and outcome == "success" and branch_anchor is not None and active_cand_feat is not None:
        anc_thumb, anc_prop = branch_anchor[2], branch_anchor[3]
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

    if record_video_path is not None and hud_frames:
        # Hold final badge for 0.8s (20 frames @ 25fps)
        end_badge = "SUCCESS!" if outcome == "success" else ("FALL DOWN" if outcome == "fall_down" else "TIMEOUT")
        final_hud = env.render_dual_hud(
            ego_rgb=obs["_raw_ego_rgb"],
            title=video_title,
            v_dyn=v_dyn_live if critic is not None else None,
            v_prog=v_prog_live if critic is not None else None,
            badge=end_badge,
        )
        for _ in range(20):
            hud_frames.append(final_hud)
        record_video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(record_video_path), hud_frames, fps=25, codec="libx264", quality=8)

    return {
        "task_id": env.task_id,
        "scene_idx": env.scene_idx,
        "mode": mode,
        "success": outcome == "success",
        "outcome": outcome,
        "steps_50hz": env.step_50hz,
        "sim_time_s": round(env.step_50hz * 0.02, 2),
        "num_interventions": len(interventions),
        "interventions": interventions,
        "obj_z": round(float(info.get("obj_z", 0.0)), 3),
        "dist_to_goal_xy": round(float(info.get("dist_to_goal_xy", 0.0)), 3),
        "rec_frames": rec_frames if (mode == "counterfactual_collect" and outcome == "success" and len(interventions) > 0) else None,
    }


def export_posttrain_dataset(
    base_dataset_dir: Path,
    out_dataset_dir: Path,
    rescued_items: list[dict[str, Any]],
    upsample_factor: int = 3,
) -> int:
    """Clone base_dataset_dir and append spliced rescued trajectories (upsampled so post-training internalizes recovery)."""
    import shutil
    import pandas as pd

    if out_dataset_dir.exists():
        shutil.rmtree(out_dataset_dir)
    (out_dataset_dir / "meta").mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / "data/chunk-000").mkdir(parents=True, exist_ok=True)
    (out_dataset_dir / "videos/chunk-000/observation.images.head_camera_left").mkdir(parents=True, exist_ok=True)

    # Copy base metadata & files (hardlink/symlink videos & parquets for instant zero-copy speed!)
    for f in (base_dataset_dir / "data/chunk-000").glob("*.parquet"):
        shutil.copy2(f, out_dataset_dir / "data/chunk-000" / f.name)
    for f in (base_dataset_dir / "videos/chunk-000/observation.images.head_camera_left").glob("*.mp4"):
        os_link_dst = out_dataset_dir / "videos/chunk-000/observation.images.head_camera_left" / f.name
        os_link_dst.symlink_to(f)

    shutil.copy2(base_dataset_dir / "meta/tasks.jsonl", out_dataset_dir / "meta/tasks.jsonl")
    shutil.copy2(base_dataset_dir / "meta/modality.json", out_dataset_dir / "meta/modality.json")

    ep_lines = [l for l in (base_dataset_dir / "meta/episodes.jsonl").read_text().splitlines() if l.strip()]
    info = json.loads((base_dataset_dir / "meta/info.json").read_text())
    next_ep = int(info["total_episodes"])
    global_idx = int(info["total_frames"])

    task_id_to_idx = {
        "Bimanual-Coordination/task6": 0,
        "Whole-Body-Coordination/task2": 1,
    }

    added_eps = 0
    for item in rescued_items:
        frames = item["rec_frames"]
        if not frames or len(frames) < 45:
            continue
        tid = item["task_id"]
        t_idx = task_id_to_idx[tid]
        prompt = TASK_SPECS[tid]["prompt"]
        pitch = TASK_SPECS[tid]["pitch_deg"]
        n = len(frames)

        # Save H.264 MP4 video once, then symlink for upsampled copies
        first_mp4 = out_dataset_dir / f"videos/chunk-000/observation.images.head_camera_left/episode_{next_ep:06d}.mp4"
        imageio.mimsave(str(first_mp4), [f["ego_rgb"] for f in frames], fps=50, codec="libx264", quality=8, macro_block_size=8)

        init_q = frames[0]["root_quat"]
        rot_off = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        for copy_i in range(upsample_factor):
            ep_id = next_ep
            if copy_i > 0:
                mp4_dst = out_dataset_dir / f"videos/chunk-000/observation.images.head_camera_left/episode_{ep_id:06d}.mp4"
                mp4_dst.symlink_to(first_mp4)

            df = pd.DataFrame(
                {
                    "observation.state": [f["state43"] for f in frames],
                    "observation.eef_state": [f["eef14"] for f in frames],
                    "observation.root_orientation": [f["root_quat"] for f in frames],
                    "observation.projected_gravity": [f["proj_grav"] for f in frames],
                    "observation.cpp_rotation_offset": [rot_off for _ in range(n)],
                    "observation.init_base_quat": [init_q for _ in range(n)],
                    "action.motion_token": [f["motion_token"] for f in frames],
                    "action.left_hand_close": [np.array([f["lhc"]], dtype=np.float32) for f in frames],
                    "action.right_hand_close": [np.array([f["rhc"]], dtype=np.float32) for f in frames],
                    "timestamp": (np.arange(n, dtype=np.float32) * 0.02),
                    "frame_index": np.arange(n, dtype=np.int64),
                    "episode_index": np.full(n, ep_id, dtype=np.int64),
                    "index": np.arange(global_idx, global_idx + n, dtype=np.int64),
                    "task_index": np.full(n, t_idx, dtype=np.int64),
                }
            )
            df.to_parquet(out_dataset_dir / f"data/chunk-000/episode_{ep_id:06d}.parquet", index=False)
            ep_lines.append(
                json.dumps(
                    {
                        "episode_index": ep_id,
                        "source_episode_index": -1,
                        "task_id": tid,
                        "camera_downward_pitch_deg": pitch,
                        "tasks": [prompt],
                        "length": n,
                    }
                )
            )
            next_ep += 1
            global_idx += n
            added_eps += 1

    (out_dataset_dir / "meta/episodes.jsonl").write_text("\n".join(ep_lines) + "\n")
    info["total_episodes"] = next_ep
    info["total_frames"] = global_idx
    info["total_videos"] = next_ep
    info["splits"] = {"train": f"0:{next_ep}"}
    (out_dataset_dir / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"[PostTrainDataset] Built {out_dataset_dir}: base + {len(rescued_items)} unique rescued x{upsample_factor} -> {next_ep} episodes", flush=True)
    return len(rescued_items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mode", choices=["baseline", "counterfactual_collect", "online_vphi"], required=True)
    ap.add_argument("--scenes", default="10,11,12,13,14,15,16,17,18,19")
    ap.add_argument("--tasks", default="Bimanual-Coordination/task6,Whole-Body-Coordination/task2")
    ap.add_argument("--suite", choices=["nominal", "perturbed", "both", "collect3x"], default="both")
    ap.add_argument("--critic-ckpt", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--video-scenes", default="")
    ap.add_argument("--video-title", default="")
    ap.add_argument("--export-critic-npz", default="")
    ap.add_argument("--export-rescued-dir", default="")
    ap.add_argument("--export-posttrain-dir", default="")
    ap.add_argument("--base-dataset-dir", default="/wuji-vefps-D/wuji-il/yijie/locoman_mvp/datasets/locoman_2tasks_base")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    # Ensure checkpoint root has processor_config.json ready for Gr00tPolicy
    ckpt_dir = Path(args.ckpt)
    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, model_path=str(ckpt_dir), device=device)
    pe = Sonic11PlannerEncoder()

    critic = None
    if args.critic_ckpt and Path(args.critic_ckpt).exists():
        critic = WholeBodyViabilityCritic().to(device)
        critic.load_state_dict(torch.load(args.critic_ckpt, map_location=device))
        critic.eval()
        print(f"Loaded ViabilityCritic V_phi from {args.critic_ckpt}", flush=True)

    scene_ids = [int(x) for x in args.scenes.split(",") if x.strip()]
    task_ids = [x.strip() for x in args.tasks.split(",") if x.strip()]
    vid_scenes = {int(x) for x in args.video_scenes.split(",") if x.strip()}

    if args.suite == "nominal":
        suites = [("nominal", 0)]
    elif args.suite == "perturbed":
        suites = [("perturbed", 0)]
    elif args.suite == "both":
        suites = [("nominal", 0), ("perturbed", 0)]
    else:
        # 3 rollout variants per training scene (nominal + 2 perturbations) for rich Stage-1 counterfactual harvest
        suites = [("nominal", 0), ("perturbed", 0), ("perturbed", 100)]

    collect_buffers = None
    if args.mode == "counterfactual_collect":
        collect_buffers = {
            "imgs": [],
            "props": [],
            "acts": [],
            "y_dyn": [],
            "y_prog": [],
            "pair_imgs": [],
            "pair_props": [],
            "pair_act_pos": [],
            "pair_act_neg": [],
            "pair_is_dyn": [],
            "pending_pair": [],
        }

    all_metrics = []
    rescued_items = []

    for tid in task_ids:
        t_short = tid.replace("/", "_")
        for suite_name, seed_shift in suites:
            for sc in scene_ids:
                offset = None if suite_name == "nominal" else deterministic_stance_perturbation(sc + seed_shift)
                vid_path = None
                if sc in vid_scenes and seed_shift == 0:
                    vid_path = out_dir / "videos" / f"{t_short}_{suite_name}_scene{sc:02d}.mp4"
                env = LocoManSonicEnv(tid, scene_idx=sc, render_dual=(vid_path is not None))
                v_title = args.video_title or f"{args.mode} | {tid.split('/')[1]} ({suite_name} s{sc:02d})"
                res = run_single_episode(
                    env=env,
                    policy=policy,
                    pe=pe,
                    mode=args.mode,
                    stance_offset=offset,
                    critic=critic,
                    critic_device=device,
                    record_video_path=vid_path,
                    video_title=v_title,
                    collect_buffers=collect_buffers,
                )
                env.close()
                res["suite"] = f"{suite_name}" if seed_shift == 0 else f"{suite_name}_v2"
                if res.get("rec_frames") is not None:
                    frames = res["rec_frames"]
                    if args.export_rescued_dir and len(frames) >= 45:
                        import pickle
                        shard_dir = Path(args.export_rescued_dir)
                        shard_dir.mkdir(parents=True, exist_ok=True)
                        shard_stem = f"{t_short}_{res['suite']}_s{sc:02d}_n{len(rescued_items):03d}"
                        mp4_p = shard_dir / f"{shard_stem}.mp4"
                        imageio.mimsave(str(mp4_p), [f["ego_rgb"] for f in frames], fps=50, codec="libx264", quality=8, macro_block_size=8)
                        slim_frames = [{k: v for k, v in f.items() if k != "ego_rgb"} for f in frames]
                        with open(shard_dir / f"{shard_stem}.pkl", "wb") as pf:
                            pickle.dump({"task_id": tid, "scene_idx": sc, "mp4_path": str(mp4_p), "rec_frames": slim_frames}, pf)
                        rescued_items.append({"task_id": tid, "scene_idx": sc, "mp4_path": str(mp4_p)})
                    elif args.export_posttrain_dir:
                        rescued_items.append({"task_id": tid, "scene_idx": sc, "rec_frames": frames})
                    res["rec_frames"] = None
                res_clean = {k: v for k, v in res.items() if k != "rec_frames"}
                all_metrics.append(res_clean)
                print(
                    f"[{args.mode}][{tid}][{res['suite']} s{sc:02d}] "
                    f"succ={res['success']} out={res['outcome']} t={res['sim_time_s']}s n_iv={res['num_interventions']} "
                    f"obj_z={res['obj_z']} dist={res['dist_to_goal_xy']}",
                    flush=True,
                )

    (out_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2) + "\n")

    # Print clean summary table
    for tid in task_ids:
        for s_key in sorted({m["suite"] for m in all_metrics}):
            sub = [m for m in all_metrics if m["task_id"] == tid and m["suite"] == s_key]
            if not sub:
                continue
            sr = sum(1 for m in sub if m["success"])
            fr = sum(1 for m in sub if m["outcome"] == "fall_down")
            print(f"SUMMARY | {args.mode} | {tid:<30} | {s_key:<12} | SR={sr}/{len(sub)} ({100*sr/len(sub):.1f}%) | Fall={fr}/{len(sub)} ({100*fr/len(sub):.1f}%)", flush=True)

    if collect_buffers is not None and args.export_critic_npz and len(collect_buffers["imgs"]) > 0:
        npz_p = Path(args.export_critic_npz)
        npz_p.parent.mkdir(parents=True, exist_ok=True)
        save_kw = {
            "imgs": np.stack(collect_buffers["imgs"]).astype(np.float32),
            "props": np.stack(collect_buffers["props"]).astype(np.float32),
            "acts": np.stack(collect_buffers["acts"]).astype(np.float32),
            "y_dyn": np.asarray(collect_buffers["y_dyn"], dtype=np.float32),
            "y_prog": np.asarray(collect_buffers["y_prog"], dtype=np.float32),
        }
        if collect_buffers["pair_imgs"]:
            save_kw["pair_imgs"] = np.stack(collect_buffers["pair_imgs"]).astype(np.float32)
            save_kw["pair_props"] = np.stack(collect_buffers["pair_props"]).astype(np.float32)
            save_kw["pair_act_pos"] = np.stack(collect_buffers["pair_act_pos"]).astype(np.float32)
            save_kw["pair_act_neg"] = np.stack(collect_buffers["pair_act_neg"]).astype(np.float32)
            save_kw["pair_is_dyn"] = np.asarray(collect_buffers["pair_is_dyn"], dtype=np.float32)
        np.savez_compressed(npz_p, **save_kw)
        print(f"Saved critic dataset {npz_p}: {len(save_kw['imgs'])} samples, {len(collect_buffers['pair_imgs'])} counterfactual pairs", flush=True)

    if args.export_posttrain_dir and rescued_items:
        export_posttrain_dataset(Path(args.base_dataset_dir), Path(args.export_posttrain_dir), rescued_items, upsample_factor=3)


if __name__ == "__main__":
    main()
