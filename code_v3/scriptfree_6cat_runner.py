"""Six-Category Leak-Free Script-Free Manifold Viability Co-Evolution & Fair RFT Runner.

Enforces 100% physical isolation between:
  - split='train_raw': Disjoint raw_trajectories training scenes (for rft_harvest, cf_harvest_round1, cf_harvest_round2)
  - split='eval_official': All 20 official eval_tasks_six_categories scenes (scene_00..19), 100% frozen blind test!
Tracks exact 50 Hz MuJoCo physics steps (including all counterfactual rewinds) so Naive RFT and Ours
can be compared at 100% identical simulator interaction step budgets.
"""

from __future__ import annotations

import argparse
import json
import pickle
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch

import locoman_modality_config  # noqa: F401
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy

from flow_steerer_6cat import Gr00tFlowSteerer
from locoman_6cat_env import (
    ALL_SIX_CAT_TASKS,
    LocoMan6CatEnv,
    LocoMan6CatSnapshot,
    get_disjoint_manifest,
    projected_gravity,
)
from sonic_latent_manifold import (
    SonicTangentManifold,
    build_or_load_sonic_manifold,
    fsq_project_np,
)
from viability_critic_6cat import (
    CRITIC_HORIZON,
    PROP_HIST,
    DifferentiableViabilityCritic,
    pad_or_trim_40_np,
    preprocess_ego_thumb,
    summarize_action_chunk40_np,
)


def deterministic_stance_perturbation(
    scene_idx: int,
    pert_seed: int = 0,
    pert_scale: float = 1.0,
) -> tuple[float, float, float]:
    if pert_seed == 0 and abs(pert_scale - 1.0) < 1e-6:
        rng = np.random.default_rng(20261209 + scene_idx * 97)
        dx = float(rng.choice([-0.15, -0.12, 0.09, -0.14]))
        dy = float(rng.uniform(-0.14, 0.14))
        dyaw = float(rng.uniform(-16.0, 16.0))
        return dx, dy, dyaw
    rng = np.random.default_rng(20261209 + scene_idx * 97 + pert_seed * 7919)
    dx = float(rng.uniform(-0.16, 0.10) * pert_scale)
    dy = float(rng.uniform(-0.15, 0.15) * pert_scale)
    dyaw = float(rng.uniform(-17.0, 17.0) * pert_scale)
    return dx, dy, dyaw


def coldstart_equilibrium_blend(base_chunk40: np.ndarray, manifold: SonicTangentManifold, beta: float = 0.55) -> np.ndarray:
    out = pad_or_trim_40_np(base_chunk40)[:28].copy()
    out[:, :64] = fsq_project_np((1.0 - beta) * out[:, :64] + beta * manifold.z_eq_np[None, :])
    return out


def run_single_episode(
    *,
    env: LocoMan6CatEnv,
    steerer: Gr00tFlowSteerer,
    manifold: SonicTangentManifold,
    mode: str,
    stance_offset: tuple[float, float, float] | None,
    pert_seed: int = 0,
    critic: DifferentiableViabilityCritic | None = None,
    critic_device: str = 'cuda:0',
    flow_guidance_scale: float = 0.14,
    record_video_path: Path | None = None,
    video_title: str = '',
    collect_buffers: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    obs = env.reset(stance_offset_xy_yaw=stance_offset, settle_ticks=30)
    ep_rng = np.random.default_rng(202699 + env.task_index * 1009 + env.scene_idx * 131 + pert_seed * 977)

    prop_deque: deque[np.ndarray] = deque(maxlen=PROP_HIST)
    for _ in range(PROP_HIST):
        prop_deque.append(env.get_zero_oracle_50hz_vec())

    stasis_deque: deque[tuple[np.ndarray, float, np.ndarray, float, float]] = deque(maxlen=135)
    snap_list: list[tuple[LocoMan6CatSnapshot, int, np.ndarray, np.ndarray]] = []
    ever_engaged_pure = False

    act_queue: deque[np.ndarray] = deque()
    steer_ticks_remaining = 0
    active_steer_badge = ''
    last_steer_end_step = -200
    interventions: list[dict[str, Any]] = []
    used_alphas: list[np.ndarray] = []

    is_cf_mode = mode in ('cf_harvest_round1', 'cf_harvest_round2')
    is_rft_mode = mode == 'rft_harvest'
    branch_anchor: tuple[LocoMan6CatSnapshot, int, np.ndarray, np.ndarray] | None = None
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
    hud_frames: list[np.ndarray] = []

    v_dyn_live = 0.92
    v_prog_live = 0.88
    cliff_hold = 0

    done = False
    outcome = 'running'
    info: dict[str, Any] = {}
    max_ep_steps = int(env.spec['max_steps_50hz'])
    min_stasis_online = min(265, max(190, int(0.36 * max_ep_steps)))

    def flush_branch_to_critic(branch_outcome: str, end_step: int) -> None:
        if collect_buffers is None or not branch_critic_steps:
            return
        fell_branch = branch_outcome == 'fall_down'
        succ_branch = branch_outcome == 'success'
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
                collect_buffers['imgs'].append(thumb)
                collect_buffers['props'].append(phist)
                collect_buffers['acts'].append(afeat)
                collect_buffers['y_dyn'].append(yd)
                collect_buffers['y_prog'].append(0.0 if yp == 0.5 else yp)
        branch_critic_steps.clear()

    while not done:
        if is_cf_mode and anchors_used == 0 and steer_ticks_remaining == 0 and env.step_50hz % 5 == 0:
            snap_list.append(
                (
                    env.take_snapshot(),
                    len(rec_frames),
                    preprocess_ego_thumb(obs['_raw_ego_rgb']),
                    np.stack(list(prop_deque), axis=0),
                )
            )

        d = env.mjData
        _, tilt_deg, roll_deg = env.check_fall()
        omega = float(np.linalg.norm(d.qvel[3:6]))
        p_xy = d.qpos[0:2].copy()
        p_z = float(d.qpos[2])
        w_vec = np.concatenate([d.xpos[env._lw_id] - d.xpos[env._pelvis_id], d.xpos[env._rw_id] - d.xpos[env._pelvis_id]])
        stasis_deque.append((p_xy, p_z, w_vec, env.last_lhc, env.last_rhc))

        # Squat-safe dynamic balance cliff: low-omega forward pitch during floor squats is NOT a fall!
        imu_cliff = (
            tilt_deg >= 63.0
            or (tilt_deg >= 54.0 and omega >= 1.85)
            or abs(roll_deg) >= 28.5
            or omega >= 3.6
        )
        cliff_hold = (cliff_hold + 1) if imu_cliff else 0

        is_stalled = False
        min_stasis_step = 165 if is_cf_mode else min_stasis_online
        if len(stasis_deque) >= 135 and env.step_50hz >= min_stasis_step and (env.step_50hz - last_steer_end_step) >= 135:
            p0, z0, w0, l0, r0 = stasis_deque[0]
            max_p_disp = max(float(np.linalg.norm(px - p0)) for px, _, _, _, _ in stasis_deque)
            max_z_disp = max(abs(pz - z0) for _, pz, _, _, _ in stasis_deque)
            max_w_disp = max(float(np.linalg.norm(wv - w0)) for _, _, wv, _, _ in stasis_deque)
            max_h_disp = max(max(abs(lh - l0), abs(rh - r0)) for _, _, _, lh, rh in stasis_deque)
            if max_p_disp < 0.062 and max_z_disp < 0.052 and max_w_disp < 0.058 and max_h_disp < 0.12:
                is_stalled = True

        # --- ONLINE SCRIPT-FREE MANIFOLD FLOW GUIDANCE + TANGENT STEERING + 50Hz LATENT CBF ---
        if mode == 'online_manifold_vphi' and steer_ticks_remaining == 0 and (env.step_50hz - last_steer_end_step) >= 80:
            prop_arr = np.stack(list(prop_deque), axis=0)
            if len(act_queue) == 0:
                _, f_info = steerer.sample_flow_chunks(
                    obs,
                    num_particles=(4 if (critic is not None and flow_guidance_scale > 0.0) else 1),
                    critic=critic,
                    ego_rgb_u8=obs['_raw_ego_rgb'],
                    prop_hist_16=prop_arr,
                    flow_guidance_scale=flow_guidance_scale if critic is not None else 0.0,
                    apply_fsq=False,
                )
                chunk40 = f_info['best_chunk']
                v_dyn_live, v_prog_live = f_info['best_v_dyn'], f_info['best_v_prog']
                for a in chunk40[:10]:
                    act_queue.append(a)

            if critic is not None and len(act_queue) > 0 and (tilt_deg >= 40.0 or abs(roll_deg) >= 20.0 or omega >= 2.2):
                rem_arr = pad_or_trim_40_np(np.stack(list(act_queue), axis=0))
                vd_arr, vp_arr = critic.predict_probs(obs['_raw_ego_rgb'], prop_arr, [rem_arr], device=critic_device)
                v_dyn_live, v_prog_live = float(vd_arr[0]), float(vp_arr[0])

            if critic is not None and (
                cliff_hold >= 2
                or (v_dyn_live < 0.34 and ((tilt_deg >= 52.0 and omega >= 1.65) or abs(roll_deg) >= 25.0 or omega >= 2.5))
            ):
                cliff_hold = 0
                rem_arr = pad_or_trim_40_np(np.stack(list(act_queue), axis=0)) if len(act_queue) > 0 else np.zeros((40, 66), dtype=np.float32)
                cbf_res = critic.project_50hz_latent_cbf(
                    ego_rgb_u8=obs['_raw_ego_rgb'],
                    prop_hist_16=prop_arr,
                    rem_chunk=rem_arr,
                    manifold=manifold,
                    device=critic_device,
                )
                cbf_seq = cbf_res['cbf_chunk']
                v_dyn_live, v_prog_live = cbf_res['v_dyn_after'], cbf_res['v_prog_after']
                act_queue.clear()
                for a in cbf_seq:
                    act_queue.append(a)
                steer_ticks_remaining = len(cbf_seq)
                active_steer_badge = f"50Hz LATENT CBF (b={cbf_res['beta_eq']:.2f})"
                interventions.append({
                    'step': env.step_50hz,
                    'trigger': 'latent_cbf_50hz',
                    'alpha_norm': round(cbf_res['alpha_norm'], 3),
                    'v_dyn': round(v_dyn_live, 3),
                })

            elif is_stalled and len(interventions) < 3 and critic is not None:
                stasis_deque.clear()
                chunks_6, f6_info = steerer.sample_flow_chunks(
                    obs,
                    num_particles=6,
                    critic=critic,
                    ego_rgb_u8=obs['_raw_ego_rgb'],
                    prop_hist_16=prop_arr,
                    flow_guidance_scale=max(0.22, flow_guidance_scale * 1.5),
                    apply_fsq=False,
                )
                nom_v_score = float(f6_info['best_v_dyn'] * f6_info['best_v_prog'])
                tan_res = critic.optimize_tangent_steering(
                    ego_rgb_u8=obs['_raw_ego_rgb'],
                    prop_hist_16=prop_arr,
                    base_flow_chunks=chunks_6,
                    manifold=manifold,
                    prev_alphas=used_alphas,
                    num_particles=24,
                    grad_steps=18,
                    seed=env.task_index * 101 + env.scene_idx * 37 + len(interventions),
                    device=critic_device,
                )
                tan_v_score = float(tan_res['best_v_dyn'] * tan_res['best_v_prog'])
                if tan_v_score > nom_v_score + 0.055:
                    s_seq = tan_res['best_chunk']
                    best_alpha = tan_res['best_alpha']
                    used_alphas.append(best_alpha)
                    v_dyn_live, v_prog_live = tan_res['best_v_dyn'], tan_res['best_v_prog']
                    act_queue.clear()
                    for a in s_seq:
                        act_queue.append(a)
                    steer_ticks_remaining = len(s_seq)
                    anorm = float(np.linalg.norm(best_alpha))
                    active_steer_badge = f'MANIFOLD GRAD ||a||={anorm:.2f}'
                    interventions.append({
                        'step': env.step_50hz,
                        'trigger': 'manifold_tangent_grad',
                        'alpha_norm': round(anorm, 3),
                        'v_dyn': round(v_dyn_live, 3),
                        'v_prog': round(v_prog_live, 3),
                    })

        if len(act_queue) == 0:
            prop_arr = np.stack(list(prop_deque), axis=0)
            if mode == 'online_manifold_vphi' and critic is not None:
                _, f_info = steerer.sample_flow_chunks(
                    obs,
                    num_particles=(4 if flow_guidance_scale > 0.0 else 1),
                    critic=critic,
                    ego_rgb_u8=obs['_raw_ego_rgb'],
                    prop_hist_16=prop_arr,
                    flow_guidance_scale=flow_guidance_scale,
                    apply_fsq=False,
                )
                chunk40 = f_info['best_chunk']
                v_dyn_live, v_prog_live = f_info['best_v_dyn'], f_info['best_v_prog']
            else:
                chunks_1, _ = steerer.sample_flow_chunks(obs, num_particles=1, apply_fsq=False)
                chunk40 = chunks_1[0]
                if critic is not None:
                    vd_a, vp_a = critic.predict_probs(obs['_raw_ego_rgb'], prop_arr, [chunk40], device=critic_device)
                    v_dyn_live, v_prog_live = float(vd_a[0]), float(vp_a[0])

            if collect_buffers is not None and steer_ticks_remaining == 0:
                branch_critic_steps.append((
                    preprocess_ego_thumb(obs['_raw_ego_rgb']),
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
                active_steer_badge = ''

        d = env.mjData
        if is_cf_mode or is_rft_mode:
            rec_frames.append({
                'ego_rgb': obs['_raw_ego_rgb'].copy(),
                'state43': env.get_flat_state43().astype(np.float64),
                'eef14': np.concatenate(
                    [d.xpos[env._lw_id], d.xquat[env._lw_id], d.xpos[env._rw_id], d.xquat[env._rw_id]]
                ).astype(np.float64),
                'root_quat': d.qpos[3:7].copy().astype(np.float64),
                'proj_grav': projected_gravity(d.qpos[3:7]).astype(np.float64),
                'motion_token': act66[:64].copy().astype(np.float64),
                'lhc': float(act66[64]),
                'rhc': float(act66[65]),
                'is_steered': is_steered_tick,
            })

        if record_video_path is not None and env.step_50hz % 2 == 0:
            badge = active_steer_badge if is_steered_tick else ('FLOW+V_PHI' if mode == 'online_manifold_vphi' else 'VLA POLICY')
            hud_frames.append(
                env.render_dual_hud(
                    ego_rgb=obs['_raw_ego_rgb'],
                    title=video_title,
                    v_dyn=v_dyn_live if critic is not None else None,
                    v_prog=v_prog_live if critic is not None else None,
                    badge=badge,
                )
            )

        obs, info, done, outcome = env.step(act66, render_obs=True)
        sim_steps_consumed += 1
        if anchors_used == 0 and info.get('ever_engaged', False):
            ever_engaged_pure = True
        prop_deque.append(env.get_zero_oracle_50hz_vec())

        # --- OFFLINE COUNTERFACTUAL MANIFOLD BOUNDARY PROBING (TRAIN_RAW SCENES ONLY!) ---
        trigger_cf = False
        cf_reason = ''
        if is_cf_mode:
            if done and outcome in ('fall_down', 'timeout'):
                trigger_cf = True
                cf_reason = outcome
            elif not done and is_stalled and steer_ticks_remaining == 0:
                trigger_cf = True
                cf_reason = 'stance_deadlock'

        if trigger_cf:
            flush_branch_to_critic('fall_down' if cf_reason == 'fall_down' else 'timeout', env.step_50hz)
            if branch_anchor is not None and active_cand_feat is not None:
                anchor_neg_feats.append(active_cand_feat)
                if collect_buffers is not None:
                    anc_thumb, anc_prop = branch_anchor[2], branch_anchor[3]
                    for _ in range(2):
                        collect_buffers['imgs'].append(anc_thumb)
                        collect_buffers['props'].append(anc_prop)
                        collect_buffers['acts'].append(active_cand_feat)
                        collect_buffers['y_dyn'].append(0.0 if cf_reason == 'fall_down' else 1.0)
                        collect_buffers['y_prog'].append(0.0)
                active_cand_feat = None

            need_new_anchor = (branch_anchor is None) or (branch_cursor >= len(branch_candidates))
            if need_new_anchor and anchors_used < max_anchors and len(snap_list) >= 3:
                if anchors_used == 0 and cf_reason == 'fall_down':
                    idx = max(1, len(snap_list) - 14)
                elif anchors_used == 0 and ever_engaged_pure:
                    back_snaps = 22 if cf_reason == 'stance_deadlock' else 36
                    idx = max(1, len(snap_list) - back_snaps)
                else:
                    idx = 1
                    anchors_used = max_anchors - 1

                branch_anchor = snap_list[idx]
                snap_anc, rec_len, anc_thumb, anc_prop = branch_anchor
                branch_cursor = 0
                anchors_used += 1
                anchor_neg_feats = []

                if len(rec_frames) > rec_len:
                    neg_seq = np.array(
                        [
                            np.concatenate([f['motion_token'], [f['lhc'], f['rhc']]])
                            for f in rec_frames[rec_len : min(len(rec_frames), rec_len + CRITIC_HORIZON)]
                        ],
                        dtype=np.float32,
                    )
                    vla_neg_feat = summarize_action_chunk40_np(neg_seq)
                    anchor_neg_feats.append(vla_neg_feat)
                    pending_is_dyn = 1.0 if cf_reason == 'fall_down' else 0.0
                    if collect_buffers is not None:
                        for _ in range(3):
                            collect_buffers['imgs'].append(anc_thumb)
                            collect_buffers['props'].append(anc_prop)
                            collect_buffers['acts'].append(vla_neg_feat)
                            collect_buffers['y_dyn'].append(0.0 if cf_reason == 'fall_down' else 1.0)
                            collect_buffers['y_prog'].append(0.0)

                obs_anc = env.restore_snapshot(snap_anc)
                base_flows, _ = steerer.sample_flow_chunks(
                    obs_anc,
                    num_particles=4,
                    critic=critic if mode == 'cf_harvest_round2' else None,
                    ego_rgb_u8=obs_anc['_raw_ego_rgb'],
                    prop_hist_16=anc_prop,
                    flow_guidance_scale=0.22 if (mode == 'cf_harvest_round2' and critic is not None) else 0.0,
                    apply_fsq=False,
                )

                branch_candidates = []
                if mode == 'cf_harvest_round1' or critic is None:
                    if cf_reason == 'fall_down':
                        branch_candidates.append((coldstart_equilibrium_blend(base_flows[0], manifold), None, 'eq_attractor_blend'))
                    alphas_r1 = manifold.sample_antithetic_orthogonal_alphas(ep_rng, num_pairs=4, radius_range=(2.05, 2.95))
                    for bi, a_vec in enumerate(alphas_r1):
                        c_seq = manifold.synthesize_steered_chunk_np(base_flows[bi % len(base_flows)], a_vec)
                        branch_candidates.append((c_seq, a_vec, f'ortho_tan_{bi}'))
                else:
                    if cf_reason == 'fall_down':
                        cbf_r = critic.project_50hz_latent_cbf(
                            ego_rgb_u8=obs_anc['_raw_ego_rgb'],
                            prop_hist_16=anc_prop,
                            rem_chunk=base_flows[0],
                            manifold=manifold,
                            device=critic_device,
                        )
                        branch_candidates.append((cbf_r['cbf_chunk'], None, 'vphi_latent_cbf'))
                    opt_r = critic.optimize_tangent_steering(
                        ego_rgb_u8=obs_anc['_raw_ego_rgb'],
                        prop_hist_16=anc_prop,
                        base_flow_chunks=base_flows,
                        manifold=manifold,
                        num_particles=28,
                        grad_steps=20,
                        top_k_proposals=5,
                        seed=env.task_index * 199 + env.scene_idx * 53 + pert_seed * 17 + anchors_used,
                        device=critic_device,
                    )
                    for gi, (c_seq, a_vec) in enumerate(zip(opt_r['top_chunks'], opt_r['top_alphas'])):
                        branch_candidates.append((c_seq, a_vec, f'vphi_grad_top{gi}'))
                    alphas_exp = manifold.sample_antithetic_orthogonal_alphas(ep_rng, num_pairs=1, radius_range=(2.3, 3.0))
                    for ei, a_vec in enumerate(alphas_exp):
                        c_seq = manifold.synthesize_steered_chunk_np(base_flows[ei % len(base_flows)], a_vec)
                        branch_candidates.append((c_seq, a_vec, f'explore_tan_{ei}'))

            if branch_anchor is not None and branch_cursor < len(branch_candidates):
                snap_anc, rec_len, anc_thumb, anc_prop = branch_anchor
                cand_seq, cand_alpha, cand_label = branch_candidates[branch_cursor]
                branch_cursor += 1
                cf_branches_attempted += 1

                obs = env.restore_snapshot(snap_anc)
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
                active_steer_badge = cand_label
                active_cand_feat = summarize_action_chunk40_np(cand_seq)

                interventions.append({
                    'step': env.step_50hz,
                    'trigger': f'cf_{cf_reason}',
                    'label': cand_label,
                    'branch_try': branch_cursor,
                    'alpha_norm': round(float(np.linalg.norm(cand_alpha)), 3) if cand_alpha is not None else 0.0,
                })
                done = False
                outcome = 'running'

    flush_branch_to_critic(outcome, env.step_50hz)
    if collect_buffers is not None and outcome == 'success' and branch_anchor is not None and active_cand_feat is not None:
        anc_thumb, anc_prop = branch_anchor[2], branch_anchor[3]
        for _ in range(4):
            collect_buffers['imgs'].append(anc_thumb)
            collect_buffers['props'].append(anc_prop)
            collect_buffers['acts'].append(active_cand_feat)
            collect_buffers['y_dyn'].append(1.0)
            collect_buffers['y_prog'].append(1.0)
        for nf in anchor_neg_feats:
            collect_buffers['pair_imgs'].append(anc_thumb)
            collect_buffers['pair_props'].append(anc_prop)
            collect_buffers['pair_act_pos'].append(active_cand_feat)
            collect_buffers['pair_act_neg'].append(nf)
            collect_buffers['pair_is_dyn'].append(pending_is_dyn)

    if record_video_path is not None and hud_frames:
        end_badge = 'SUCCESS!' if outcome == 'success' else ('FALL DOWN' if outcome == 'fall_down' else 'TIMEOUT')
        final_hud = env.render_dual_hud(
            ego_rgb=obs['_raw_ego_rgb'],
            title=video_title,
            v_dyn=v_dyn_live if critic is not None else None,
            v_prog=v_prog_live if critic is not None else None,
            badge=end_badge,
        )
        for _ in range(20):
            hud_frames.append(final_hud)
        record_video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(record_video_path), hud_frames, fps=25, codec='libx264', quality=8, macro_block_size=8)

    should_keep_frames = (
        (is_cf_mode and outcome == 'success' and len(interventions) > 0)
        or (is_rft_mode and outcome == 'success')
    )
    return {
        'task_id': env.task_id,
        'split': env.split,
        'scene_idx': env.scene_idx,
        'pert_seed': pert_seed,
        'mode': mode,
        'success': outcome == 'success',
        'outcome': outcome,
        'steps_50hz': env.step_50hz,
        'sim_steps_consumed': sim_steps_consumed,
        'sim_time_s': round(env.step_50hz * 0.02, 2),
        'num_interventions': len(interventions),
        'cf_branches_attempted': cf_branches_attempted,
        'interventions': interventions,
        'obj_z': round(float(info.get('obj_z', 0.0)), 3),
        'dist_to_goal_xy': round(float(info.get('dist_to_goal_xy', 0.0)), 3),
        'rec_frames': rec_frames if should_keep_frames else None,
    }


def save_harvested_episode(rescued_dir: Path, t_short: str, sc: int, suite: str, pseed: int, idx: int, tid: str, rec_ep: list[dict[str, Any]]) -> None:
    ego_mp4 = rescued_dir / f'harvest_{t_short}_s{sc:02d}_{suite}_p{pseed}_{idx:04d}.mp4'
    imageio.mimsave(
        str(ego_mp4),
        [f['ego_rgb'] for f in rec_ep],
        fps=50,
        codec='libx264',
        quality=8,
        macro_block_size=8,
    )
    pkl_path = rescued_dir / f'harvest_{t_short}_s{sc:02d}_{suite}_p{pseed}_{idx:04d}.pkl'
    for f in rec_ep:
        f.pop('ego_rgb', None)
    with open(pkl_path, 'wb') as pf:
        pickle.dump({'task_id': tid, 'rec_frames': rec_ep, 'mp4_path': str(ego_mp4)}, pf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-path', required=True)
    ap.add_argument('--mode', choices=['baseline', 'rft_harvest', 'cf_harvest_round1', 'cf_harvest_round2', 'online_manifold_vphi'], required=True)
    ap.add_argument('--split', choices=['eval_official', 'train_raw'], default='eval_official')
    ap.add_argument('--tasks', default=','.join(ALL_SIX_CAT_TASKS))
    ap.add_argument('--scenes', default='0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19')
    ap.add_argument('--suites', default='nominal,perturbed')
    ap.add_argument('--pert-seeds', default='0')
    ap.add_argument('--pert-scale', type=float, default=1.0)
    ap.add_argument('--match-sim-steps-json', default='', help='JSON mapping task_id -> target 50Hz sim step budget for fair RFT parity')
    ap.add_argument('--flow-guidance-scale', type=float, default=0.14)
    ap.add_argument('--critic-ckpt', default='')
    ap.add_argument('--manifold-cache', default='/wuji-vefps-D/wuji-il/yijie/locoman_mvp/checkpoints/sonic_manifold_basis.npz')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--save-critic-npz', default='')
    ap.add_argument('--save-rescued-dir', default='')
    ap.add_argument('--record-scenes', default='')
    ap.add_argument('--video-label', default='')
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    is_train_harvest = args.mode in ('rft_harvest', 'cf_harvest_round1', 'cf_harvest_round2')
    if is_train_harvest:
        assert args.split == 'train_raw', 'FATAL RED LINE: Interactive RFT/CF harvesting is STRICTLY FORBIDDEN on eval_official!'

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifold = build_or_load_sonic_manifold(Path(args.manifold_cache))
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        model_path=args.model_path,
        device=args.device,
    )
    steerer = Gr00tFlowSteerer(policy, manifold=manifold)

    critic = None
    if args.critic_ckpt and Path(args.critic_ckpt).exists():
        critic = DifferentiableViabilityCritic().to(args.device)
        critic.load_state_dict(torch.load(args.critic_ckpt, map_location=args.device))
        critic.eval()

    is_cf = args.mode in ('cf_harvest_round1', 'cf_harvest_round2')
    collect_buffers = (
        {
            'imgs': [], 'props': [], 'acts': [], 'y_dyn': [], 'y_prog': [],
            'pair_imgs': [], 'pair_props': [], 'pair_act_pos': [], 'pair_act_neg': [], 'pair_is_dyn': [],
        }
        if is_cf
        else None
    )

    task_list = [t.strip() for t in args.tasks.split(',') if t.strip()]
    scene_list = [int(s.strip()) for s in args.scenes.split(',') if s.strip()]
    suite_list = [s.strip() for s in args.suites.split(',') if s.strip()]
    pert_seeds = [int(s.strip()) for s in args.pert_seeds.split(',') if s.strip()]
    rec_set = {int(s.strip()) for s in args.record_scenes.split(',') if s.strip()}

    rescued_dir = Path(args.save_rescued_dir) if args.save_rescued_dir else None
    if rescued_dir is not None:
        rescued_dir.mkdir(parents=True, exist_ok=True)
    rescued_idx = 0

    budget_map: dict[str, int] = {}
    if args.match_sim_steps_json and Path(args.match_sim_steps_json).exists():
        budget_map = json.loads(Path(args.match_sim_steps_json).read_text())

    all_results: list[dict[str, Any]] = []
    sim_steps_by_task: dict[str, int] = defaultdict(int)

    for tid in task_list:
        t_short = tid.replace('/', '_')
        if args.mode == 'rft_harvest' and tid in budget_map:
            target_steps = int(budget_map[tid])
            n_disjoint = len(get_disjoint_manifest()[tid])
            ep_counter = 0
            while sim_steps_by_task[tid] < target_steps:
                sc = ep_counter % min(n_disjoint, max(24, len(scene_list)))
                suite = 'nominal' if (ep_counter % 2 == 0) else 'perturbed'
                pseed = ep_counter // 2
                offset = (
                    deterministic_stance_perturbation(sc, pert_seed=pseed, pert_scale=args.pert_scale)
                    if suite == 'perturbed'
                    else None
                )
                env = LocoMan6CatEnv(tid, scene_idx=sc, split='train_raw', render_dual=False)
                res = run_single_episode(
                    env=env,
                    steerer=steerer,
                    manifold=manifold,
                    mode='rft_harvest',
                    stance_offset=offset,
                    pert_seed=pseed,
                    critic=None,
                    critic_device=args.device,
                    flow_guidance_scale=0.0,
                )
                env.close()
                sim_steps_by_task[tid] += int(res['sim_steps_consumed'])
                ep_counter += 1

                rec_ep = res.pop('rec_frames')
                res['suite'] = suite
                res['stance_offset'] = list(offset) if offset is not None else [0.0, 0.0, 0.0]
                all_results.append(res)
                print(
                    f"[rft_harvest] {tid} s{sc:02d} {suite}(p={pseed}) -> succ={res['success']} ({res['outcome']}) "
                    f"steps={sim_steps_by_task[tid]}/{target_steps} harvested={rescued_idx + (1 if rec_ep else 0)}",
                    flush=True,
                )
                if rec_ep is not None and rescued_dir is not None:
                    save_harvested_episode(rescued_dir, t_short, sc, suite, pseed, rescued_idx, tid, rec_ep)
                    rescued_idx += 1
        else:
            for sc in scene_list:
                for suite in suite_list:
                    seeds_for_suite = [0] if suite == 'nominal' else pert_seeds
                    for pseed in seeds_for_suite:
                        offset = (
                            deterministic_stance_perturbation(sc, pert_seed=pseed, pert_scale=args.pert_scale)
                            if suite == 'perturbed'
                            else None
                        )
                        vid_path = None
                        if sc in rec_set and pseed == 0:
                            vid_path = out_dir / 'videos' / f'{t_short}_s{sc:02d}_{suite}.mp4'
                        title = args.video_label or f'{args.mode} | {t_short} s{sc:02d} ({suite})'

                        env = LocoMan6CatEnv(tid, scene_idx=sc, split=args.split, render_dual=(vid_path is not None))
                        res = run_single_episode(
                            env=env,
                            steerer=steerer,
                            manifold=manifold,
                            mode=args.mode,
                            stance_offset=offset,
                            pert_seed=pseed,
                            critic=critic,
                            critic_device=args.device,
                            flow_guidance_scale=args.flow_guidance_scale,
                            record_video_path=vid_path,
                            video_title=title,
                            collect_buffers=collect_buffers,
                        )
                        env.close()
                        sim_steps_by_task[tid] += int(res['sim_steps_consumed'])

                        rec_ep = res.pop('rec_frames')
                        res['suite'] = suite
                        res['stance_offset'] = list(offset) if offset is not None else [0.0, 0.0, 0.0]
                        all_results.append(res)
                        print(
                            f"[{args.mode}|{args.split}] {tid} s{sc:02d} {suite}(p={pseed}) -> succ={res['success']} ({res['outcome']}) "
                            f"t={res['sim_time_s']}s sim_steps={res['sim_steps_consumed']} iv={res['num_interventions']} cf={res['cf_branches_attempted']}",
                            flush=True,
                        )
                        if rec_ep is not None and rescued_dir is not None:
                            save_harvested_episode(rescued_dir, t_short, sc, suite, pseed, rescued_idx, tid, rec_ep)
                            rescued_idx += 1

    (out_dir / 'metrics.json').write_text(json.dumps(all_results, indent=2) + '\n')
    (out_dir / 'sim_budget.json').write_text(json.dumps(dict(sim_steps_by_task), indent=2) + '\n')

    total = len(all_results)
    succ = sum(1 for r in all_results if r['success'])
    falls = sum(1 for r in all_results if r['outcome'] == 'fall_down')
    tot_sim = sum(sim_steps_by_task.values())
    print(
        f'=== SUMMARY [{args.mode}|{args.split}] Total={total} | SR={100*succ/max(1,total):.1f}% ({succ}/{total}) '
        f'| FallRate={100*falls/max(1,total):.1f}% | TotalSimSteps50Hz={tot_sim} | Harvested={rescued_idx} ===',
        flush=True,
    )

    if is_cf and args.save_critic_npz and collect_buffers is not None and len(collect_buffers['imgs']) > 0:
        npz_path = Path(args.save_critic_npz)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        save_kw = {
            'imgs': np.stack(collect_buffers['imgs'], axis=0),
            'props': np.stack(collect_buffers['props'], axis=0),
            'acts': np.stack(collect_buffers['acts'], axis=0),
            'y_dyn': np.asarray(collect_buffers['y_dyn'], dtype=np.float32),
            'y_prog': np.asarray(collect_buffers['y_prog'], dtype=np.float32),
        }
        if len(collect_buffers['pair_imgs']) > 0:
            save_kw['pair_imgs'] = np.stack(collect_buffers['pair_imgs'], axis=0)
            save_kw['pair_props'] = np.stack(collect_buffers['pair_props'], axis=0)
            save_kw['pair_act_pos'] = np.stack(collect_buffers['pair_act_pos'], axis=0)
            save_kw['pair_act_neg'] = np.stack(collect_buffers['pair_act_neg'], axis=0)
            save_kw['pair_is_dyn'] = np.asarray(collect_buffers['pair_is_dyn'], dtype=np.float32)
        np.savez_compressed(npz_path, **save_kw)
        print(
            f"[CriticData6Cat] Saved {npz_path}: {len(collect_buffers['imgs'])} samples, "
            f"{len(collect_buffers['pair_imgs'])} counterfactual pairs, {rescued_idx} rescued episodes",
            flush=True,
        )


if __name__ == '__main__':
    main()
