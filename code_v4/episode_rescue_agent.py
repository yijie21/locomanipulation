"""Episode-Level Multimodal Visual Rescue Agent v4.1 (SAM 3 + Cosmos-Reason2-2B + SONIC/T_perp + V_phi).

Strictly zero-oracle & zero-leakage:
  - Uses ONLY egocentric RGB (head_camera_left), live SAM 3 open-vocabulary 2D masks, Cosmos-Reason2-2B VLM,
    and onboard joint/IMU proprioception (ZERO MuJoCo ground-truth object coordinates!).
  - Multi-stage & squat-descent aware:
    * Detects Stage-1 drawer engagement (close-pull hand/wrist signature) or squat descent (IMU pitch / pelvis_z)
      purely from onboard proprioception + SAM 3 masks, preserving completed sub-stages and choosing between
      in-place semantic manifold tangent steering (T_perp + V_phi) vs. upright planar stance alignment.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MVP = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp')
sys.path.insert(0, str(MVP / 'code_v4'))
sys.path.insert(0, str(MVP / 'code_v3'))
sys.path.insert(0, str(MVP / 'code_v2'))
sys.path.insert(0, str(MVP / 'code'))
sys.path.insert(0, '/wuji-vefps-D/wuji-il/yijie/ws/code/loco/src')

from locomani.tasks.scene.services import Client as Sam3Client
from locomani.tasks.scene.services import unpack_mask
from semantic_stance_actuator import SemanticManifoldProjector, synthesize_semantic_stance_bridge

VLM_PATH = '/wuji-vefps-D/wuji-il/lzicong/checkpoints/Cosmos-Reason2-2B'

TARGET_IDEAL_CY = {
    'Postural-Adaptation/task6': 0.73,
    'Bimanual-Coordination/task6': 0.46,
    'Whole-Body-Coordination/task2': 0.48,
    'Upper-Body-Manipulation/task6': 0.40,
    'Lower-Body-Control/task6': 0.48,
    'Long-Horizon-Execution/task6': 0.60,
}


class EpisodeVisualRescueAgent:
    """Combines SAM 3 2D visual grounding + Cosmos-Reason2-2B VLM diagnosis + calibrated SONIC/T_perp actuation."""

    def __init__(
        self,
        plan_json: Path = MVP / 'code_v4/round3_agent_plan.json',
        sam3_port: int = 18832,
        vlm_device: str = 'cuda:0',
        enable_vlm: bool = True,
    ) -> None:
        self.plan = json.loads(plan_json.read_text()) if plan_json.exists() else {'tasks': {}}
        self.sam3 = Sam3Client(('127.0.0.1', sam3_port))
        self.projector = SemanticManifoldProjector()
        self.vlm_device = vlm_device
        self.enable_vlm = enable_vlm
        self.vlm = None
        self.proc = None
        self.vlm_calls = 0
        self.sam3_calls = 0

        if enable_vlm:
            self.proc = AutoProcessor.from_pretrained(VLM_PATH)
            self.vlm = AutoModelForImageTextToText.from_pretrained(
                VLM_PATH, dtype=torch.bfloat16, device_map=vlm_device
            ).eval()

    def ground_target(self, ego_rgb_u8: np.ndarray, prompts: list[str]) -> dict[str, Any]:
        """Query live SAM 3 server for open-vocabulary target mask geometry in normalized [0,1] image coords."""
        self.sam3_calls += 1
        try:
            rep = self.sam3.call({'image': ego_rgb_u8, 'prompts': prompts})
        except Exception:
            return {'visible': False, 'prompt': '', 'score': 0.0, 'cx': 0.5, 'cy': 0.55, 'area_frac': 0.0, 'y_max': 0.55}

        h, w = ego_rgb_u8.shape[:2]
        tot_px = float(h * w)
        best: dict[str, Any] | None = None
        for p in prompts:
            for sc, pm in rep.get('results', {}).get(p, []):
                m = unpack_mask(pm)
                area = int(m.sum())
                af = area / tot_px
                if area < 30 or af > 0.58:
                    continue
                ys, xs = np.where(m)
                cand = {
                    'visible': True,
                    'prompt': p,
                    'score': float(sc),
                    'cx': float(xs.mean() / w),
                    'cy': float(ys.mean() / h),
                    'area_frac': round(af, 5),
                    'y_min': float(ys.min() / h),
                    'y_max': float(ys.max() / h),
                }
                if best is None or cand['score'] > best['score']:
                    best = cand
        if best is None:
            return {'visible': False, 'prompt': '', 'score': 0.0, 'cx': 0.5, 'cy': 0.55, 'area_frac': 0.0, 'y_max': 0.55}
        return best

    def analyze_onboard_substage(
        self,
        task_id: str,
        snap_list: list[tuple],
        fail_rgb_u8: np.ndarray,
    ) -> dict[str, Any]:
        """Zero-oracle trajectory phase analysis using ONLY onboard proprioception + SAM 3 visual masks."""
        tcfg = self.plan.get('tasks', {}).get(task_id, {})
        p_prompts = tcfg.get('primary_prompts', ['object'])
        n = len(snap_list)
        metas = [s[5] for s in snap_list]

        idx_early = min(2, n - 1)
        g_early = self.ground_target(snap_list[idx_early][2], p_prompts)

        # Find stall onset from onboard motion velocity
        win = 10
        stall_idx = max(3, n - 22)
        if n > win + 4:
            disps = [
                float(np.linalg.norm(metas[i + win]['p_xy'] - metas[i]['p_xy']))
                + abs(float(metas[i + win]['p_z'] - metas[i]['p_z']))
                + 0.7 * float(np.linalg.norm(metas[i + win]['w_vec'] - metas[i]['w_vec']))
                for i in range(n - win)
            ]
            peak_i = int(np.argmax(disps)) if disps else 0
            for i in range(max(2, peak_i), len(disps)):
                if disps[i] < 0.068:
                    stall_idx = i
                    break

        # 1. Multi-stage drawer-pull or grasp engagement signature (purely onboard hand + wrist/pelvis motion)
        closed_indices = [i for i, m in enumerate(metas) if (m['lhc'] > 0.40 or m['rhc'] > 0.40) and i >= 4]
        had_hand_engagement = False
        if closed_indices:
            c0 = closed_indices[0]
            c1 = closed_indices[-1]
            wrist_pull = float(np.linalg.norm(metas[c1]['w_vec'] - metas[max(0, c0 - 3)]['w_vec']))
            base_shift = float(np.linalg.norm(metas[c1]['p_xy'] - metas[max(0, c0 - 3)]['p_xy']))
            if wrist_pull > 0.055 or base_shift > 0.045:
                had_hand_engagement = True

        # 2. Squat / torso-bend descent signature on floor tasks (purely onboard IMU tilt + pelvis height)
        max_tilt = max((float(m['tilt']) for m in metas), default=0.0)
        min_pz = min((float(m['p_z']) for m in metas), default=0.79)
        entered_squat_workspace = (task_id == 'Postural-Adaptation/task6') and (
            max_tilt >= 18.0 or min_pz <= 0.755 or n >= 28
        )

        # 3. Genuine object lift check (standing upright holding object with visual displacement)
        object_lifted = False
        if closed_indices and (metas[-1]['lhc'] > 0.45 or metas[-1]['rhc'] > 0.45) and metas[-1]['p_z'] > 0.72:
            g_fail = self.ground_target(fail_rgb_u8, p_prompts)
            if g_early['visible'] and g_fail['visible']:
                vis_disp = float(np.hypot(g_fail['cx'] - g_early['cx'], g_fail['cy'] - g_early['cy']))
                if vis_disp > 0.24 or (g_fail['area_frac'] / max(1e-5, g_early['area_frac'])) > 2.2:
                    object_lifted = True

        return {
            'g_early': g_early,
            'stall_idx': stall_idx,
            'had_hand_engagement': had_hand_engagement,
            'entered_squat_workspace': entered_squat_workspace,
            'object_lifted': object_lifted,
        }

    def query_vlm_diagnosis(
        self,
        task_prompt: str,
        anc_rgb_u8: np.ndarray,
        fail_rgb_u8: np.ndarray,
        g_anc: dict[str, Any],
        meta_anc: dict[str, Any],
        cf_reason: str,
        in_workspace_mode: bool,
    ) -> dict[str, Any]:
        if not self.enable_vlm or self.vlm is None or self.proc is None:
            return {}
        self.vlm_calls += 1
        im_a = Image.fromarray(cv2.resize(anc_rgb_u8, (224, 224), interpolation=cv2.INTER_AREA))
        im_f = Image.fromarray(cv2.resize(fail_rgb_u8, (224, 224), interpolation=cv2.INTER_AREA))
        txt_prompt = (
            f'Task: {task_prompt}\n'
            f'Failure: {cf_reason}, in_workspace={in_workspace_mode}, pelvis_z={meta_anc["p_z"]:.2f}m. '
            f'SAM3 target: visible={g_anc["visible"]}, cx={g_anc["cx"]:.2f}, cy={g_anc["cy"]:.2f}.\n'
            'Prescribe stance adjustment in strict JSON: '
            '{"action":"fine_manifold"|"step_closer"|"step_back"|"turn_align", '
            '"dx_cm":int(-13..14), "dy_cm":int(-10..10), "dyaw_deg":int(-18..18)}'
        )
        msgs = [{
            'role': 'user',
            'content': [
                {'type': 'image', 'image': im_a},
                {'type': 'image', 'image': im_f},
                {'type': 'text', 'text': txt_prompt},
            ],
        }]
        chat = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.proc(text=[chat], images=[im_a, im_f], return_tensors='pt').to(self.vlm_device)
        with torch.inference_mode():
            out = self.vlm.generate(**inp, max_new_tokens=44, do_sample=False)
        raw = self.proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r'\{.*\}', raw, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return {'raw': raw[:80]}
        return {'raw': raw[:80]}

    def select_causal_anchor(
        self,
        task_id: str,
        snap_list: list[tuple],
        fail_rgb_u8: np.ndarray,
        cf_reason: str,
        anchors_used: int,
        prev_anchor_idx: int = -1,
    ) -> tuple[int, dict[str, Any], bool]:
        """Return (anchor_idx, g_anc, prefer_in_place_manifold)."""
        n = len(snap_list)
        tcfg = self.plan.get('tasks', {}).get(task_id, {})
        p_prompts = tcfg.get('primary_prompts', ['object'])
        s_prompts = tcfg.get('secondary_prompts', ['table'])

        if cf_reason == 'fall_down':
            idx = max(1, n - 12)
            return idx, self.ground_target(snap_list[idx][2], p_prompts), True

        phase = self.analyze_onboard_substage(task_id, snap_list, fail_rgb_u8)
        g_early = phase['g_early']
        stall_idx = phase['stall_idx']

        # Case 1: Multi-stage Long-Horizon or Squat Descent or Lifted Object -> preserve Stage-1 / Squat progress first!
        preserve_progress_first = (
            phase['object_lifted']
            or phase['entered_squat_workspace']
            or (task_id in ('Long-Horizon-Execution/task6', 'Whole-Body-Coordination/task2') and phase['had_hand_engagement'])
        )

        if preserve_progress_first:
            if anchors_used == 0:
                back = 20 if cf_reason == 'stance_deadlock' else 32
                idx = max(2, min(n - back, stall_idx - 6)) if n > back + 3 else max(2, stall_idx - 6)
                prompts_use = s_prompts if phase['object_lifted'] else p_prompts
                return idx, self.ground_target(snap_list[idx][2], prompts_use), True
            else:
                # Anchor 2 fallback: early arrival stance alignment at t=0.2s
                idx = min(2, n - 1)
                return idx, g_early, False

        # Case 2: Single-stage pre-contact alignment error (Upper-Body, Bimanual, Lower-Body, Whole-Body, or unengaged Long-Horizon)
        if anchors_used == 0:
            idx = min(2, n - 1)
            return idx, g_early, False
        else:
            idx = max(3, min(n - 12, stall_idx - 7))
            if abs(idx - prev_anchor_idx) <= 3:
                idx = max(3, min(n - 8, n // 2))
            return idx, self.ground_target(snap_list[idx][2], p_prompts), True

    def propose_rescue_candidates(
        self,
        *,
        env,
        task_id: str,
        task_prompt: str,
        anc_rgb_u8: np.ndarray,
        fail_rgb_u8: np.ndarray,
        anc_prop16: np.ndarray,
        meta_anc: dict[str, Any],
        g_anc: dict[str, Any],
        stage1_done: bool,  # True => prefer_in_place_manifold (mid-squat / open-drawer / carrying object)
        base_flows: np.ndarray,
        manifold,
        critic,
        cf_reason: str,
        critic_device: str = 'cuda:0',
        seed: int = 0,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray | None, str]], dict[str, Any]]:
        in_workspace_mode = bool(stage1_done)
        vlm_out = self.query_vlm_diagnosis(task_prompt, anc_rgb_u8, fail_rgb_u8, g_anc, meta_anc, cf_reason, in_workspace_mode)

        ideal_cy = TARGET_IDEAL_CY.get(task_id, 0.56)
        if g_anc['visible']:
            err_x = g_anc['cx'] - 0.50
            err_y = ideal_cy - g_anc['cy']
            dyaw_sam = float(np.clip(-32.0 * err_x, -17.0, 17.0))
            dy_sam = float(np.clip(-0.22 * err_x, -0.10, 0.10))
            if task_id in ('Long-Horizon-Execution/task6', 'Whole-Body-Coordination/task2') and not in_workspace_mode:
                # Outward-opening top drawer needs standoff clearance so drawer doesn't hit torso!
                dx_sam = -0.075 if g_anc['cy'] > 0.62 else +0.065
            elif g_anc['y_max'] > 0.93:
                dx_sam = -0.105
            else:
                raw_dx = 0.55 * err_y
                if abs(raw_dx) < 0.085:
                    raw_dx = 0.105 if err_y >= -0.02 else -0.095
                dx_sam = float(np.clip(raw_dx, -0.13, 0.145))
        else:
            dyaw_sam, dy_sam, dx_sam = 0.0, 0.0, -0.095

        vlm_dx = float(np.clip(float(vlm_out.get('dx_cm', 0.0)) * 0.01, -0.14, 0.14)) if isinstance(vlm_out.get('dx_cm'), (int, float)) else dx_sam
        vlm_dy = float(np.clip(float(vlm_out.get('dy_cm', 0.0)) * 0.01, -0.10, 0.10)) if isinstance(vlm_out.get('dy_cm'), (int, float)) else dy_sam
        vlm_yaw = float(np.clip(float(vlm_out.get('dyaw_deg', 0.0)), -17.0, 17.0)) if isinstance(vlm_out.get('dyaw_deg'), (int, float)) else dyaw_sam
        if abs(vlm_dx) < 0.02:
            vlm_dx = dx_sam

        dx_cmd = float(np.clip(0.76 * dx_sam + 0.24 * vlm_dx, -0.14, 0.145))
        dy_cmd = float(np.clip(0.78 * dy_sam + 0.22 * vlm_dy, -0.10, 0.10))
        dyaw_cmd = float(np.clip(0.78 * dyaw_sam + 0.22 * vlm_yaw, -17.0, 17.0))

        cands: list[tuple[np.ndarray, np.ndarray | None, str]] = []
        if cf_reason == 'fall_down' and critic is not None:
            cbf_r = critic.project_50hz_latent_cbf(
                ego_rgb_u8=anc_rgb_u8,
                prop_hist_16=anc_prop16,
                rem_chunk=base_flows[0],
                manifold=manifold,
                device=critic_device,
            )
            cands.append((cbf_r['cbf_chunk'], None, 'agent_cbf_stabilize'))

        alpha_sem = self.projector.project(dx_m=dx_cmd, dy_m=dy_cmd, dyaw_deg=dyaw_cmd, max_norm=2.65)
        if critic is not None:
            opt_r = critic.optimize_tangent_steering(
                ego_rgb_u8=anc_rgb_u8,
                prop_hist_16=anc_prop16,
                base_flow_chunks=base_flows,
                manifold=manifold,
                num_particles=24,
                grad_steps=18,
                top_k_proposals=3,
                seed=seed,
                device=critic_device,
            )
            c_sem_tan = manifold.synthesize_steered_chunk_np(base_flows[0], alpha_sem)
        else:
            rng = np.random.default_rng(seed)
            als = manifold.sample_antithetic_orthogonal_alphas(rng, num_pairs=2, radius_range=(2.15, 2.85))
            opt_r = {
                'top_chunks': [manifold.synthesize_steered_chunk_np(base_flows[i % len(base_flows)], als[i]) for i in range(3)],
                'top_alphas': als[:3],
            }
            c_sem_tan = manifold.synthesize_steered_chunk_np(base_flows[0], alpha_sem)

        if in_workspace_mode:
            # Mid-squat / open-drawer / object-held: wrist-preserving continuous manifold tangent steering in T_perp!
            if len(opt_r['top_chunks']) > 0:
                cands.append((opt_r['top_chunks'][0], opt_r['top_alphas'][0], 'agent_vphi_tan0'))
            cands.append((c_sem_tan, alpha_sem, 'agent_sem_manifold'))
            for gi in range(1, len(opt_r['top_chunks'])):
                cands.append((opt_r['top_chunks'][gi], opt_r['top_alphas'][gi], f'agent_vphi_tan{gi}'))
            if len(cands) < 4:
                c_opp = manifold.synthesize_steered_chunk_np(base_flows[min(1, len(base_flows)-1)], -0.85 * alpha_sem)
                cands.append((c_opp, -0.85 * alpha_sem, 'agent_sem_opp'))
            max_k = 4
        else:
            # Early upright arrival alignment: SAM3+VLM planar step/yaw bridge -> Manifold tangent -> Standoff bridge
            bridge_1 = synthesize_semantic_stance_bridge(
                env, dx_m=dx_cmd, dy_m=dy_cmd, dyaw_deg=dyaw_cmd, squat_target_z=None, hold_upper_body=True
            )
            cands.append((bridge_1, None, 'agent_step_align'))
            cands.append((c_sem_tan, alpha_sem, 'agent_sem_manifold'))
            alt_dx = (-0.095 if dx_cmd > 0.0 else +0.11)
            bridge_2 = synthesize_semantic_stance_bridge(
                env, dx_m=alt_dx, dy_m=dy_cmd, dyaw_deg=dyaw_cmd, squat_target_z=None, hold_upper_body=True
            )
            cands.append((bridge_2, None, 'agent_standoff_align'))
            max_k = 3

        diag = {
            'sam3': g_anc,
            'in_workspace_mode': in_workspace_mode,
            'vlm_action': vlm_out.get('action', 'fused'),
            'cmd': {'dx_m': round(dx_cmd, 3), 'dy_m': round(dy_cmd, 3), 'dyaw_deg': round(dyaw_cmd, 1)},
        }
        return cands[:max_k], diag
