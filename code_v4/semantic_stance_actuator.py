"""Unified Semantic-to-SONIC Whole-Body Stance, Squat & Manifold Actuator for Agent-Guided RSI.

Supports two complementary native 66-D SONIC action synthesis modes prescribed by the Visual Rescue Agent
(strictly during offline train_raw trajectory harvesting; NEVER called at blind eval_official test time!):
  1. Mode 'stance_bridge' (Gross Planar Step / Yaw Alignment / Deep Squat via SONIC v1.1 native modes):
     - mode=1 (SLOW_WALK) for planar (dx_m, dy_m) & yaw alignment (dyaw_deg) while holding 17-DoF upper body.
     - mode=4 (IDEL_SQUAT) for controlled pelvis height lowering (dz in [-0.12m, -0.06m]) + natural forward torso pitch.
  2. Mode 'manifold_tangent' (Fine In-Place Continuous Trajectory Adjustment in T_perp + V_phi):
     - Uses calibrated M_sem_to_alpha in R^{16x5} (semantic_manifold_map.npz) + V_phi Riemannian gradient refinement
       on top of the VLAs 40-step flow chunk, preserving simultaneous fine wrist/hand contact.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

import numpy as np

MVP = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp')
sys.path.insert(0, str(MVP / 'code_v3'))
sys.path.insert(0, str(MVP / 'code_v2'))
sys.path.insert(0, str(MVP / 'code'))

from locoman_sonic_env import BODY29_QPOS_IDX, Sonic11PlannerEncoder
from locoman_6cat_env import LocoMan6CatEnv, get_boot_planner


class SemanticManifoldProjector:
    """Maps 5-D semantic delta (dx_m, dy_m, dyaw_rad, dz_m, dpitch_rad) -> 16-D alpha in T_perp."""

    def __init__(self, map_npz: Path = MVP / 'checkpoints/semantic_manifold_map.npz') -> None:
        data = np.load(map_npz)
        self.M = data['M_sem_to_alpha'].astype(np.float32)  # [16, 5]

    def project(
        self,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dyaw_deg: float = 0.0,
        dz_m: float = 0.0,
        dpitch_deg: float = 0.0,
        max_norm: float = 2.65,
    ) -> np.ndarray:
        u = np.array(
            [dx_m, dy_m, np.deg2rad(dyaw_deg), dz_m, np.deg2rad(dpitch_deg)],
            dtype=np.float32,
        )
        alpha = self.M @ u
        nrm = float(np.linalg.norm(alpha))
        if nrm > max_norm and nrm > 1e-6:
            alpha = alpha * (max_norm / nrm)
        elif nrm < 1.35 and nrm > 1e-6:
            alpha = alpha * (1.55 / nrm)
        return alpha.astype(np.float32)


def synthesize_semantic_stance_bridge(
    env: LocoMan6CatEnv,
    dx_m: float = 0.0,
    dy_m: float = 0.0,
    dyaw_deg: float = 0.0,
    squat_target_z: float | None = None,
    hold_upper_body: bool = True,
    pe: Sonic11PlannerEncoder | None = None,
) -> np.ndarray:
    """Synthesize [T_ticks, 66] native SONIC v1.1 tokens for Agent-prescribed stance/squat correction."""
    if pe is None:
        pe = get_boot_planner()

    d = env.mjData
    base_quat = d.qpos[3:7].copy()
    body_q = d.qpos[BODY29_QPOS_IDX].copy()
    cur_z = float(d.qpos[2])
    lhc = float(env.last_lhc)
    rhc = float(env.last_rhc)

    z_goal = float(np.clip(squat_target_z if squat_target_z is not None else cur_z, 0.53, 0.79))
    wants_squat = (squat_target_z is not None) and (z_goal < cur_z - 0.04)
    dist_xy = float(np.hypot(dx_m, dy_m))
    abs_yaw = abs(float(dyaw_deg))

    seq: list[np.ndarray] = []

    # Optional Stage 1: Planar step / yaw alignment if needed before or without squat
    if dist_xy >= 0.03 or abs_yaw >= 5.0:
        if dist_xy >= 0.025:
            mv_dir = (float(dx_m / dist_xy), float(dy_m / dist_xy), 0.0)
            vel = float(np.clip(0.22 + 0.55 * dist_xy, 0.22, 0.36))
            walk_ticks = int(np.clip(round((dist_xy / max(vel * 0.62, 0.12)) * 50.0), 24, 54))
        else:
            mv_dir = (1.0, 0.0, 0.0)
            vel = 0.22
            walk_ticks = int(np.clip(round((abs_yaw / 28.0) * 38.0), 22, 44))

        plan_w = pe.plan_locomotion(
            base_quat=base_quat,
            body_q_mujoco=body_q,
            current_pelvis_z=cur_z,
            mode=1,
            target_vel=vel,
            move_dir_local=mv_dir,
            face_yaw_delta_rad=float(np.deg2rad(dyaw_deg)),
            preserve_squat_z=True,
            hold_upper_body=hold_upper_body,
        )
        for _ in range(walk_ticks):
            tok = pe.encode_step(base_quat, advance=True)
            seq.append(np.concatenate([tok, [lhc, rhc]]))

        end_idx = min(walk_ticks - 1, plan_w.num_frames - 1)
        next_quat = plan_w.quat_world[end_idx]
        next_q = plan_w.final_q_mujoco
    else:
        next_quat = base_quat
        next_q = body_q

    # Stage 2: Either controlled IDEL_SQUAT (mode=4) or brief upright settle (mode=0)
    if wants_squat:
        pe.plan_locomotion(
            base_quat=next_quat,
            body_q_mujoco=next_q,
            current_pelvis_z=z_goal,
            mode=4,  # IDEL_SQUAT: lowers pelvis + pitches torso toward floor target!
            target_vel=0.0,
            move_dir_local=(1.0, 0.0, 0.0),
            face_yaw_delta_rad=0.0,
            preserve_squat_z=True,
            hold_upper_body=hold_upper_body,
        )
        squat_ticks = 46 if len(seq) == 0 else 36
        for _ in range(squat_ticks):
            tok = pe.encode_step(base_quat, advance=True)
            seq.append(np.concatenate([tok, [lhc, rhc]]))
    else:
        pe.plan_locomotion(
            base_quat=next_quat,
            body_q_mujoco=next_q,
            current_pelvis_z=cur_z,
            mode=0,
            target_vel=0.0,
            move_dir_local=(1.0, 0.0, 0.0),
            preserve_squat_z=True,
            hold_upper_body=hold_upper_body,
        )
        for _ in range(14):
            tok = pe.encode_step(base_quat, advance=True)
            seq.append(np.concatenate([tok, [lhc, rhc]]))

    return np.asarray(seq, dtype=np.float32)
