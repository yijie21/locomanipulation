"""Calibrate the physical body-frame semantics of SONICs 16-D Manipulation-Null Stance Manifold T_perp.

Probes +-a0 * e_k (k=0..15) across multiple train_raw task stances (standing + approach) for 48 steps (0.96s @ 50Hz)
and fits a regularized semantic-to-manifold mapping:
    u_sem = (dx_fwd_m, dy_left_m, dyaw_rad, dz_pelvis_m, dpitch_rad)  -->  alpha in R^16
with ZERO privileged test-time state and ZERO external planner.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
sys.path.insert(0, str(MVP / "code_v3"))
sys.path.insert(0, str(MVP / "code_v2"))
sys.path.insert(0, str(MVP / "code"))

from locoman_6cat_env import LocoMan6CatEnv
from sonic_latent_manifold import build_or_load_sonic_manifold


def quat_to_yaw_pitch(q_wxyz: np.ndarray) -> tuple[float, float]:
    w, x, y, z = [float(v) for v in q_wxyz]
    # yaw (Z-axis)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = float(np.arctan2(siny_cosp, cosy_cosp))
    # forward pitch around local Y-axis
    sinp = np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
    pitch = float(np.arcsin(sinp))
    return yaw, pitch


def wrap_angle(rad: float) -> float:
    return float((rad + np.pi) % (2.0 * np.pi) - np.pi)


def measure_displacement(env: LocoMan6CatEnv, snap, chunk48: np.ndarray) -> dict[str, float]:
    env.restore_snapshot(snap)
    d = env.mjData
    xy0 = d.qpos[0:2].copy()
    z0 = float(d.qpos[2])
    yaw0, pitch0 = quat_to_yaw_pitch(d.qpos[3:7])
    c0, s0 = np.cos(-yaw0), np.sin(-yaw0)

    fell = False
    for t in range(len(chunk48)):
        _, _, done, outcome = env.step(chunk48[t], render_obs=False)
        if outcome == "fall_down":
            fell = True
            break

    d = env.mjData
    dxy_world = d.qpos[0:2] - xy0
    dx_local = float(c0 * dxy_world[0] - s0 * dxy_world[1])
    dy_local = float(s0 * dxy_world[0] + c0 * dxy_world[1])
    z1 = float(d.qpos[2])
    yaw1, pitch1 = quat_to_yaw_pitch(d.qpos[3:7])
    return {
        "dx": dx_local,
        "dy": dy_local,
        "dyaw": wrap_angle(yaw1 - yaw0),
        "dz": z1 - z0,
        "dpitch": wrap_angle(pitch1 - pitch0),
        "fell": float(fell),
    }


def main() -> None:
    manifold = build_or_load_sonic_manifold(MVP / "checkpoints/sonic_manifold_basis.npz")
    R = manifold.rank
    H = manifold.horizon
    probe_amp = 2.4

    # Neutral stationary chunk around z_eq with open hands
    base_eq = np.zeros((40, 66), dtype=np.float32)
    base_eq[:, :64] = manifold.z_eq_np[None, :]

    probe_tasks = [
        ("Postural-Adaptation/task6", 0),
        ("Upper-Body-Manipulation/task6", 0),
        ("Long-Horizon-Execution/task6", 0),
    ]

    J_list = []
    pos_disp = np.zeros((R, 5), dtype=np.float64)
    neg_disp = np.zeros((R, 5), dtype=np.float64)

    for tid, sc in probe_tasks:
        env = LocoMan6CatEnv(tid, scene_idx=sc, split="train_raw", render_dual=False)
        env.reset(stance_offset_xy_yaw=None, settle_ticks=35)
        snap = env.take_snapshot()

        # Baseline (alpha = 0)
        c_zero = manifold.synthesize_steered_chunk_np(base_eq, np.zeros(R, dtype=np.float32))
        m0 = measure_displacement(env, snap, c_zero)

        J_task = np.zeros((5, R), dtype=np.float64)
        for k in range(R):
            e_pos = np.zeros(R, dtype=np.float32)
            e_pos[k] = probe_amp
            e_neg = -e_pos

            mp = measure_displacement(env, snap, manifold.synthesize_steered_chunk_np(base_eq, e_pos))
            mn = measure_displacement(env, snap, manifold.synthesize_steered_chunk_np(base_eq, e_neg))

            vp = np.array([mp["dx"] - m0["dx"], mp["dy"] - m0["dy"], mp["dyaw"] - m0["dyaw"], mp["dz"] - m0["dz"], mp["dpitch"] - m0["dpitch"]])
            vn = np.array([mn["dx"] - m0["dx"], mn["dy"] - m0["dy"], mn["dyaw"] - m0["dyaw"], mn["dz"] - m0["dz"], mn["dpitch"] - m0["dpitch"]])
            pos_disp[k] += vp / len(probe_tasks)
            neg_disp[k] += vn / len(probe_tasks)
            J_task[:, k] = (vp - vn) / (2.0 * probe_amp)
        J_list.append(J_task)
        env.close()

    J_mean = np.mean(np.stack(J_list, axis=0), axis=0)  # [5, 16]
    print("=== Empirical 5x16 Stance Manifold Jacobian (per unit alpha_k over 0.96s) ===")
    names = ["dx_fwd(m)", "dy_left(m)", "dyaw(deg)", "dz_pelvis(m)", "dpitch(deg)"]
    scales_print = [1.0, 1.0, 180.0 / np.pi, 1.0, 180.0 / np.pi]
    for k in range(R):
        p = pos_disp[k]
        n = neg_disp[k]
        print(
            f"Basis k={k:02d}: "
            f"+{probe_amp}->(dx={p[0]:+.3f}m, dy={p[1]:+.3f}m, yaw={np.degrees(p[2]):+.1f}d, dz={p[3]:+.3f}m, pit={np.degrees(p[4]):+.1f}d) | "
            f"-{probe_amp}->(dx={n[0]:+.3f}m, dy={n[1]:+.3f}m, yaw={np.degrees(n[2]):+.1f}d, dz={n[3]:+.3f}m, pit={np.degrees(n[4]):+.1f}d)"
        )

    # Normalize units so ridge regression weights 0.10m ~ 12deg ~ 0.10m squat equally:
    # unit_scale = [0.10 m, 0.10 m, 0.22 rad (~12.6 deg), 0.10 m, 0.22 rad]
    unit_scale = np.array([0.10, 0.10, 0.22, 0.10, 0.22], dtype=np.float64)
    J_norm = J_mean / unit_scale[:, None]  # [5, 16]
    u, s, vt = np.linalg.svd(J_norm, full_matrices=False)
    print("Normalized Jacobian singular values (for [0.1m, 0.1m, 12.6deg, 0.1m, 12.6deg]):", np.round(s, 3))

    # Damped ridge right-inverse: alpha = J_norm^T (J_norm J_norm^T + lam I)^{-1} (u_des / unit_scale)
    lam = 0.18
    K_norm = J_norm.T @ np.linalg.inv(J_norm @ J_norm.T + lam * np.eye(5))  # [16, 5]
    M_sem_to_alpha = (K_norm / unit_scale[None, :]).astype(np.float32)       # [16, 5]

    # Verify closed-loop physical response of 6 canonical semantic primitives!
    env = LocoMan6CatEnv("Postural-Adaptation/task6", scene_idx=1, split="train_raw", render_dual=False)
    env.reset(stance_offset_xy_yaw=None, settle_ticks=35)
    snap = env.take_snapshot()
    m0 = measure_displacement(env, snap, manifold.synthesize_steered_chunk_np(base_eq, np.zeros(R, dtype=np.float32)))

    primitives = {
        "step_forward_10cm":  np.array([+0.10,  0.00,  0.00,  0.00,  0.00], dtype=np.float32),
        "step_back_10cm":     np.array([-0.10,  0.00,  0.00,  0.00,  0.00], dtype=np.float32),
        "sidestep_left_8cm":  np.array([ 0.00, +0.08,  0.00,  0.00,  0.00], dtype=np.float32),
        "sidestep_right_8cm": np.array([ 0.00, -0.08,  0.00,  0.00,  0.00], dtype=np.float32),
        "turn_left_15deg":    np.array([ 0.00,  0.00, +0.26,  0.00,  0.00], dtype=np.float32),
        "turn_right_15deg":   np.array([ 0.00,  0.00, -0.26,  0.00,  0.00], dtype=np.float32),
        "squat_down_12cm":    np.array([ 0.00,  0.00,  0.00, -0.12, +0.22], dtype=np.float32),
        "step_back_and_squat":np.array([-0.09,  0.00,  0.00, -0.11, +0.18], dtype=np.float32),
    }
    print("\n=== Closed-Loop Physical Verification of Semantic Primitives in T_perp ===")
    verify_report = {}
    for pname, u_des in primitives.items():
        alpha = M_sem_to_alpha @ u_des
        anorm = float(np.linalg.norm(alpha))
        if anorm > 3.2:
            alpha = alpha * (3.2 / anorm)
        mv = measure_displacement(env, snap, manifold.synthesize_steered_chunk_np(base_eq, alpha))
        achieved = {
            "dx_m": round(mv["dx"] - m0["dx"], 3),
            "dy_m": round(mv["dy"] - m0["dy"], 3),
            "dyaw_deg": round(float(np.degrees(mv["dyaw"] - m0["dyaw"])), 1),
            "dz_m": round(mv["dz"] - m0["dz"], 3),
            "dpitch_deg": round(float(np.degrees(mv["dpitch"] - m0["dpitch"])), 1),
            "alpha_norm": round(float(np.linalg.norm(alpha)), 2),
            "fell": bool(mv["fell"]),
        }
        verify_report[pname] = achieved
        print(f"  {pname:22s} -> {achieved}")
    env.close()

    out_npz = MVP / "checkpoints/semantic_manifold_map.npz"
    np.savez(
        out_npz,
        J_mean=J_mean.astype(np.float32),
        unit_scale=unit_scale.astype(np.float32),
        M_sem_to_alpha=M_sem_to_alpha,
        pos_disp=pos_disp.astype(np.float32),
        neg_disp=neg_disp.astype(np.float32),
    )
    (MVP / "code_v4/semantic_manifold_report.json").write_text(json.dumps(verify_report, indent=2) + "\n")
    print(f"\nSaved {out_npz} and semantic_manifold_report.json")


if __name__ == "__main__":
    main()
