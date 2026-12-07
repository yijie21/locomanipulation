"""Verify exact numerical parity & speed of BatchedG1FK + BatchedWholeBodyIK on RTX 5090 vs CPU WholeBodyIK."""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

REPO = Path(os.environ.get("LOCOMANI_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts/experiments/selfmodel_data3_20261125"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomani.backends.scalebfm.motor import MotorConfig
from locomani.primitives.arm_ik import ArmIK
from locomani.primitives.whole_body_ik import WholeBodyIK
import gpu_kinematics as GK


def main():
    xml_ik = str(REPO / "outputs/scene/walk_mars/scene_locomani.xml")
    xml_sim = str(REPO / "outputs/selfmodel_dex1data_20261201/scene/simple_g1_dex1/scene_locomani.xml")
    ik = ArmIK(xml_ik)
    cfg = MotorConfig()
    fk_ik = GK.BatchedG1FK(xml_ik, device="cuda")
    fk_sim = GK.BatchedG1FK(xml_sim, device="cuda")

    # 1. Verify FK + CoM against MuJoCo on 200 random poses
    rng = np.random.default_rng(42)
    B_test = 200
    lo, hi = fk_ik.jnt_range_np[:, 0], fk_ik.jnt_range_np[:, 1]
    qs = rng.uniform(lo, hi, size=(B_test, 29))
    bpos = rng.uniform([-1, -1, 0.5], [1, 1, 0.9], size=(B_test, 3))
    brots = Rotation.random(B_test, random_state=42).as_matrix()

    fk_out = fk_ik.forward(
        torch.tensor(bpos, dtype=torch.float32, device="cuda"),
        torch.tensor(brots, dtype=torch.float32, device="cuda"),
        torch.tensor(qs, dtype=torch.float32, device="cuda"),
        need_com=True,
    )
    xpos_g = fk_out["xpos"].cpu().numpy()
    xmat_g = fk_out["xmat"].cpu().numpy()
    com_g = fk_out["com"].cpu().numpy()

    d = mujoco.MjData(ik.model)
    max_p, max_r, max_c = 0.0, 0.0, 0.0
    for i in range(B_test):
        d.qpos[:] = ik.model.qpos0
        d.qpos[ik.base_qadr : ik.base_qadr + 3] = bpos[i]
        d.qpos[ik.base_qadr + 3 : ik.base_qadr + 7] = Rotation.from_matrix(brots[i]).as_quat()[[3, 0, 1, 2]]
        d.qpos[ik.qadr] = qs[i]
        mujoco.mj_kinematics(ik.model, d)
        mujoco.mj_comPos(ik.model, d)
        for li, bi in enumerate(fk_ik.sub_bids):
            max_p = max(max_p, float(np.linalg.norm(xpos_g[i, li] - d.xpos[bi])))
            max_r = max(max_r, float(np.abs(xmat_g[i, li] - d.xmat[bi].reshape(3, 3)).max()))
        max_c = max(max_c, float(np.linalg.norm(com_g[i] - d.subtree_com[ik.model.body("pelvis").id])))
    print(f"[FK Parity vs MuJoCo (200 random poses)] max_pos={max_p*1e3:.5f} mm, max_R={max_r:.2e}, max_com={max_c*1e3:.5f} mm")

    # 2. Verify Residual & Analytical Jacobian against CPU WholeBodyIK
    q_stand = np.array([-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
                        0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0])
    p0 = np.array([0.05, -0.02, 0.762])
    R0 = Rotation.from_euler("zyx", [0.3, 0.05, -0.02]).as_matrix()
    q0_wxyz = Rotation.from_matrix(R0).as_quat()[[3, 0, 1, 2]]

    gik = GK.BatchedWholeBodyIK(fk_ik, tool_offset=(0.13, 0.0, 0.0))

    # Build 64 realistic data3 targets (mix of standing & crouch, right & left)
    table = json.loads((REPO / "scripts/experiments/selfmodel_data3_20261125/d3_reach_table.json").read_text())
    N_cmp = 64
    t_pos = np.zeros((N_cmp, 2, 3))
    t_rot = np.zeros((N_cmp, 2, 3, 3))
    hw = np.zeros((N_cmp, 2))
    pzs = np.full(N_cmp, -1.0)

    # Current hands in world
    d.qpos[:] = ik.model.qpos0
    d.qpos[:3], d.qpos[3:7], d.qpos[ik.qadr] = p0, q0_wxyz, q_stand
    mujoco.mj_kinematics(ik.model, d)
    cur_p = np.array([d.xpos[ik.palm_bid[s]] + d.xmat[ik.palm_bid[s]].reshape(3, 3) @ np.array([0.13, 0, 0]) for s in ("left", "right")])
    cur_r = np.array([d.xmat[ik.palm_bid[s]].reshape(3, 3).copy() for s in ("left", "right")])

    for i in range(N_cmp):
        side_i = i % 2  # 0 left, 1 right
        sname = "left" if side_i == 0 else "right"
        pz = None if rng.random() < 0.45 else float(rng.uniform(0.55, 0.75))
        pzs[i] = -1.0 if pz is None else pz
        # Pick reachable target from table
        key = "stand" if pz is None else f"{min((0.52,0.56,0.60,0.64,0.68,0.72,0.76), key=lambda v: abs(v-pz)):.2f}"
        row = table["rows"][sname][key]
        valid = [k for k, b in enumerate(row["box"]) if b is not None]
        k = rng.choice(valid)
        z = row["z"][k]
        xlo, xhi, ylo, yhi = row["box"][k]
        th = np.array([rng.uniform(xlo, xhi), rng.uniform(ylo, yhi), z])
        yaw0 = math.atan2(R0[1, 0], R0[0, 0])
        Rh = Rotation.from_euler("z", yaw0).as_matrix()
        tw = np.r_[p0[:2] + (Rh @ np.r_[th[:2], 0.0])[:2], th[2]]
        rw = Rotation.from_euler("ZYX", [yaw0 + rng.uniform(-1.2, 1.2), rng.uniform(-0.4, 1.2), rng.uniform(-1.0, 1.0)]).as_matrix()
        t_pos[i] = cur_p.copy()
        t_rot[i] = cur_r.copy()
        t_pos[i, side_i] = tw
        t_rot[i, side_i] = rw
        hw[i] = [1.0, 0.3] if side_i == 0 else [0.3, 1.0]

    # CPU WholeBodyIK solutions
    t0 = time.perf_counter()
    cpu_q, cpu_p, cpu_err = [], [], []
    for i in range(N_cmp):
        pz = None if pzs[i] < 0 else float(pzs[i])
        wb = WholeBodyIK(
            ik,
            dict(joints=q_stand, pelvis=dict(pos=p0, quat=q0_wxyz)),
            cfg,
            tool_offset=(0.13, 0.0, 0.0),
            knee_max=cfg.knee_max,
            pelvis_forward_max=cfg.pelvis_forward_max,
            pelvis_height_target=pz,
            jacobian="analytic",
        )
        if pz is not None:
            wb.hi[2] = max(wb.hi[2], pz + 0.01)
        wb.hand_weights = hw[i]
        sol = wb.solve(t_pos[i], t_rot[i], hand_rotation_weight=cfg.rotation_weight)
        cpu_q.append(sol.joints)
        cpu_p.append(sol.position)
        cpu_err.append(sol.hand_errors[i % 2])
    cpu_dt = time.perf_counter() - t0
    cpu_q, cpu_p, cpu_err = np.array(cpu_q), np.array(cpu_p), np.array(cpu_err)

    # GPU BatchedWholeBodyIK solutions (warmup + timed)
    bpos_t = torch.tensor(p0, dtype=torch.float32, device="cuda").unsqueeze(0).expand(N_cmp, 3).contiguous()
    bquat_t = torch.tensor(q0_wxyz, dtype=torch.float32, device="cuda").unsqueeze(0).expand(N_cmp, 4).contiguous()
    q0_t = torch.tensor(q_stand, dtype=torch.float32, device="cuda").unsqueeze(0).expand(N_cmp, 29).contiguous()
    pzs_t = torch.tensor(pzs, dtype=torch.float32, device="cuda")
    tp_t = torch.tensor(t_pos, dtype=torch.float32, device="cuda")
    tr_t = torch.tensor(t_rot, dtype=torch.float32, device="cuda")
    hw_t = torch.tensor(hw, dtype=torch.float32, device="cuda")

    for iters in (20, 30, 40):
        prob = gik.build_problem(bpos_t, bquat_t, q0_t, pelvis_z_target=pzs_t)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sol_g = gik.solve(prob, tp_t, tr_t, hw_t, rot_w=cfg.rotation_weight, iters=iters)
        torch.cuda.synchronize()
        gpu_dt = time.perf_counter() - t0

        gq = sol_g["joints"].cpu().numpy()
        gp = sol_g["pos"].cpu().numpy()
        gerr = sol_g["hand_err"].cpu().numpy()[np.arange(N_cmp), np.arange(N_cmp) % 2]
        diff_err_mm = np.abs(gerr - cpu_err) * 1000.0
        dq_med = np.median(np.abs(gq - cpu_q).max(axis=1))
        dp_med = np.median(np.linalg.norm(gp - cpu_p, axis=1)) * 1000.0
        print(
            f"[IK Parity N={N_cmp} iters={iters:2d}] CPU={cpu_dt*1e3:.1f}ms GPU={gpu_dt*1e3:.1f}ms ({cpu_dt/gpu_dt:.0f}x) | "
            f"hand_err med: CPU={np.median(cpu_err)*1e3:.2f}mm GPU={np.median(gerr)*1e3:.2f}mm (|diff| med={np.median(diff_err_mm):.2f}mm p90={np.percentile(diff_err_mm,90):.2f}mm) | "
            f"pel_diff med={dp_med:.2f}mm, max|dq| med={dq_med:.3f}rad"
        )

    # 3. Benchmark large batch throughput (B=512, 2048, 4096) for 15-waypoint warm-started reaches!
    for B in (256, 1024, 4096):
        idx = np.arange(B) % N_cmp
        prob = gik.build_problem(bpos_t[idx], bquat_t[idx], q0_t[idx], pelvis_z_target=pzs_t[idx])
        tp_b, tr_b, hw_b = tp_t[idx], tr_t[idx], hw_t[idx]
        # Warmup
        _ = gik.solve(prob, tp_b, tr_b, hw_b, iters=8)
        torch.cuda.synchronize()
        prob = gik.build_problem(bpos_t[idx], bquat_t[idx], q0_t[idx], pelvis_z_target=pzs_t[idx])
        t0 = time.perf_counter()
        # Simulate 12-waypoint reach (first waypoint 15 iters, remaining 11 warm-started 6 iters each)
        for wp_i in range(12):
            u = (wp_i + 1) / 12.0
            sol_w = gik.solve(prob, tp_b, tr_b, hw_b, iters=15 if wp_i == 0 else 6)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        reaches_per_s = B / dt
        print(f"[Throughput 12-wp B={B:4d}] {dt*1e3:6.1f} ms -> {reaches_per_s:9,.0f} reaches/s | 240k reaches = {240_000/reaches_per_s:.1f} s!")


if __name__ == "__main__":
    main()
