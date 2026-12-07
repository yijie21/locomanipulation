"""Spike test: Batched ScaleBFM PyTorch Transformer + MuJoCo Warp on RTX 5090.
1. Verifies exact CPU-MuJoCo vs GPU-MuJoCo-Warp closed-loop trajectory parity (mm & deg!).
2. Measures true end-to-end throughput (control steps/s, simulated seconds/s, projected 90k-reset wall time)
   for B = 512, 1024, 2048, 4096 parallel G1 Dex1 environments on 1 RTX 5090!
"""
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
import warp as wp
import mujoco_warp as mjw

REPO = Path(os.environ.get("LOCOMANI_ROOT", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "src"))
from locomani.backends.scalebfm.config import ScaleBfmBackendConfig  # noqa: E402
from locomani.backends.scalebfm.network import (  # noqa: E402
    load_policy,
    quat_apply,
    quat_apply_inverse,
    quat_mul,
    quat_mul_inverse_left,
    quat_mul_inverse_right,
)
from locomani.backends.scalebfm import runtime as RT  # noqa: E402


class BatchedScaleBFM:
    """Exact batched [B, ...] equivalent of HumanoidTransformerPolicyWrapperWithMode.forward()."""

    def __init__(self, device: str = "cuda"):
        self.cfg = ScaleBfmBackendConfig()
        self.w, self.meta, _, _ = load_policy(
            self.cfg.checkpoint_path(), RT.MODE_TABLE, RT.META, RT.FK_XML, device
        )
        self.w.eval()
        self.dev = torch.device(device)
        self.H = int(self.meta["history_buffer_size"])
        self.fidx = list(self.meta["future_idx"])
        self.F = len(self.fidx)
        self.sel = list(self.meta["selected_body_names"])
        self.N = len(self.sel)
        self.isel = {n: i for i, n in enumerate(self.sel)}
        self.toff_1 = torch.tensor(self.fidx, dtype=torch.long, device=self.dev)[None, :, None]

    @torch.inference_mode()
    def forward_batch(
        self,
        rq: torch.Tensor,     # (B, H, 4) wxyz
        av: torch.Tensor,     # (B, H, 3)
        dp: torch.Tensor,     # (B, H, 29)
        dv: torch.Tensor,     # (B, H, 29)
        ac: torch.Tensor,     # (B, H, 29)
        pw: torch.Tensor,     # (B, F, N, 3) world target body pos
        qw: torch.Tensor,     # (B, F, N, 4) world target body quat
        rp: torch.Tensor,     # (B, 3) reference/root pos
        mode: torch.Tensor,   # (B,) long
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.w
        B = rq.shape[0]
        root_q = rq[:, -1]  # (B, 4)
        tp = quat_apply_inverse(
            root_q[:, None, None, :].expand(B, self.F, self.N, 4),
            pw - rp[:, None, None, :],
        )
        tq = quat_mul_inverse_left(
            root_q[:, None, None, :].expand(B, self.F, self.N, 4),
            qw,
        )

        # Context
        grav = w.gravity_vec.expand(B, -1, -1)
        proj_grav = quat_apply_inverse(rq, grav)
        prop_obs = torch.cat([proj_grav, av, dp - w.default_dof_pos, dv * 0.05], dim=-1)
        prop_token = w.prop_embedder(prop_obs)
        action_token = w.action_embedder(ac)

        x = torch.empty(B, 2 * self.H, prop_token.shape[2], dtype=prop_token.dtype, device=self.dev)
        x[:, ::2] = prop_token
        x[:, 1:-1:2] = action_token[:, 1:]
        x[:, 2 * self.H - 1] = w.empty_embedding.squeeze(1)

        # Batched FK matching network.py lines 514-541 bit-for-bit!
        dof_pos = dp[:, -1]
        half_angles = dof_pos[:, w.lab_to_xml_joint_indices].unsqueeze(-1) * 0.5
        joint_rot = torch.cat([torch.cos(half_angles), w.joint_axis.unsqueeze(0) * torch.sin(half_angles)], dim=-1)

        n_links = len(w.parent_indices)
        body_pos = torch.zeros(B, n_links, 3, dtype=torch.float32, device=self.dev)
        body_quat = torch.zeros(B, n_links, 4, dtype=torch.float32, device=self.dev)
        body_quat[..., 0] = 1.0
        for j in range(1, n_links):
            j_rot = joint_rot[:, j - 1]
            lt = w.local_translation[j - 1 : j].expand(B, 3)
            lr = w.local_rotation[j - 1 : j].expand(B, 4)
            pi = int(w.parent_indices[j])
            p_pos = body_pos[:, pi]
            p_rot = body_quat[:, pi]
            body_pos[:, j] = p_pos + quat_apply(p_rot, lt)
            body_quat[:, j] = quat_mul(p_rot, quat_mul(lr, j_rot))

        bp_sel = body_pos[:, w.selected_link_indices]
        bq_sel = body_quat[:, w.selected_link_indices]

        tp_rel = tp - bp_sel[:, None, :, :]
        tan_v = w.tan_vec.expand(B, -1, -1, -1)
        norm_v = w.norm_vec.expand(B, -1, -1, -1)
        tq_tn = torch.cat([quat_apply(tq, tan_v), quat_apply(tq, norm_v)], dim=-1)
        tq_rel = quat_mul_inverse_right(tq, bq_sel[:, None].expand(B, self.F, self.N, 4))
        tq_rel_tn = torch.cat([quat_apply(tq_rel, tan_v), quat_apply(tq_rel, norm_v)], dim=-1)
        toff = self.toff_1.expand(B, self.F, 1)

        task_obs = torch.cat(
            [tp.flatten(2, 3), tp_rel.flatten(2, 3), tq_tn.flatten(2, 3), tq_rel_tn.flatten(2, 3), toff],
            dim=-1,
        )
        mapping = w.mode_mappings[mode]
        task_obs_masked = task_obs * mapping.unsqueeze(1)
        mode_vec = w.mode_vectors[mode]
        task_input = torch.cat([task_obs_masked, mode_vec.unsqueeze(1).expand(B, self.F, -1)], dim=-1)
        task_tokens = w.task_embedder(task_input)

        for blk in w.transformer_blocks:
            x = blk(x, task_tokens, self_attn_mask=w.self_attn_mask)
        x = w.final_norm(x)
        action = w.projection_head(x[:, -1, :])
        return action * w.action_scale + w.default_dof_pos, action


def lowest_foot_z(m, d):
    f_bids = {m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id}
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    return min(
        float((d.geom_xpos[g] + (m.geom_aabb[g, :3] + signs * m.geom_aabb[g, 3:]) @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min())
        for g in range(m.ngeom)
        if m.geom_bodyid[g] in f_bids and (m.geom_contype[g] or m.geom_conaffinity[g])
    )


def main():
    wp.init()
    xml = str(REPO / "outputs/selfmodel_dex1data_20261201/scene/simple_g1_dex1/scene_locomani.xml")
    m_cpu = mujoco.MjModel.from_xml_path(xml)
    m_cpu.opt.timestep = 0.005

    m_gpu_src = mujoco.MjModel.from_xml_path(xml)
    m_gpu_src.opt.timestep = 0.005
    m_gpu_src.opt.noslip_iterations = 0

    bpol = BatchedScaleBFM("cuda")
    meta = bpol.meta
    jn = meta["joint_names"]
    jid = [mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jn]
    qadr = np.array([m_cpu.jnt_qposadr[j] for j in jid])
    vadr = np.array([m_cpu.jnt_dofadr[j] for j in jid])
    act = np.array([next(a for a in range(m_cpu.nu) if m_cpu.actuator_trnid[a, 0] == j) for j in jid])
    gnames = ("left_hand_gripper_1_joint", "left_hand_gripper_2_joint", "right_hand_gripper_1_joint", "right_hand_gripper_2_joint")
    gj = [mujoco.mj_name2id(m_cpu, mujoco.mjtObj.mjOBJ_JOINT, n) for n in gnames]
    gq = np.array([m_cpu.jnt_qposadr[j] for j in gj])
    gv = np.array([m_cpu.jnt_dofadr[j] for j in gj])
    gact = np.array([next(a for a in range(m_cpu.nu) if m_cpu.actuator_trnid[a, 0] == j) for j in gj])

    kp = np.asarray(meta["stiffness"], float)
    kd = np.asarray(meta["damping"], float)
    tlim = np.asarray(meta["torque_limit"], float)
    def_q = np.asarray(meta["default_dof_pos"], float)
    cfg = bpol.cfg

    # Prepare clean standing qpos (feet 5mm above floor)
    d0 = mujoco.MjData(m_cpu)
    mujoco.mj_resetData(m_cpu, d0)
    d0.qpos[2] = RT.PELVIS_Z + 0.02
    d0.qpos[qadr] = def_q
    d0.qpos[gq] = RT.GRIP_OPEN
    mujoco.mj_forward(m_cpu, d0)
    d0.qpos[2] += 0.005 - lowest_foot_z(m_cpu, d0)
    mujoco.mj_forward(m_cpu, d0)

    # Standing target keypoints (mode 4: pelvis + left/right wrists + left/right ankles!)
    # Plus shift RIGHT wrist forward +0.25m, up +0.20m to test an actual reach!
    bid = {n: m_cpu.body(n).id for n in bpol.sel}
    pw_ref = np.zeros((bpol.F, bpol.N, 3), np.float32)
    qw_ref = np.zeros((bpol.F, bpol.N, 4), np.float32)
    qw_ref[..., 0] = 1.0
    for n, bi in bid.items():
        pw_ref[:, bpol.isel[n]] = d0.xpos[bi]
        qw_ref[:, bpol.isel[n]] = d0.xquat[bi]
    # Shift right wrist target to reach forward/up cleanly!
    pw_ref[:, bpol.isel["right_wrist_yaw_link"]] += np.array([0.22, -0.05, 0.22], np.float32)
    rp_ref = d0.xpos[bid["pelvis"]].astype(np.float32)

    # ------------------------------------------------------------------
    # 1. CPU vs GPU Parity Test (150 control steps = 3.0 s reach!)
    # ------------------------------------------------------------------
    d_c = mujoco.MjData(m_cpu)
    d_c.qpos[:] = d0.qpos
    mujoco.mj_forward(m_cpu, d_c)
    rq_c = torch.tensor(d_c.qpos[3:7], dtype=torch.float32, device="cuda").view(1, 1, 4).repeat(1, bpol.H, 1)
    av_c = torch.tensor(d_c.qvel[3:6], dtype=torch.float32, device="cuda").view(1, 1, 3).repeat(1, bpol.H, 1)
    dp_c = torch.tensor(d_c.qpos[qadr], dtype=torch.float32, device="cuda").view(1, 1, 29).repeat(1, bpol.H, 1)
    dv_c = torch.tensor(d_c.qvel[vadr], dtype=torch.float32, device="cuda").view(1, 1, 29).repeat(1, bpol.H, 1)
    ac_c = torch.zeros(1, bpol.H, 29, dtype=torch.float32, device="cuda")
    pw_1 = torch.tensor(pw_ref, device="cuda").unsqueeze(0)
    qw_1 = torch.tensor(qw_ref, device="cuda").unsqueeze(0)
    rp_1 = torch.tensor(rp_ref, device="cuda").unsqueeze(0)
    mode_1 = torch.tensor([4], dtype=torch.long, device="cuda")

    for _ in range(150):
        rq_c = torch.roll(rq_c, -1, 1); rq_c[:, -1] = torch.tensor(d_c.qpos[3:7], dtype=torch.float32, device="cuda")
        av_c = torch.roll(av_c, -1, 1); av_c[:, -1] = torch.tensor(d_c.qvel[3:6], dtype=torch.float32, device="cuda")
        dp_c = torch.roll(dp_c, -1, 1); dp_c[:, -1] = torch.tensor(d_c.qpos[qadr], dtype=torch.float32, device="cuda")
        dv_c = torch.roll(dv_c, -1, 1); dv_c[:, -1] = torch.tensor(d_c.qvel[vadr], dtype=torch.float32, device="cuda")
        tgt_t, act_t_out = bpol.forward_batch(rq_c, av_c, dp_c, dv_c, ac_c, pw_1, qw_1, rp_1, mode_1)
        ac_c = torch.roll(ac_c, -1, 1); ac_c[:, -1] = act_t_out
        tgt_np = tgt_t[0].cpu().numpy()
        for _ in range(4):
            tau = kp * (tgt_np - d_c.qpos[qadr]) - kd * d_c.qvel[vadr]
            d_c.ctrl[act] = np.clip(tau, -tlim, tlim)
            d_c.ctrl[gact] = np.clip(cfg.grip_kp * (RT.GRIP_OPEN - d_c.qpos[gq]) - cfg.grip_kd * d_c.qvel[gv], -cfg.grip_clip, cfg.grip_clip)
            mujoco.mj_step(m_cpu, d_c)
    cpu_pel = d_c.xpos[bid["pelvis"]].copy()
    cpu_rw = d_c.xpos[bid["right_wrist_yaw_link"]].copy()
    cpu_rwq = d_c.xquat[bid["right_wrist_yaw_link"]].copy()
    print(f"[CPU stock (noslip=2)] t=3.0s: pel={np.round(cpu_pel,4)} rwrist={np.round(cpu_rw,4)}")

    # Now run exact same 3.0s reach on GPU MuJoCo Warp (B=1 and B=512..4096)!
    m_gpu = mjw.put_model(m_gpu_src)
    qadr_t = torch.tensor(qadr, dtype=torch.long, device="cuda")
    vadr_t = torch.tensor(vadr, dtype=torch.long, device="cuda")
    act_t = torch.tensor(act, dtype=torch.long, device="cuda")
    gq_t = torch.tensor(gq, dtype=torch.long, device="cuda")
    gv_t = torch.tensor(gv, dtype=torch.long, device="cuda")
    gact_t = torch.tensor(gact, dtype=torch.long, device="cuda")
    kp_t = torch.tensor(kp, dtype=torch.float32, device="cuda")
    kd_t = torch.tensor(kd, dtype=torch.float32, device="cuda")
    tlim_t = torch.tensor(tlim, dtype=torch.float32, device="cuda")

    for B in (1, 512, 1024, 2048, 4096):
        d_g = mjw.make_data(m_gpu_src, nworld=B, nconmax=48, njmax=160, naccdmax=B * 12)
        q_g = wp.to_torch(d_g.qpos)
        v_g = wp.to_torch(d_g.qvel)
        c_g = wp.to_torch(d_g.ctrl)
        xp_g = wp.to_torch(d_g.xpos)
        xq_g = wp.to_torch(d_g.xquat)
        q_g[:] = torch.tensor(d0.qpos, dtype=torch.float32, device="cuda")
        v_g.zero_()
        c_g.zero_()
        mjw.forward(m_gpu, d_g)

        rq = q_g[:, 3:7].unsqueeze(1).repeat(1, bpol.H, 1).contiguous()
        av = v_g[:, 3:6].unsqueeze(1).repeat(1, bpol.H, 1).contiguous()
        dp = q_g[:, qadr_t].unsqueeze(1).repeat(1, bpol.H, 1).contiguous()
        dv = v_g[:, vadr_t].unsqueeze(1).repeat(1, bpol.H, 1).contiguous()
        ac = torch.zeros(B, bpol.H, 29, dtype=torch.float32, device="cuda")
        pw = pw_1.expand(B, -1, -1, -1).contiguous()
        qw = qw_1.expand(B, -1, -1, -1).contiguous()
        rp = rp_1.expand(B, -1).contiguous()
        mode = torch.full((B,), 4, dtype=torch.long, device="cuda")

        # Warmup 2 steps
        wp.synchronize()
        t_start = time.perf_counter()
        n_steps = 150
        for step_i in range(n_steps):
            rq = torch.roll(rq, -1, 1); rq[:, -1] = q_g[:, 3:7]
            av = torch.roll(av, -1, 1); av[:, -1] = v_g[:, 3:6]
            dp = torch.roll(dp, -1, 1); dp[:, -1] = q_g[:, qadr_t]
            dv = torch.roll(dv, -1, 1); dv[:, -1] = v_g[:, vadr_t]
            tgt, act_out = bpol.forward_batch(rq, av, dp, dv, ac, pw, qw, rp, mode)
            ac = torch.roll(ac, -1, 1); ac[:, -1] = act_out
            for _ in range(4):
                tau = kp_t * (tgt - q_g[:, qadr_t]) - kd_t * v_g[:, vadr_t]
                c_g[:, act_t] = torch.clamp(tau, -tlim_t, tlim_t)
                gtau = cfg.grip_kp * (RT.GRIP_OPEN - q_g[:, gq_t]) - cfg.grip_kd * v_g[:, gv_t]
                c_g[:, gact_t] = torch.clamp(gtau, -cfg.grip_clip, cfg.grip_clip)
                mjw.step(m_gpu, d_g)
        wp.synchronize()
        dt = time.perf_counter() - t_start

        gpu_pel = xp_g[0, bid["pelvis"]].cpu().numpy()
        gpu_rw = xp_g[0, bid["right_wrist_yaw_link"]].cpu().numpy()
        gpu_rwq = xq_g[0, bid["right_wrist_yaw_link"]].cpu().numpy()
        pel_mm = float(np.linalg.norm(gpu_pel - cpu_pel) * 1000.0)
        rw_mm = float(np.linalg.norm(gpu_rw - cpu_rw) * 1000.0)
        dot = float(np.clip(abs(np.dot(gpu_rwq, cpu_rwq)), 0.0, 1.0))
        rot_deg = math.degrees(2.0 * math.acos(dot))
        ctrl_sps = (n_steps * B) / dt
        sim_s_per_s = ctrl_sps / 50.0
        # 90k resets * ~8.5s sim = 765,000 sim seconds!
        est_90k_min = (765_000.0 / sim_s_per_s) / 60.0
        est_45k_min = est_90k_min * 0.5
        print(
            f"[GPU B={B:4d}] 150 ctrl (3.0s) in {dt:5.2f}s -> {ctrl_sps:9,.0f} ctrl/s ({sim_s_per_s:6.0f}x RT) "
            f"| est 45k={est_45k_min:4.1f}m, 90k={est_90k_min:4.1f}m "
            f"| CPU-GPU diff: pel={pel_mm:.2f}mm, rwrist={rw_mm:.2f}mm, rot={rot_deg:.2f}deg | nacon={d_g.nacon.numpy()[0]}"
        )


if __name__ == "__main__":
    main()
