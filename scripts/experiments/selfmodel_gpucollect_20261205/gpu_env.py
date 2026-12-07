"""Batched GPU ScaleBFM Policy, LegOdometry (OdoRoot), Walk Reference, and MuJoCo Warp Sim.

Implements exact batched GPU equivalents of:
  - `locomani.backends.scalebfm.network.HumanoidTransformerPolicyWrapperWithMode`
  - `scripts/experiments/reachwm_20261030/leg_odo.py` (`OdoRoot` / `LegOdometry` height+sole 2mm)
  - `locomani.backends.scalebfm.motor.Motor` (`walk_to`, `_stand`, `_blend`, `_futures`, Mode 2/4)
  - `mujoco_warp` 4-substep PD simulation with CUDA graphs on RTX 5090.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

REPO = Path(os.environ.get("LOCOMANI_ROOT", Path(__file__).resolve().parents[3]))
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from locomani.backends.scalebfm import runtime as RT
from locomani.backends.scalebfm.config import ScaleBfmBackendConfig
from locomani.backends.scalebfm.network import (
    load_policy,
    quat_apply,
    quat_apply_inverse,
    quat_mul,
    quat_mul_inverse_left,
    quat_mul_inverse_right,
)
from locomani.primitives.g1_joints import MUJOCO_JOINT_NAMES
import gpu_kinematics as GK
import warp_fk as WFK


def wrap_t(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_of_quat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    return torch.atan2(r10, r00)


def yaw_quat_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    z = torch.zeros_like(half)
    return torch.stack([torch.cos(half), z, z, torch.sin(half)], dim=-1)


class BatchedScaleBFM:
    """Exact batched [B, ...] equivalent of HumanoidTransformerPolicyWrapperWithMode."""

    def __init__(self, device: str = "cuda", use_bf16: bool = True):
        self.cfg = ScaleBfmBackendConfig()
        self.w, self.meta, _, _ = load_policy(
            self.cfg.checkpoint_path(), RT.MODE_TABLE, RT.META, RT.FK_XML, device
        )
        self.w.eval()
        self.dev = torch.device(device)
        self.use_bf16 = bool(use_bf16)
        self.H = int(self.meta["history_buffer_size"])
        self.fidx = list(self.meta["future_idx"])
        self.F = len(self.fidx)
        self.sel = list(self.meta["selected_body_names"])
        self.N = len(self.sel)
        self.isel = {n: i for i, n in enumerate(self.sel)}
        self.toff_1 = torch.tensor(self.fidx, dtype=torch.long, device=self.dev)[None, :, None]
        self.jn = list(self.meta["joint_names"])
        self.to_mj = np.array([self.jn.index(n) for n in MUJOCO_JOINT_NAMES], dtype=np.int64)
        self.from_mj = np.array([MUJOCO_JOINT_NAMES.index(n) for n in self.jn], dtype=np.int64)
        self._wfk: WFK.WarpG1FK | None = None

    def init_warp_fk(self, max_B: int) -> None:
        self._wfk = WFK.WarpG1FK.from_scalebfm_wrapper(self.w, max_M=max_B, device=str(self.dev))

    @torch.inference_mode()
    def forward_batch(
        self,
        rq: torch.Tensor,     # (B, H, 4) wxyz
        av: torch.Tensor,     # (B, H, 3)
        dp: torch.Tensor,     # (B, H, 29) ScaleBFM order
        dv: torch.Tensor,     # (B, H, 29) ScaleBFM order
        ac: torch.Tensor,     # (B, H, 29)
        pw: torch.Tensor,     # (B, F, N, 3) world target body pos
        qw: torch.Tensor,     # (B, F, N, 4) world target body quat
        rp: torch.Tensor,     # (B, 3) root pos (OdoRoot)
        mode: torch.Tensor,   # (B,) long
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.w
        B = rq.shape[0]
        root_q = rq[:, -1]
        root_q_exp = root_q[:, None, None, :].expand(B, self.F, self.N, 4)
        tp = quat_apply_inverse(root_q_exp, pw - rp[:, None, None, :])
        tq = quat_mul_inverse_left(root_q_exp, qw)

        grav = w.gravity_vec.expand(B, -1, -1)
        proj_grav = quat_apply_inverse(rq, grav)
        prop_obs = torch.cat([proj_grav, av, dp - w.default_dof_pos, dv * 0.05], dim=-1)

        # Batched FK matching network.py bit-for-bit (fused Warp kernel if initialized, else PyTorch)
        dof_pos = dp[:, -1]
        if self._wfk is not None and B <= self._wfk.max_M:
            bp_sel, bq_sel = self._wfk.forward(dof_pos)
        else:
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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
            prop_token = w.prop_embedder(prop_obs)
            action_token = w.action_embedder(ac)
            x = torch.empty(B, 2 * self.H, prop_token.shape[2], dtype=prop_token.dtype, device=self.dev)
            x[:, ::2] = prop_token
            x[:, 1:-1:2] = action_token[:, 1:]
            x[:, 2 * self.H - 1] = w.empty_embedding.squeeze(1).to(prop_token.dtype)
            task_tokens = w.task_embedder(task_input)
            for blk in w.transformer_blocks:
                x = blk(x, task_tokens, self_attn_mask=w.self_attn_mask)
            x = w.final_norm(x)
            action = w.projection_head(x[:, -1, :]).float()

        return action * w.action_scale + w.default_dof_pos, action


class BatchedOdoRoot:
    """Exact GPU vectorized equivalent of `leg_odo.OdoRoot` (mode='height', point='sole', switch_m=0.002)."""

    def __init__(self, B: int, fk_sim: GK.BatchedG1FK, device: str = "cuda"):
        self.B = B
        self.fk = fk_sim
        self.dev = torch.device(device)
        self.switch_m = 0.002
        self.dt = 0.02

        # Precompute static leg chain kinematics (only 2 legs × 6 joints = 12 joints!)
        self.leg_bodies = []
        for fi in fk_sim.b_feet:
            chain = []
            cur = fi
            while cur > 0:
                chain.append(cur)
                cur = fk_sim.parent_local[cur]
            chain.reverse()
            self.leg_bodies.append(chain)  # [left_6_bodies, right_6_bodies]

        self.pending = torch.ones(B, dtype=torch.bool, device=self.dev)
        self.anchor = torch.zeros(B, 3, dtype=torch.float32, device=self.dev)
        self.R0 = torch.eye(3, dtype=torch.float32, device=self.dev).unsqueeze(0).repeat(B, 1, 1)
        self.yaw = torch.zeros(B, dtype=torch.float32, device=self.dev)
        self.p = torch.zeros(B, 3, dtype=torch.float32, device=self.dev)
        self.last_rate = torch.zeros(B, dtype=torch.float32, device=self.dev)
        self.prev = torch.zeros(B, 2, 3, dtype=torch.float32, device=self.dev)
        self.stance = torch.zeros(B, dtype=torch.long, device=self.dev)

    def _sole_in_pelvis(self, q_mj: torch.Tensor) -> torch.Tensor:
        """Exact sole geom centers (B, 2, 3) in pelvis frame (matching LegOdometry.feet with pelvis at origin)."""
        B = q_mj.shape[0]
        fk = self.fk
        eye3 = torch.eye(3, dtype=torch.float32, device=self.dev).unsqueeze(0).expand(B, 3, 3)
        zero3 = torch.zeros(B, 3, dtype=torch.float32, device=self.dev)
        soles = []
        for s_idx, chain in enumerate(self.leg_bodies):
            pp = zero3
            Rp = eye3
            for bi in chain:
                p_pre = pp + torch.einsum("bij,j->bi", Rp, fk.local_pos[bi])
                R_pre = Rp @ fk.local_mat[bi]
                ji = fk.joint_idx[bi]
                ang = q_mj[:, ji] - fk.jnt_q0[bi]
                ax = fk.jnt_axis[bi].unsqueeze(0).expand(B, 3)
                R_b = R_pre @ GK.axis_angle_to_mat(ax, ang)
                if fk.has_jnt_pos:
                    o_j = p_pre + torch.einsum("bij,j->bi", R_pre, fk.jnt_pos[bi])
                    p_b = o_j - torch.einsum("bij,j->bi", R_b, fk.jnt_pos[bi])
                else:
                    p_b = p_pre
                pp, Rp = p_b, R_b
            sole_p = pp + torch.einsum("bij,j->bi", Rp, fk.sole_local_t[s_idx])
            soles.append(sole_p)
        return torch.stack(soles, dim=1)  # (B, 2, 3)

    @staticmethod
    def _level(grav: torch.Tensor) -> torch.Tensor:
        """Body -> level frame (B, 3, 3) from gravity in pelvis frame."""
        up = -grav / torch.linalg.norm(grav, dim=-1, keepdim=True).clamp(min=1e-12)
        ex = torch.zeros_like(up)
        ex[:, 0] = 1.0
        x = ex - up[:, 0:1] * up
        x = x / torch.linalg.norm(x, dim=-1, keepdim=True).clamp(min=1e-12)
        y = torch.linalg.cross(up, x, dim=-1)
        return torch.stack([x, y, up], dim=1)  # rows: [x, y, up]

    def reset_mask(self, mask: torch.Tensor) -> None:
        self.pending = self.pending | mask

    def step(
        self,
        pelvis_pos: torch.Tensor,     # (B, 3)
        pelvis_quat: torch.Tensor,    # (B, 4) wxyz
        q_mj: torch.Tensor,           # (B, 29)
        gyro: torch.Tensor,           # (B, 3)
        sole_xpos_w: torch.Tensor | None = None,  # (B, 2, 3) optional fast path from MuJoCo Warp geom_xpos
        pelvis_xpos_w: torch.Tensor | None = None,  # (B, 3)
    ) -> torch.Tensor:
        """Advance odometry 1 tick (50 Hz) and return believed root_pos (B, 3)."""
        B = pelvis_pos.shape[0]
        g_world = torch.zeros(B, 3, dtype=torch.float32, device=self.dev)
        g_world[:, 2] = -1.0
        grav = quat_apply_inverse(pelvis_quat, g_world)
        rate = -(grav * gyro).sum(dim=-1) / torch.linalg.norm(grav, dim=-1).clamp(min=1e-12)
        L = self._level(grav)  # (B, 3, 3)
        if sole_xpos_w is not None and pelvis_xpos_w is not None:
            soles = quat_apply_inverse(
                pelvis_quat.unsqueeze(1).expand(B, 2, 4),
                sole_xpos_w - pelvis_xpos_w.unsqueeze(1),
            )
        else:
            soles = self._sole_in_pelvis(q_mj)  # (B, 2, 3)
        f_lvl = torch.einsum("bij,bkj->bki", L, soles)  # (B, 2, 3)

        # Update non-pending worlds
        not_pend = ~self.pending
        if not_pend.any():
            new_yaw = self.yaw + 0.5 * (rate + self.last_rate) * self.dt
            Rz = GK.rot_z_batch(new_yaw)
            fw = torch.einsum("bij,bkj->bki", Rz, f_lvl)
            other = 1 - self.stance
            b_idx = torch.arange(B, device=self.dev)
            z_cur = fw[b_idx, self.stance, 2]
            z_oth = fw[b_idx, other, 2]
            new_stance = torch.where(z_oth < z_cur - self.switch_m, other, self.stance)
            df = fw[b_idx, new_stance] - self.prev[b_idx, new_stance]
            new_p = self.p - df

            self.yaw = torch.where(not_pend, new_yaw, self.yaw)
            self.last_rate = torch.where(not_pend, rate, self.last_rate)
            self.stance = torch.where(not_pend, new_stance, self.stance)
            self.p = torch.where(not_pend.unsqueeze(-1), new_p, self.p)
            self.prev = torch.where(not_pend.view(B, 1, 1), fw, self.prev)

        # Initialize pending worlds
        if self.pending.any():
            p_m = self.pending
            true_yaw = yaw_of_quat_wxyz(pelvis_quat)
            R0_new = GK.rot_z_batch(true_yaw)
            self.anchor = torch.where(p_m.unsqueeze(-1), pelvis_pos, self.anchor)
            self.R0 = torch.where(p_m.view(B, 1, 1), R0_new, self.R0)
            self.yaw = torch.where(p_m, torch.zeros_like(self.yaw), self.yaw)
            self.p = torch.where(p_m.unsqueeze(-1), torch.zeros_like(self.p), self.p)
            self.last_rate = torch.where(p_m, rate, self.last_rate)
            self.prev = torch.where(p_m.view(B, 1, 1), f_lvl, self.prev)
            st0 = torch.argmin(f_lvl[:, :, 2], dim=1)
            self.stance = torch.where(p_m, st0, self.stance)
            self.pending = torch.zeros_like(self.pending)

        return self.anchor + torch.einsum("bij,bj->bi", self.R0, self.p)


class BatchedWalkRef:
    """Exact analytic batched walk reference matching `Motor.walk_to` (under BFM_ROOT=odo, stop_ki=0)."""

    def __init__(self, B: int, fk_sim: GK.BatchedG1FK, sel_local_ids: list[int], clean_q_mj: np.ndarray, device: str = "cuda"):
        self.B = B
        self.dev = torch.device(device)
        self.v = 0.25
        self.acc = 0.6
        self.turn_rate = 0.8
        self.face_travel_rad = math.radians(20.0)
        self.face_travel_min_m = 0.30
        self.ff_short = 0.045  # Motor._walk_overshoot(0.25)
        self.settle_s = 0.5

        # Precompute static keypoint poses in pelvis frame for clean_q_mj!
        # Since walk_to holds joints == q_stand constantly, every keypoint is rigidly attached to pelvis!
        q_t = torch.tensor(clean_q_mj, dtype=torch.float32, device=self.dev).unsqueeze(0)
        p_z = torch.zeros(1, 3, dtype=torch.float32, device=self.dev)
        R_i = torch.eye(3, dtype=torch.float32, device=self.dev).unsqueeze(0)
        fk0 = fk_sim.forward(p_z, R_i, q_t, need_com=False, need_joints_world=False)
        self.kp_pos_pel = fk0["xpos"][0, sel_local_ids].clone()                        # (N, 3)
        self.kp_quat_pel = GK.mat_to_quat_wxyz(fk0["xmat"][0, sel_local_ids]).clone()  # (N, 4)

    def plan_batch(
        self,
        p0_xy: torch.Tensor,     # (B, 2)
        p0_z: torch.Tensor,      # (B,)
        yaw0: torch.Tensor,      # (B,)
        goal_xy: torch.Tensor,   # (B, 2)
        yaw_end: torch.Tensor,   # (B,)
        face_travel: torch.Tensor,  # (B,) bool (True = d3 turn-walk-turn, False = task fixed)
    ) -> dict[str, torch.Tensor]:
        """Precompute piecewise 3-segment walk parameters for all B worlds on GPU."""
        delta = goal_xy - p0_xy
        dist = torch.linalg.norm(delta, dim=-1)
        travel = torch.atan2(delta[:, 1], delta[:, 0])
        need_turn = face_travel & (dist > self.face_travel_min_m) & (wrap_t(travel - yaw0).abs() > self.face_travel_rad)
        heading = torch.where(need_turn, travel, yaw0)

        a1 = wrap_t(heading - yaw0)
        has_t1 = a1.abs() > 1e-3
        dur1 = torch.where(has_t1, torch.clamp(1.5 * a1.abs() / self.turn_rate, min=0.6), torch.zeros_like(a1))

        # Trapezoidal/triangular velocity profile for walk distance (dist + ff if dist > 0.05)
        wdist = torch.where(dist > 0.05, dist + self.ff_short, dist)
        has_w = dist > 1e-3
        ta_nom = self.v / self.acc
        da_nom = 0.5 * self.acc * ta_nom * ta_nom
        tri = wdist <= 2.0 * da_nom
        vp = torch.where(tri, torch.sqrt((self.acc * wdist).clamp(min=0.0)), torch.full_like(wdist, self.v))
        ta = vp / self.acc
        tc = torch.where(tri, torch.zeros_like(wdist), (wdist - 2.0 * da_nom) / self.v)
        t_dec = ta + tc
        dur2 = torch.where(has_w, t_dec + vp / self.acc, torch.zeros_like(wdist))
        dir_xy = delta / dist.clamp(min=1e-9).unsqueeze(-1)

        a2 = wrap_t(yaw_end - heading)
        has_t2 = a2.abs() > 1e-3
        dur3 = torch.where(has_t2, torch.clamp(1.5 * a2.abs() / self.turn_rate, min=0.6), torch.zeros_like(a2))

        t1 = dur1
        t2 = t1 + dur2
        total = t2 + dur3
        # Frame counts (50 Hz): walk_to finishes at tt >= total + settle_s (since stop_ki=0, stop_timeout=settle_s)
        total_steps = torch.ceil((total + self.settle_s) / 0.02 - 1e-9).to(torch.long)
        stop_steps = torch.round(total / 0.02).to(torch.long)

        return dict(
            p0_xy=p0_xy.clone(),
            p0_z=p0_z.clone(),
            yaw0=yaw0.clone(),
            goal_xy=goal_xy.clone(),
            heading=heading,
            yaw_end=yaw_end.clone(),
            a1=a1,
            a2=a2,
            dir_xy=dir_xy,
            wdist=wdist,
            vp=vp,
            ta=ta,
            t_dec=t_dec,
            dur1=dur1,
            dur2=dur2,
            dur3=dur3,
            t1=t1,
            t2=t2,
            total=total,
            total_steps=total_steps,
            stop_steps=stop_steps,
        )

    def eval_keypoints(
        self,
        wp_d: dict[str, torch.Tensor],
        tt_f: torch.Tensor,  # (B, F) time since walk start for F future horizons
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate (kp_pos (B,F,N,3), kp_quat (B,F,N,4), pel_pos (B,F,3), pel_quat (B,F,4))."""
        B, F = tt_f.shape
        tt = tt_f.clamp(min=0.0)
        t1 = wp_d["t1"].unsqueeze(1)
        t2 = wp_d["t2"].unsqueeze(1)
        tot = wp_d["total"].unsqueeze(1)

        # Segment 1 (turn toward heading): smoothstep u^2(3 - 2u)
        u1 = (tt / wp_d["dur1"].clamp(min=1e-9).unsqueeze(1)).clamp(0.0, 1.0)
        s1 = u1 * u1 * (3.0 - 2.0 * u1)
        yaw_s1 = wp_d["yaw0"].unsqueeze(1) + s1 * wp_d["a1"].unsqueeze(1)
        xy_s1 = wp_d["p0_xy"].unsqueeze(1).expand(B, F, 2)

        # Segment 2 (straight walk Profile.s)
        tw = (tt - t1).clamp(min=0.0)
        ta = wp_d["ta"].unsqueeze(1)
        t_dec = wp_d["t_dec"].unsqueeze(1)
        dur2 = wp_d["dur2"].unsqueeze(1)
        vp = wp_d["vp"].unsqueeze(1)
        wdist = wp_d["wdist"].unsqueeze(1)
        da = 0.5 * self.acc * ta * ta
        u_rem = (dur2 - tw).clamp(min=0.0)
        s_acc = 0.5 * self.acc * tw * tw
        s_cru = da + vp * (tw - ta)
        s_dec = wdist - 0.5 * self.acc * u_rem * u_rem
        s_w = torch.where(tw <= ta, s_acc, torch.where(tw <= t_dec, s_cru, torch.where(tw >= dur2, wdist, s_dec)))
        xy_s2 = wp_d["p0_xy"].unsqueeze(1) + wp_d["dir_xy"].unsqueeze(1) * s_w.unsqueeze(-1)
        yaw_s2 = wp_d["heading"].unsqueeze(1).expand(B, F)

        # Segment 3 (final turn at goal_xy)
        u3 = ((tt - t2) / wp_d["dur3"].clamp(min=1e-9).unsqueeze(1)).clamp(0.0, 1.0)
        s3 = u3 * u3 * (3.0 - 2.0 * u3)
        yaw_s3 = wp_d["heading"].unsqueeze(1) + s3 * wp_d["a2"].unsqueeze(1)
        # Note: Motor.walk_to puts segment 3 at goal_xy (NOT p0 + wdist*dir!), exact match to motor.py line 464!
        xy_s3 = wp_d["goal_xy"].unsqueeze(1).expand(B, F, 2)
        # If dur3 == 0 (no final turn, e.g. task walk!), after t2 it holds the end of segment 2 (p0 + wdist*dir)!
        has_t2 = (wp_d["dur3"] > 0.0).unsqueeze(1)
        xy_end = torch.where(has_t2.unsqueeze(-1), xy_s3, xy_s2)
        yaw_end = torch.where(has_t2, yaw_s3, yaw_s2)

        in_s1 = (tt < t1) & (wp_d["dur1"].unsqueeze(1) > 0.0)
        in_s2 = (~in_s1) & (tt < t2) & (wp_d["dur2"].unsqueeze(1) > 0.0)
        xy = torch.where(in_s1.unsqueeze(-1), xy_s1, torch.where(in_s2.unsqueeze(-1), xy_s2, xy_end))
        yaw = torch.where(in_s1, yaw_s1, torch.where(in_s2, yaw_s2, yaw_end))
        pel_pos = torch.cat([xy, wp_d["p0_z"].view(B, 1, 1).expand(B, F, 1)], dim=-1)  # (B, F, 3)
        pel_quat = yaw_quat_wxyz(yaw)  # (B, F, 4)

        # Transform static stand keypoints into world frame
        N = self.kp_pos_pel.shape[0]
        pq_exp = pel_quat.unsqueeze(2).expand(B, F, N, 4)
        kp_pos = pel_pos.unsqueeze(2) + quat_apply(pq_exp, self.kp_pos_pel.view(1, 1, N, 3).expand(B, F, N, 3))
        kp_quat = quat_mul(pq_exp, self.kp_quat_pel.view(1, 1, N, 4).expand(B, F, N, 4))
        return kp_pos, kp_quat, pel_pos, pel_quat


class BatchedWarpSim:
    """CUDA-graphed MuJoCo Warp simulator for B parallel G1 Dex1 robots."""

    def __init__(self, xml_path: str, B: int, bpol: BatchedScaleBFM, device: str = "cuda"):
        wp.init()
        self.B = B
        self.dev = torch.device(device)
        self.bpol = bpol
        self.cfg = bpol.cfg
        self.meta = bpol.meta

        m_src = mujoco.MjModel.from_xml_path(str(xml_path))
        m_src.opt.timestep = 0.005
        m_src.opt.noslip_iterations = 0
        self.m_cpu = m_src
        self.m_gpu = mjw.put_model(m_src)
        self.d_gpu = mjw.make_data(m_src, nworld=B, nconmax=36, njmax=164, naccdmax=B * 10)

        # Zero-copy Torch views into Warp arrays
        self.qpos = wp.to_torch(self.d_gpu.qpos)          # (B, nq)
        self.qvel = wp.to_torch(self.d_gpu.qvel)          # (B, nv)
        self.ctrl = wp.to_torch(self.d_gpu.ctrl)          # (B, nu)
        self.xpos = wp.to_torch(self.d_gpu.xpos)          # (B, nbody, 3)
        self.xmat = wp.to_torch(self.d_gpu.xmat)          # (B, nbody, 3, 3)
        self.xquat = wp.to_torch(self.d_gpu.xquat)        # (B, nbody, 4)
        self.geom_xpos = wp.to_torch(self.d_gpu.geom_xpos)  # (B, ngeom, 3)
        self.qacc_ws = wp.to_torch(self.d_gpu.qacc_warmstart)

        # Indices in ScaleBFM order and MuJoCo order
        jn = bpol.jn
        jid_s = [mujoco.mj_name2id(m_src, mujoco.mjtObj.mjOBJ_JOINT, n) for n in jn]
        self.qadr_s = np.array([m_src.jnt_qposadr[j] for j in jid_s], dtype=np.int64)
        self.vadr_s = np.array([m_src.jnt_dofadr[j] for j in jid_s], dtype=np.int64)
        self.act_s = np.array([next(a for a in range(m_src.nu) if m_src.actuator_trnid[a, 0] == j) for j in jid_s], dtype=np.int64)
        self.lim_s = np.array([m_src.jnt_range[j] if m_src.jnt_limited[j] else (-1e9, 1e9) for j in jid_s], dtype=np.float32)

        jid_mj = [mujoco.mj_name2id(m_src, mujoco.mjtObj.mjOBJ_JOINT, n) for n in MUJOCO_JOINT_NAMES]
        self.qadr_mj = np.array([m_src.jnt_qposadr[j] for j in jid_mj], dtype=np.int64)

        gnames = ("left_hand_gripper_1_joint", "left_hand_gripper_2_joint", "right_hand_gripper_1_joint", "right_hand_gripper_2_joint")
        gj = [mujoco.mj_name2id(m_src, mujoco.mjtObj.mjOBJ_JOINT, n) for n in gnames]
        self.gq = np.array([m_src.jnt_qposadr[j] for j in gj], dtype=np.int64)
        self.gv = np.array([m_src.jnt_dofadr[j] for j in gj], dtype=np.int64)
        self.gact = np.array([next(a for a in range(m_src.nu) if m_src.actuator_trnid[a, 0] == j) for j in gj], dtype=np.int64)

        self.qadr_s_t = torch.tensor(self.qadr_s, dtype=torch.long, device=self.dev)
        self.vadr_s_t = torch.tensor(self.vadr_s, dtype=torch.long, device=self.dev)
        self.qadr_mj_t = torch.tensor(self.qadr_mj, dtype=torch.long, device=self.dev)
        self.act_s_t = torch.tensor(self.act_s, dtype=torch.long, device=self.dev)
        self.gq_t = torch.tensor(self.gq, dtype=torch.long, device=self.dev)
        self.gv_t = torch.tensor(self.gv, dtype=torch.long, device=self.dev)
        self.gact_t = torch.tensor(self.gact, dtype=torch.long, device=self.dev)
        self.lim_s_lo = torch.tensor(self.lim_s[:, 0], dtype=torch.float32, device=self.dev)
        self.lim_s_hi = torch.tensor(self.lim_s[:, 1], dtype=torch.float32, device=self.dev)

        self.kp_t = torch.tensor(self.meta["stiffness"], dtype=torch.float32, device=self.dev)
        self.kd_t = torch.tensor(self.meta["damping"], dtype=torch.float32, device=self.dev)
        self.tlim_t = torch.tensor(self.meta["torque_limit"], dtype=torch.float32, device=self.dev)
        self.def_q_s = np.asarray(self.meta["default_dof_pos"], dtype=np.float64)

        # Body IDs in sim MjModel
        self.b_pelvis = m_src.body("pelvis").id
        self.b_torso = m_src.body("torso_link").id
        self.b_wrist_l = m_src.body("left_wrist_yaw_link").id
        self.b_wrist_r = m_src.body("right_wrist_yaw_link").id
        self.b_ankle_l = m_src.body("left_ankle_roll_link").id
        self.b_ankle_r = m_src.body("right_ankle_roll_link").id

        # Sole geom IDs for fast zero-loop BatchedOdoRoot
        sole_gids = []
        for bid in (self.b_ankle_l, self.b_ankle_r):
            on = [g for g in range(m_src.ngeom) if m_src.geom_bodyid[g] == bid]
            box = [g for g in on if m_src.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
            assert box, f"Expected box sole geom on body {bid}"
            sole_gids.append(box[0])
        self.sole_gids_t = torch.tensor(sole_gids, dtype=torch.long, device=self.dev)

        # Clean standing pose (matching sc_collect.Host clean_stance)
        d0 = mujoco.MjData(m_src)
        mujoco.mj_resetData(m_src, d0)
        d0.qpos[2] = RT.PELVIS_Z + 0.02
        d0.qpos[self.qadr_s] = self.def_q_s
        d0.qpos[self.gq] = RT.GRIP_OPEN
        mujoco.mj_forward(m_src, d0)
        d0.qpos[2] += 0.005 - self._lowest_foot_z_cpu(m_src, d0)
        mujoco.mj_forward(m_src, d0)
        self.clean_qpos = d0.qpos.copy().astype(np.float32)
        self.clean_z = float(d0.qpos[2])
        self.clean_q_mj = d0.qpos[self.qadr_mj].copy().astype(np.float32)

        # Precompute foot collision geom AABB corners in ankle_roll_link body frames for exact batched GPU spawn drop!
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64)
        self.foot_corners_local = {}  # body_id -> (M, 3) corners in ankle_roll_link frame
        for bid in (self.b_ankle_l, self.b_ankle_r):
            pts = []
            for g in range(m_src.ngeom):
                if m_src.geom_bodyid[g] == bid and (m_src.geom_contype[g] or m_src.geom_conaffinity[g]):
                    Rg = np.zeros(9)
                    mujoco.mju_quat2Mat(Rg, m_src.geom_quat[g])
                    Rg = Rg.reshape(3, 3)
                    # geom_aabb is in geom frame -> transform to body frame
                    c_g = m_src.geom_aabb[g, :3] + signs * m_src.geom_aabb[g, 3:]
                    c_b = m_src.geom_pos[g] + c_g @ Rg.T
                    pts.append(c_b)
            self.foot_corners_local[bid] = torch.tensor(np.concatenate(pts, axis=0), dtype=torch.float32, device=self.dev)

        # Static target tensor buffer for CUDA-graphed 4-substep PD step!
        self._tgt_buf = torch.zeros(B, 29, dtype=torch.float32, device=self.dev)
        self._graph = None
        self._capture_step_graph()

    @staticmethod
    def _lowest_foot_z_cpu(m, d) -> float:
        f_bids = {m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id}
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        return min(
            float((d.geom_xpos[g] + (m.geom_aabb[g, :3] + signs * m.geom_aabb[g, 3:]) @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min())
            for g in range(m.ngeom)
            if m.geom_bodyid[g] in f_bids and (m.geom_contype[g] or m.geom_conaffinity[g])
        )

    def _capture_step_graph(self) -> None:
        """Capture mjw.step into a CUDA graph (matches task-2260 261k ctrl/s pattern!)."""
        self.qpos[:] = torch.tensor(self.clean_qpos, device=self.dev)
        self.qvel.zero_()
        self.ctrl.zero_()
        mjw.forward(self.m_gpu, self.d_gpu)
        for _ in range(2):
            mjw.step(self.m_gpu, self.d_gpu)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            mjw.step(self.m_gpu, self.d_gpu)
        self._graph = cap.graph
        self.qpos[:] = torch.tensor(self.clean_qpos, device=self.dev)
        self.qvel.zero_()
        self.ctrl.zero_()
        self.qacc_ws.zero_()
        mjw.forward(self.m_gpu, self.d_gpu)
        wp.synchronize()

    def step_pd(self, tgt_s: torch.Tensor) -> None:
        """Execute 1 control tick (4 × 5ms substeps) with target joint positions `tgt_s` (B, 29, ScaleBFM order)."""
        cfg = self.cfg
        for _ in range(4):
            tau = self.kp_t * (tgt_s - self.qpos[:, self.qadr_s_t]) - self.kd_t * self.qvel[:, self.vadr_s_t]
            self.ctrl[:, self.act_s_t] = torch.clamp(tau, -self.tlim_t, self.tlim_t)
            gtau = cfg.grip_kp * (RT.GRIP_OPEN - self.qpos[:, self.gq_t]) - cfg.grip_kd * self.qvel[:, self.gv_t]
            self.ctrl[:, self.gact_t] = torch.clamp(gtau, -cfg.grip_clip, cfg.grip_clip)
            wp.capture_launch(self._graph)

    def reset_all(self, noise_s: np.ndarray | None = None) -> None:
        """Reset all B worlds with per-world joint noise (B, 29, ScaleBFM order), dropping feet to 5 mm above floor."""
        base = torch.tensor(self.clean_qpos, dtype=torch.float32, device=self.dev).unsqueeze(0).repeat(self.B, 1)
        if noise_s is not None:
            n_t = torch.tensor(noise_s, dtype=torch.float32, device=self.dev)
            base[:, self.qadr_s_t] = torch.clamp(base[:, self.qadr_s_t] + n_t, self.lim_s_lo, self.lim_s_hi)
        self.qpos.copy_(base)
        self.qvel.zero_()
        self.ctrl.zero_()
        self.qacc_ws.zero_()
        mjw.forward(self.m_gpu, self.d_gpu)
        # Drop feet to exactly 5 mm above z=0 (matching Motor.reset line 295!)
        low_z = torch.full((self.B,), 1e9, dtype=torch.float32, device=self.dev)
        for bid, c_loc in self.foot_corners_local.items():
            bp = self.xpos[:, bid, :]     # (B, 3)
            bm = self.xmat[:, bid, :, :]  # (B, 3, 3)
            cz = bp[:, 2:3] + torch.einsum("bj,mj->bm", bm[:, 2, :], c_loc)
            low_z = torch.minimum(low_z, cz.min(dim=1).values)
        self.qpos[:, 2] += 0.005 - low_z
        mjw.forward(self.m_gpu, self.d_gpu)
