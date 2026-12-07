"""Batched PyTorch G1 Forward Kinematics, Analytical Jacobians, and WholeBodyIK (GPU).

Matches `locomani.primitives.whole_body_ik.WholeBodyIK` (on `walk_mars/scene_locomani.xml`)
and `locomani.backends.scalebfm.motor.Keypoints` (on `simple_g1_dex1/scene_locomani.xml`)
to machine precision while solving thousands of multi-waypoint WholeBodyIK problems in
milliseconds on a single RTX 5090.
"""
from __future__ import annotations

import math
from typing import Sequence

import mujoco
import numpy as np
import torch

from locomani.primitives.g1_joints import MUJOCO_JOINT_NAMES


def quat_mul_wxyz(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dim=-1,
    )


def quat_to_mat_wxyz(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def mat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Stable vectorized 3x3 rotation matrix -> unit quaternion (w, x, y, z)."""
    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = r00 + r11 + r22

    # Four Shepperd branches
    s0 = torch.sqrt(torch.clamp(1.0 + tr, min=1e-12)) * 2.0
    q0 = torch.stack([0.25 * s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0], dim=-1)

    s1 = torch.sqrt(torch.clamp(1.0 + r00 - r11 - r22, min=1e-12)) * 2.0
    q1 = torch.stack([(r21 - r12) / s1, 0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1], dim=-1)

    s2 = torch.sqrt(torch.clamp(1.0 + r11 - r00 - r22, min=1e-12)) * 2.0
    q2 = torch.stack([(r02 - r20) / s2, (r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2], dim=-1)

    s3 = torch.sqrt(torch.clamp(1.0 + r22 - r00 - r11, min=1e-12)) * 2.0
    q3 = torch.stack([(r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3], dim=-1)

    c0 = tr > 0.0
    c1 = (r00 > r11) & (r00 > r22)
    c2 = r11 > r22
    q = torch.where(c0.unsqueeze(-1), q0, torch.where(c1.unsqueeze(-1), q1, torch.where(c2.unsqueeze(-1), q2, q3)))
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-12)
    return q


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula: axis (..., 3) unit, angle (...,) -> (..., 3, 3)."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    omc = 1.0 - c
    kx, ky, kz = axis.unbind(-1)
    r00 = c + kx * kx * omc
    r01 = kx * ky * omc - kz * s
    r02 = kx * kz * omc + ky * s
    r10 = ky * kx * omc + kz * s
    r11 = c + ky * ky * omc
    r12 = ky * kz * omc - kx * s
    r20 = kz * kx * omc - ky * s
    r21 = kz * ky * omc + kx * s
    r22 = c + kz * kz * omc
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def rotvec_batch(R: torch.Tensor) -> torch.Tensor:
    """Batched SO(3) log map: R (..., 3, 3) -> rotvec (..., 3)."""
    v = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    c = 0.5 * (tr - 1.0)
    s = 0.5 * torch.linalg.norm(v, dim=-1)
    theta = torch.atan2(s, c)
    # Near theta=0: 0.5 * theta / s -> 0.5
    scale = torch.where(s > 1e-7, 0.5 * theta / s.clamp(min=1e-12), torch.full_like(s, 0.5))
    rv = v * scale.unsqueeze(-1)

    # Handle angles very close to pi (c < -0.999) via diagonal extraction
    near_pi = c < -0.999
    if near_pi.any():
        diag = torch.diagonal(R, dim1=-2, dim2=-1)
        ax_sq = torch.clamp((diag + 1.0) * 0.5, min=0.0)
        ax = torch.sqrt(ax_sq)
        # Pick signs consistent with off-diagonals
        max_idx = torch.argmax(ax, dim=-1)
        s_x = torch.where(max_idx == 0, torch.ones_like(ax[..., 0]),
                          torch.where(max_idx == 1, torch.sign(R[..., 0, 1] + R[..., 1, 0]),
                                      torch.sign(R[..., 0, 2] + R[..., 2, 0])))
        s_y = torch.where(max_idx == 1, torch.ones_like(ax[..., 1]),
                          torch.where(max_idx == 0, torch.sign(R[..., 0, 1] + R[..., 1, 0]),
                                      torch.sign(R[..., 1, 2] + R[..., 2, 1])))
        s_z = torch.where(max_idx == 2, torch.ones_like(ax[..., 2]),
                          torch.where(max_idx == 0, torch.sign(R[..., 0, 2] + R[..., 2, 0]),
                                      torch.sign(R[..., 1, 2] + R[..., 2, 1])))
        sgn = torch.stack([torch.where(s_x == 0, torch.ones_like(s_x), s_x),
                           torch.where(s_y == 0, torch.ones_like(s_y), s_y),
                           torch.where(s_z == 0, torch.ones_like(s_z), s_z)], dim=-1)
        ax = ax * sgn
        ax = ax / torch.linalg.norm(ax, dim=-1, keepdim=True).clamp(min=1e-12)
        rv_pi = ax * theta.unsqueeze(-1)
        rv = torch.where(near_pi.unsqueeze(-1), rv_pi, rv)
    return rv


def expmap_batch(v: torch.Tensor) -> torch.Tensor:
    """Batched SO(3) exp map: v (..., 3) -> R (..., 3, 3)."""
    theta = torch.linalg.norm(v, dim=-1)
    safe_th = theta.clamp(min=1e-8)
    axis = v / safe_th.unsqueeze(-1)
    R = axis_angle_to_mat(axis, theta)
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand_as(R)
    return torch.where((theta < 1e-8).unsqueeze(-1).unsqueeze(-1), eye, R)


def log_jacobian_batch(phi: torch.Tensor) -> torch.Tensor:
    """Inverse left Jacobian of SO(3): phi (..., 3) -> (..., 3, 3)."""
    theta2 = (phi * phi).sum(dim=-1)
    theta = torch.sqrt(theta2.clamp(min=1e-16))
    px, py, pz = phi.unbind(-1)
    z = torch.zeros_like(px)
    K = torch.stack(
        [
            torch.stack([z, -pz, py], dim=-1),
            torch.stack([pz, z, -px], dim=-1),
            torch.stack([-py, px, z], dim=-1),
        ],
        dim=-2,
    )
    coef = torch.where(
        theta < 1e-4,
        1.0 / 12.0 + theta2 / 720.0,
        1.0 / theta2.clamp(min=1e-12)
        - (1.0 + torch.cos(theta)) / (2.0 * theta * torch.sin(theta)).clamp(min=1e-12),
    )
    eye = torch.eye(3, dtype=phi.dtype, device=phi.device).expand_as(K)
    return eye - 0.5 * K + coef.unsqueeze(-1).unsqueeze(-1) * (K @ K)


def rot_y_batch(pitch: torch.Tensor) -> torch.Tensor:
    c = torch.cos(pitch)
    s = torch.sin(pitch)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack(
        [
            torch.stack([c, z, s], dim=-1),
            torch.stack([z, o, z], dim=-1),
            torch.stack([-s, z, c], dim=-1),
        ],
        dim=-2,
    )


def rot_z_batch(yaw: torch.Tensor) -> torch.Tensor:
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    return torch.stack(
        [
            torch.stack([c, -s, z], dim=-1),
            torch.stack([s, c, z], dim=-1),
            torch.stack([z, z, o], dim=-1),
        ],
        dim=-2,
    )


class BatchedG1FK:
    """Exact batched PyTorch FK + CoM + analytical geometric Jacobians for a MuJoCo G1 XML.

    Walks the entire subtree rooted at `pelvis` (all 29 MuJoCo revolute joints + any fixed/zero-qpos
    child bodies like grippers so subtree CoM matches `mj_comPos` identically).
    """

    def __init__(self, xml_path: str, device: str = "cuda", dtype: torch.dtype = torch.float32, skip_fixed: bool = False):
        self.m = m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.dev = torch.device(device)
        self.dtype = dtype

        mj_joint_idx = {name: i for i, name in enumerate(MUJOCO_JOINT_NAMES)}
        pelvis_id = m.body("pelvis").id
        # Collect bodies in pelvis's subtree in topological order.
        # When skip_fixed=True (used for fast ScaleBFM keypoint FK without CoM), omit non-29-DoF child bodies (fingers).
        in_sub = {pelvis_id}
        sub_bids = [pelvis_id]
        for b in range(pelvis_id + 1, m.nbody):
            if int(m.body_parentid[b]) in in_sub:
                if skip_fixed:
                    jnum = int(m.body_jntnum[b])
                    if jnum != 1:
                        continue
                    jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.body_jntadr[b]))
                    if jname not in mj_joint_idx:
                        continue
                in_sub.add(b)
                sub_bids.append(b)
        self.sub_bids = sub_bids
        self.n_bodies = len(sub_bids)
        self.mj_to_local = {b: i for i, b in enumerate(sub_bids)}
        self.name_to_local = {
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): i for i, b in enumerate(sub_bids)
        }

        # Precompute per-body static kinematic data
        # Evaluate qpos0 once to get exact fixed-joint offsets (for gripper joints at qpos0)
        d0 = mujoco.MjData(m)
        d0.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d0)

        self.parent_local: list[int] = [-1] * self.n_bodies
        self.joint_idx: list[int] = [-1] * self.n_bodies  # 0..28 in MUJOCO_JOINT_NAMES, or -1 if fixed
        self.joint_to_body: list[int] = [-1] * 29

        local_pos = np.zeros((self.n_bodies, 3), dtype=np.float64)
        local_mat = np.zeros((self.n_bodies, 3, 3), dtype=np.float64)
        jnt_pos = np.zeros((self.n_bodies, 3), dtype=np.float64)
        jnt_axis = np.zeros((self.n_bodies, 3), dtype=np.float64)
        jnt_q0 = np.zeros(self.n_bodies, dtype=np.float64)
        body_mass = np.zeros(self.n_bodies, dtype=np.float64)
        body_ipos = np.zeros((self.n_bodies, 3), dtype=np.float64)

        for i, b in enumerate(sub_bids):
            body_mass[i] = float(m.body_mass[b])
            body_ipos[i] = m.body_ipos[b].astype(np.float64)
            if i == 0:
                self.parent_local[i] = -1
                local_mat[i] = np.eye(3)
                continue
            p_mj = int(m.body_parentid[b])
            self.parent_local[i] = self.mj_to_local[p_mj]
            local_pos[i] = m.body_pos[b].astype(np.float64)
            q_b = m.body_quat[b].astype(np.float64)
            R_b = np.zeros(9)
            mujoco.mju_quat2Mat(R_b, q_b)
            local_mat[i] = R_b.reshape(3, 3)

            jnum = int(m.body_jntnum[b])
            if jnum == 1:
                jid = int(m.body_jntadr[b])
                jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
                if jname in mj_joint_idx:
                    k = mj_joint_idx[jname]
                    assert int(m.jnt_type[jid]) == mujoco.mjtJoint.mjJNT_HINGE
                    self.joint_idx[i] = k
                    self.joint_to_body[k] = i
                    jnt_pos[i] = m.jnt_pos[jid].astype(np.float64)
                    ax = m.jnt_axis[jid].astype(np.float64)
                    jnt_axis[i] = ax / np.linalg.norm(ax)
                    jnt_q0[i] = float(m.qpos0[int(m.jnt_qposadr[jid])])
                else:
                    # Non-29-DoF joint (e.g., slide gripper or dummy hand joint): keep fixed at qpos0
                    # Its transform relative to parent at qpos0 is exact from d0!
                    Rp = d0.xmat[p_mj].reshape(3, 3)
                    local_pos[i] = Rp.T @ (d0.xpos[b] - d0.xpos[p_mj])
                    local_mat[i] = Rp.T @ d0.xmat[b].reshape(3, 3)
            elif jnum > 1:
                raise RuntimeError(f"Unsupported multi-joint body {b} (jnum={jnum})")

        assert all(x >= 0 for x in self.joint_to_body), "Missing one of the 29 MuJoCo joints!"

        # Precompute ancestor/descendant masks for fast Jacobian & subtree CoM assembly
        # desc[j, b] = True iff body b is in joint j's subtree (including joint j's own body)
        desc = np.zeros((29, self.n_bodies), dtype=bool)
        for j in range(29):
            jb = self.joint_to_body[j]
            desc[j, jb] = True
            for b in range(jb + 1, self.n_bodies):
                if desc[j, self.parent_local[b]]:
                    desc[j, b] = True
        self.desc_np = desc  # (29, n_bodies)

        # Store static tensors on device
        self.local_pos = torch.tensor(local_pos, dtype=dtype, device=self.dev)
        self.local_mat = torch.tensor(local_mat, dtype=dtype, device=self.dev)
        self.jnt_pos = torch.tensor(jnt_pos, dtype=dtype, device=self.dev)
        self.jnt_axis = torch.tensor(jnt_axis, dtype=dtype, device=self.dev)
        self.jnt_q0 = torch.tensor(jnt_q0, dtype=dtype, device=self.dev)
        self.body_mass = torch.tensor(body_mass, dtype=dtype, device=self.dev)
        self.total_mass = float(body_mass.sum())
        self.body_ipos = torch.tensor(body_ipos, dtype=dtype, device=self.dev)
        self.desc_mass = torch.tensor(
            desc.astype(np.float64) * body_mass[None, :], dtype=dtype, device=self.dev
        )  # (29, n_bodies)
        self.sub_mass_frac = torch.tensor(
            (desc.astype(np.float64) * body_mass[None, :]).sum(axis=1) / self.total_mass,
            dtype=dtype,
            device=self.dev,
        )  # (29,)

        # Joint limits in MUJOCO_JOINT_NAMES order
        jids_29 = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in MUJOCO_JOINT_NAMES]
        self.jnt_range_np = m.jnt_range[jids_29].copy().astype(np.float64)

        # Common body indices
        self.b_pelvis = self.name_to_local["pelvis"]
        self.b_torso = self.name_to_local["torso_link"]
        self.b_feet = [self.name_to_local["left_ankle_roll_link"], self.name_to_local["right_ankle_roll_link"]]
        self.b_hands = [self.name_to_local["left_wrist_yaw_link"], self.name_to_local["right_wrist_yaw_link"]]

        # Sole geom offsets in ankle_roll_link frame (for exact OdoRoot LegOdometry)
        self.sole_local = []
        for s in ("left", "right"):
            b_mj = m.body(f"{s}_ankle_roll_link").id
            on = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b_mj]
            box = [g for g in on if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
            geoms = box[:1] or [
                g for g in on if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE and m.geom_contype[g]
            ]
            # Average geom_pos in body frame (exact match to d.geom_xpos[sole].mean(0)!)
            off = np.mean([m.geom_pos[g] for g in geoms], axis=0)
            self.sole_local.append(off)
        self.sole_local_t = torch.tensor(np.array(self.sole_local), dtype=dtype, device=self.dev)  # (2, 3)

        # Precompute chain lists for the 4 limbs + pelvis (for fast Jacobian indexing)
        self.foot_anc = [np.flatnonzero(desc[:, b]).tolist() for b in self.b_feet]
        self.hand_anc = [np.flatnonzero(desc[:, b]).tolist() for b in self.b_hands]
        self.torso_anc = np.flatnonzero(desc[:, self.b_torso]).tolist()

        # Precompute body->joint-index mapping for batched angle computation
        self.has_jnt_pos = bool(np.abs(jnt_pos).max() > 1e-12)

    def forward(
        self,
        base_pos: torch.Tensor,   # (..., 3)
        base_mat: torch.Tensor,   # (..., 3, 3)
        q_mj: torch.Tensor,       # (..., 29)
        *,
        need_com: bool = False,
        need_joints_world: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Compute world positions & rotation matrices for all subtree bodies."""
        batch_shape = base_pos.shape[:-1]
        pos_list = [None] * self.n_bodies
        mat_list = [None] * self.n_bodies
        pos_list[0] = base_pos
        mat_list[0] = base_mat

        j_anchor = [None] * 29 if need_joints_world else None
        j_axis_w = [None] * 29 if need_joints_world else None

        # Precompute all 29 local joint rotation matrices in ONE batched call!
        # Map joint indices to angles (q - q0)
        q0_29 = torch.stack([self.jnt_q0[b] for b in self.joint_to_body])
        ax_29 = torch.stack([self.jnt_axis[b] for b in self.joint_to_body])  # (29, 3)
        R_j_all = axis_angle_to_mat(ax_29.expand(*batch_shape, 29, 3), q_mj - q0_29)  # (..., 29, 3, 3)

        for i in range(1, self.n_bodies):
            pi = self.parent_local[i]
            pp = pos_list[pi]
            Rp = mat_list[pi]
            p_pre = pp + torch.einsum("...ij,j->...i", Rp, self.local_pos[i])
            R_pre = Rp @ self.local_mat[i]
            ji = self.joint_idx[i]
            if ji >= 0:
                R_b = R_pre @ R_j_all[..., ji, :, :]
                if self.has_jnt_pos:
                    o_j = p_pre + torch.einsum("...ij,j->...i", R_pre, self.jnt_pos[i])
                    p_b = o_j - torch.einsum("...ij,j->...i", R_b, self.jnt_pos[i])
                else:
                    o_j = p_pre
                    p_b = p_pre
                if need_joints_world:
                    j_anchor[ji] = o_j
                    j_axis_w[ji] = torch.einsum("...ij,j->...i", R_pre, self.jnt_axis[i])
            else:
                p_b = p_pre
                R_b = R_pre
            pos_list[i] = p_b
            mat_list[i] = R_b

        xpos = torch.stack(pos_list, dim=-2)  # (..., n_bodies, 3)
        xmat = torch.stack(mat_list, dim=-3)  # (..., n_bodies, 3, 3)
        out = {"xpos": xpos, "xmat": xmat}

        if need_com:
            # Body world CoM = xpos + xmat @ body_ipos
            xipos = xpos + torch.einsum("...bij,bj->...bi", xmat, self.body_ipos)  # (..., n_bodies, 3)
            com = torch.einsum("...bi,b->...i", xipos, self.body_mass) / self.total_mass
            out["xipos"] = xipos
            out["com"] = com

        if need_joints_world:
            out["j_anchor"] = torch.stack(j_anchor, dim=-2)  # (..., 29, 3)
            out["j_axis"] = torch.stack(j_axis_w, dim=-2)    # (..., 29, 3)
        return out

    def keypoints(
        self,
        base_pos: torch.Tensor,   # (..., 3)
        base_quat: torch.Tensor,  # (..., 4) wxyz
        q_mj: torch.Tensor,       # (..., 29)
        body_indices: Sequence[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pos, quat_wxyz) for selected body indices: (..., N, 3), (..., N, 4)."""
        R0 = quat_to_mat_wxyz(base_quat)
        fk = self.forward(base_pos, R0, q_mj, need_com=False, need_joints_world=False)
        idx = list(body_indices)
        pos = fk["xpos"][..., idx, :]
        quat = mat_to_quat_wxyz(fk["xmat"][..., idx, :, :])
        return pos, quat


class BatchedWholeBodyIK:
    """Exact GPU batched WholeBodyIK solver matching `locomani.primitives.whole_body_ik.WholeBodyIK`.

    Uses damped Levenberg-Marquardt with exact analytical Jacobians and projected box bounds.
    """

    def __init__(
        self,
        fk: BatchedG1FK,
        *,
        tool_offset: tuple[float, float, float] = (0.13, 0.0, 0.0),
        waist_pitch_max: float = 0.52,
        pelvis_height_min: float = 0.40,
        pelvis_pitch_max: float = 0.70,
        knee_max: float = 1.5,
        pelvis_forward_max: float = 0.20,
        elbow_min_deg: float = 5.0,
        com_weight: float = 5.0,
    ):
        self.fk = fk
        self.dev = fk.dev
        self.dtype = fk.dtype
        self.tool_offset = torch.tensor(tool_offset, dtype=fk.dtype, device=fk.dev)
        self.waist_pitch_max = float(waist_pitch_max)
        self.pelvis_height_min = float(pelvis_height_min)
        self.pelvis_pitch_max = float(pelvis_pitch_max)
        self.knee_max = float(knee_max)
        self.pelvis_forward_max = float(pelvis_forward_max)
        self.com_weight = float(com_weight)

        # Static joint bounds (29, 2) matching WholeBodyIK.__init__ lines 137-141
        ranges = fk.jnt_range_np.copy()
        ranges[14, 1] = min(ranges[14, 1], waist_pitch_max)
        ranges[[3, 9], 0] = 0.05
        ranges[[3, 9], 1] = np.minimum(ranges[[3, 9], 1], knee_max)
        ranges[[18, 25], 0] = np.maximum(ranges[[18, 25], 0], math.radians(elbow_min_deg))
        self.q_lo = torch.tensor(ranges[:, 0], dtype=fk.dtype, device=fk.dev)
        self.q_hi = torch.tensor(ranges[:, 1], dtype=fk.dtype, device=fk.dev)

        # Precompute ancestor boolean masks (29,) for feet & hands to vectorize Jacobian columns
        desc_t = torch.tensor(fk.desc_np, dtype=fk.dtype, device=fk.dev)  # (29, n_bodies)
        self.foot_anc_m = torch.stack([desc_t[:, b] for b in fk.b_feet], dim=0)  # (2, 29)
        self.hand_anc_m = torch.stack([desc_t[:, b] for b in fk.b_hands], dim=0)  # (2, 29)
        self.desc_mass = fk.desc_mass  # (29, n_bodies)
        self.total_mass = fk.total_mass

    def build_problem(
        self,
        base_pos0: torch.Tensor,   # (B, 3)
        base_quat0: torch.Tensor,  # (B, 4) wxyz
        q0: torch.Tensor,          # (B, 29)
        pelvis_z_target: torch.Tensor | None = None,  # (B,) with -1 or nan for None (standing)
        ik_from_ref: torch.Tensor | None = None,      # (B,) bool
    ) -> dict[str, torch.Tensor]:
        """Build fixed support state (feet_pos, feet_rot, com0, heading, lo, hi, seed) for B problems."""
        B = base_pos0.shape[0]
        rot0 = quat_to_mat_wxyz(base_quat0)  # (B, 3, 3)
        # Match Rotation.from_matrix(rot0).as_euler("xyz")[1]:
        # In extrinsic/intrinsic 'xyz' (Rx(a) Ry(b) Rz(c)): R[0, 2] = sin(b), R[2, 2] = cos(a)*cos(b), ...
        # Wait: scipy 'xyz' (lowercase = extrinsic) is Rz(c) Ry(b) Rx(a), where R[2, 0] = -sin(b)!
        # Let's match scipy Rotation.as_euler("xyz")[1] EXACTLY!
        # In scipy extrinsic "xyz": R = Rz(z) @ Ry(y) @ Rx(x) -> R[2, 0] = -sin(y)!
        pitch0 = torch.asin(torch.clamp(-rot0[:, 2, 0], -1.0, 1.0))  # (B,)
        heading = rot0 @ rot_y_batch(-pitch0)  # (B, 3, 3)

        initial = torch.cat([base_pos0, pitch0.unsqueeze(-1), q0], dim=-1)  # (B, 33)
        fk0 = self.fk.forward(base_pos0, rot0, q0, need_com=True, need_joints_world=False)
        feet_pos = fk0["xpos"][:, self.fk.b_feet, :].clone()     # (B, 2, 3)
        feet_rot = fk0["xmat"][:, self.fk.b_feet, :, :].clone()  # (B, 2, 3, 3)
        com0 = fk0["com"][:, :2].clone()                         # (B, 2)

        # Bounds
        lo = torch.empty((B, 33), dtype=self.dtype, device=self.dev)
        hi = torch.empty((B, 33), dtype=self.dtype, device=self.dev)
        lo[:, 0] = base_pos0[:, 0] - 0.3
        lo[:, 1] = base_pos0[:, 1] - 0.15
        lo[:, 2] = self.pelvis_height_min
        lo[:, 3] = torch.minimum(torch.zeros_like(pitch0), pitch0)
        lo[:, 4:] = self.q_lo

        hi[:, 0] = base_pos0[:, 0] + self.pelvis_forward_max
        hi[:, 1] = base_pos0[:, 1] + 0.15
        hi[:, 2] = torch.clamp(base_pos0[:, 2] + 0.02, min=self.pelvis_height_min + 0.01)
        hi[:, 3] = self.pelvis_pitch_max
        hi[:, 4:] = self.q_hi

        if pelvis_z_target is not None:
            has_pz = pelvis_z_target > 0.0
            hi[:, 2] = torch.where(has_pz, torch.maximum(hi[:, 2], pelvis_z_target + 0.01), hi[:, 2])
            pz_ref = torch.where(has_pz, pelvis_z_target, base_pos0[:, 2])
        else:
            pz_ref = base_pos0[:, 2].clone()

        # Default seed matching WholeBodyIK.__init__ lines 161-165
        seed = initial.clone()
        seed[:, 3] = 0.3
        seed[:, 4] -= 0.3
        seed[:, 10] -= 0.3
        seed[:, 18] = min(0.45, self.waist_pitch_max)
        if ik_from_ref is not None:
            seed = torch.where(ik_from_ref.unsqueeze(-1), initial, seed)
        seed = torch.clamp(seed, lo, hi)

        return dict(
            q0=q0,
            base0=base_pos0,
            heading=heading,
            feet_pos=feet_pos,
            feet_rot=feet_rot,
            com0=com0,
            lo=lo,
            hi=hi,
            pz_ref=pz_ref,
            seed=seed,
        )

    def _res_and_jac(
        self,
        x: torch.Tensor,          # (B, 33)
        prob: dict[str, torch.Tensor],
        target_pos: torch.Tensor, # (B, 2, 3)
        target_rot: torch.Tensor, # (B, 2, 3, 3)
        hand_w: torch.Tensor,     # (B, 2)
        rot_w: float,
        need_jac: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute exact residual r (B, 56) and optional analytical Jacobian J (B, 56, 33)."""
        B = x.shape[0]
        base_pos = x[:, :3]
        base_mat = prob["heading"] @ rot_y_batch(x[:, 3])
        q = x[:, 4:]
        fk = self.fk.forward(base_pos, base_mat, q, need_com=True, need_joints_world=need_jac)

        xpos = fk["xpos"]
        xmat = fk["xmat"]
        fp = xpos[:, self.fk.b_feet, :]     # (B, 2, 3)
        fr = xmat[:, self.fk.b_feet, :, :]  # (B, 2, 3, 3)
        hp_b = xpos[:, self.fk.b_hands, :]  # (B, 2, 3)
        hr = xmat[:, self.fk.b_hands, :, :] # (B, 2, 3, 3)
        tools = hp_b + torch.einsum("bhij,j->bhi", hr, self.tool_offset)  # (B, 2, 3)

        # Residuals (56 dims: 6 foot_p + 6 foot_r + 6 hand_p + 6 hand_r + 2 com + 29 posture + 1 height)
        r_fp = (20.0 * (fp - prob["feet_pos"])).reshape(B, 6)
        phi_f = rotvec_batch(fr @ prob["feet_rot"].transpose(-1, -2))  # (B, 2, 3)
        r_fr = (3.0 * phi_f).reshape(B, 6)
        r_hp = (10.0 * (tools - target_pos) * hand_w.unsqueeze(-1)).reshape(B, 6)
        phi_h = rotvec_batch(hr @ target_rot.transpose(-1, -2))        # (B, 2, 3)
        r_hr = (rot_w * phi_h * hand_w.unsqueeze(-1)).reshape(B, 6)
        r_com = self.com_weight * (fk["com"][:, :2] - prob["com0"])    # (B, 2)
        r_post = 0.008 * (q - prob["q0"])                              # (B, 29)
        r_h = (0.3 * (x[:, 2] - prob["pz_ref"])).unsqueeze(-1)         # (B, 1)

        r = torch.cat([r_fp, r_fr, r_hp, r_hr, r_com, r_post, r_h], dim=-1)  # (B, 56)
        if not need_jac:
            return r, None

        J = torch.zeros((B, 56, 33), dtype=self.dtype, device=self.dev)
        ja = fk["j_anchor"]  # (B, 29, 3)
        ax = fk["j_axis"]    # (B, 29, 3)
        ay = base_mat[:, :, 1]  # (B, 3) world axis of base pitch
        eye3 = torch.eye(3, dtype=self.dtype, device=self.dev).unsqueeze(0).expand(B, 3, 3)

        # Helper: point Jacobian wrt [base_xyz(3), base_pitch(1), joints(29)] for a target point p_t (B, 3)
        # and ancestor mask anc (29,)
        def point_jac(p_t: torch.Tensor, anc: torch.Tensor, w_s: torch.Tensor | float, row0: int):
            # Base xyz
            if isinstance(w_s, float):
                J[:, row0 : row0 + 3, 0:3] = w_s * eye3
                J[:, row0 : row0 + 3, 3] = w_s * torch.linalg.cross(ay, p_t - base_pos, dim=-1)
                cr = torch.linalg.cross(ax, p_t.unsqueeze(1) - ja, dim=-1)  # (B, 29, 3)
                J[:, row0 : row0 + 3, 4:] = (w_s * cr * anc.view(1, 29, 1)).transpose(1, 2)
            else:
                ws = w_s.view(B, 1, 1)
                J[:, row0 : row0 + 3, 0:3] = ws * eye3
                J[:, row0 : row0 + 3, 3] = w_s.view(B, 1) * torch.linalg.cross(ay, p_t - base_pos, dim=-1)
                cr = torch.linalg.cross(ax, p_t.unsqueeze(1) - ja, dim=-1)
                J[:, row0 : row0 + 3, 4:] = (ws * cr * anc.view(1, 29, 1)).transpose(1, 2)

        def rot_jac(phi: torch.Tensor, anc: torch.Tensor, w_s: torch.Tensor | float, row0: int):
            lj = log_jacobian_batch(phi)  # (B, 3, 3)
            if isinstance(w_s, float):
                wlj = w_s * lj
            else:
                wlj = w_s.view(B, 1, 1) * lj
            # Base pitch col 3: wlj @ ay
            J[:, row0 : row0 + 3, 3] = torch.einsum("bij,bj->bi", wlj, ay)
            # Joint cols 4..33: (wlj @ ax^T) * anc
            J[:, row0 : row0 + 3, 4:] = torch.einsum("bij,bkj->bik", wlj, ax) * anc.view(1, 1, 29)

        # Feet pos (0..6) & rot (6..12)
        for fi in range(2):
            point_jac(fp[:, fi], self.foot_anc_m[fi], 20.0, fi * 3)
            rot_jac(phi_f[:, fi], self.foot_anc_m[fi], 3.0, 6 + fi * 3)

        # Hands pos (12..18) & rot (18..24)
        for hi_i in range(2):
            point_jac(tools[:, hi_i], self.hand_anc_m[hi_i], 10.0 * hand_w[:, hi_i], 12 + hi_i * 3)
            rot_jac(phi_h[:, hi_i], self.hand_anc_m[hi_i], rot_w * hand_w[:, hi_i], 18 + hi_i * 3)

        # COM (24..26)
        xipos = fk["xipos"]  # (B, n_bodies, 3)
        com = fk["com"]      # (B, 3)
        cw = self.com_weight
        J[:, 24, 0] = cw
        J[:, 25, 1] = cw
        J[:, 24:26, 3] = cw * torch.linalg.cross(ay, com - base_pos, dim=-1)[:, :2]
        # Subtree CoM weighted sum for each joint j: sum_{n in desc(j)} m_n * (xipos_n - ja_j) / M_total
        # = (desc_mass @ xipos - sub_mass * ja) / M_total
        sub_m = self.desc_mass.sum(dim=1)  # (29,)
        mc_sum = torch.einsum("jn,bni->bji", self.desc_mass, xipos)
        moment_arm = (mc_sum - sub_m.view(1, 29, 1) * ja) / self.total_mass  # (B, 29, 3)
        dcom_dq = torch.linalg.cross(ax, moment_arm, dim=-1)  # (B, 29, 3)
        J[:, 24:26, 4:] = cw * dcom_dq[:, :, :2].transpose(1, 2)

        # Posture (26..55)
        diag_idx = torch.arange(29, device=self.dev)
        J[:, 26 + diag_idx, 4 + diag_idx] = 0.008

        # Height (55)
        J[:, 55, 2] = 0.3

        return r, J

    @torch.inference_mode()
    def solve(
        self,
        prob: dict[str, torch.Tensor],
        target_pos: torch.Tensor,  # (B, 2, 3)
        target_rot: torch.Tensor,  # (B, 2, 3, 3)
        hand_w: torch.Tensor,      # (B, 2)
        *,
        rot_w: float = 0.6,
        iters: int = 35,
        tol: float = 1e-6,
        lam_init: float = 1e-2,
        max_step: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Solve B WholeBodyIK problems simultaneously via Coleman-Li trust-region LM on GPU."""
        B = target_pos.shape[0]
        lo, hi = prob["lo"], prob["hi"]
        x = torch.clamp(prob["seed"], lo, hi)
        lam = torch.full((B,), lam_init, dtype=self.dtype, device=self.dev)
        eye33 = torch.eye(33, dtype=self.dtype, device=self.dev).unsqueeze(0)

        r, J = self._res_and_jac(x, prob, target_pos, target_rot, hand_w, rot_w, need_jac=True)
        cost = 0.5 * (r * r).sum(dim=-1)  # (B,)
        active = torch.ones(B, dtype=torch.bool, device=self.dev)

        for _ in range(iters):
            if not active.any():
                break
            g = torch.einsum("bmi,bm->bi", J, r)  # (B, 33)

            # Coleman-Li affine scaling
            v = torch.where(g < 0.0, hi - x, x - lo)
            v = torch.clamp(v, min=0.0, max=1.0)
            at_bnd = v <= 1e-7
            opt = (g * v).abs().max(dim=-1).values
            active = active & (opt >= tol)
            if not active.any():
                break

            d_scale = torch.where(at_bnd, torch.zeros_like(v), torch.sqrt(v.clamp(min=1e-12)))
            jv = ((v < 1.0) & ~at_bnd).to(self.dtype)

            Js = J * d_scale.unsqueeze(1)
            gs = g * d_scale
            H = torch.einsum("bmi,bmj->bij", Js, Js)
            diag_H = torch.diagonal(H, dim1=-2, dim2=-1)
            cl_curv = g.abs() * jv
            damp = cl_curv + lam.unsqueeze(-1) * torch.clamp(diag_H + cl_curv, min=1e-3) + at_bnd.to(self.dtype)
            A = H + damp.unsqueeze(-1) * eye33

            ds = torch.linalg.solve(A, -gs.unsqueeze(-1)).squeeze(-1)
            dx = d_scale * ds
            # Cap extreme linear step so Newton never overshoots into random branch
            step_inf = dx.abs().max(dim=-1, keepdim=True).values
            dx = torch.where(step_inf > max_step, dx * (max_step / step_inf.clamp(min=1e-9)), dx)

            x_try = torch.clamp(x + dx, lo, hi)
            r_try, _ = self._res_and_jac(x_try, prob, target_pos, target_rot, hand_w, rot_w, need_jac=False)
            cost_try = 0.5 * (r_try * r_try).sum(dim=-1)

            # Predicted quadratic reduction: -g^T s - 0.5 s^T (J^T J) s where s = x_try - x
            s_act = x_try - x
            Js_act = torch.einsum("bmi,bi->bm", J, s_act)
            pred_red = -(g * s_act).sum(dim=-1) - 0.5 * (Js_act * Js_act).sum(dim=-1)
            act_red = cost - cost_try
            rho = act_red / pred_red.clamp(min=1e-12)

            improved = active & (act_red > 0.0)
            if improved.any():
                imp_idx = torch.nonzero(improved, as_tuple=False).squeeze(-1)
                step_norm = s_act[imp_idx].abs().max(dim=-1).values
                x[imp_idx] = x_try[imp_idx]
                cost[imp_idx] = cost_try[imp_idx]
                # Adaptive Marquardt damping based on gain ratio rho
                rho_i = rho[imp_idx]
                lam_new = torch.where(
                    rho_i > 0.75,
                    lam[imp_idx] * 0.25,
                    torch.where(rho_i > 0.25, lam[imp_idx] * 0.5, lam[imp_idx] * 2.0),
                )
                lam[imp_idx] = torch.clamp(lam_new, min=1e-7, max=1e6)
                tiny = (act_red[imp_idx] < tol * (1.0 + cost[imp_idx])) & (step_norm < 1e-4)
                active[imp_idx[tiny]] = False
                still = active[imp_idx]
                if still.any():
                    s_idx = imp_idx[still]
                    sub_prob = {k: v[s_idx] for k, v in prob.items()}
                    r_s, J_s = self._res_and_jac(
                        x[s_idx], sub_prob, target_pos[s_idx], target_rot[s_idx], hand_w[s_idx], rot_w, need_jac=True
                    )
                    r[s_idx] = r_s
                    J[s_idx] = J_s
            rejected = active & ~improved
            if rejected.any():
                lam[rejected] = torch.clamp(lam[rejected] * 4.0, max=1e7)
                active = active & (lam < 1e7)

        prob["seed"] = x.clone()
        base_pos = x[:, :3]
        base_mat = prob["heading"] @ rot_y_batch(x[:, 3])
        base_quat = mat_to_quat_wxyz(base_mat)
        q = x[:, 4:]

        # Final hand errors
        fk_f = self.fk.forward(base_pos, base_mat, q, need_com=False, need_joints_world=False)
        hr = fk_f["xmat"][:, self.fk.b_hands, :, :]
        tools = fk_f["xpos"][:, self.fk.b_hands, :] + torch.einsum("bhij,j->bhi", hr, self.tool_offset)
        hand_err = torch.linalg.norm(tools - target_pos, dim=-1)  # (B, 2)
        return dict(pos=base_pos, quat=base_quat, mat=base_mat, joints=q, hand_err=hand_err)
