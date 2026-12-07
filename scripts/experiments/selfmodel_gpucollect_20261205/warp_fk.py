"""Fused Warp GPU kernels for G1 30-link Forward Kinematics (both ScaleBFM policy FK & keypoint futures FK).

Replaces the 30-step Python PyTorch loops in `BatchedScaleBFM` and `BatchedG1FK.keypoints`
with single-launch GPU kernels running in registers (~0.05 ms for B=8192 x F=5!).
"""
from __future__ import annotations

import numpy as np
import torch
import warp as wp


@wp.func
def _qmul(a: wp.vec4f, b: wp.vec4f) -> wp.vec4f:
    # wxyz convention: (w, x, y, z) stored in vec4f(w, x, y, z)
    return wp.vec4f(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


@wp.func
def _qrot(q: wp.vec4f, v: wp.vec3f) -> wp.vec3f:
    # Rotate vector v by unit quaternion q=(w, x, y, z)
    u = wp.vec3f(q[1], q[2], q[3])
    t = 2.0 * wp.cross(u, v)
    return v + q[0] * t + wp.cross(u, t)


@wp.kernel
def _g1_fk_selected_kernel(
    base_pos: wp.array(dtype=wp.vec3f),      # (M,)
    base_quat: wp.array(dtype=wp.vec4f),     # (M,) wxyz
    q_in: wp.array2d(dtype=wp.float32),      # (M, 29) in caller joint order
    joint_map: wp.array(dtype=wp.int32),     # (N_LINKS,) joint index in q_in (-1 for root/fixed)
    parent_idx: wp.array(dtype=wp.int32),    # (N_LINKS,)
    local_pos: wp.array(dtype=wp.vec3f),     # (N_LINKS,)
    local_quat: wp.array(dtype=wp.vec4f),    # (N_LINKS,) wxyz
    jnt_axis: wp.array(dtype=wp.vec3f),      # (N_LINKS,)
    jnt_q0: wp.array(dtype=wp.float32),      # (N_LINKS,)
    sel_idx: wp.array(dtype=wp.int32),       # (N_SEL,)
    n_links: int,
    n_sel: int,
    out_pos: wp.array2d(dtype=wp.vec3f),     # (M, N_SEL)
    out_quat: wp.array2d(dtype=wp.vec4f),    # (M, N_SEL)
    tmp_pos: wp.array2d(dtype=wp.vec3f),     # (M, N_LINKS) scratch
    tmp_quat: wp.array2d(dtype=wp.vec4f),    # (M, N_LINKS) scratch
):
    tid = wp.tid()
    tmp_pos[tid, 0] = base_pos[tid]
    tmp_quat[tid, 0] = base_quat[tid]
    for j in range(1, n_links):
        pi = parent_idx[j]
        pp = tmp_pos[tid, pi]
        pq = tmp_quat[tid, pi]
        lp = local_pos[j]
        lq = local_quat[j]
        p_j = pp + _qrot(pq, lp)
        q_pre = _qmul(pq, lq)
        ji = joint_map[j]
        if ji >= 0:
            half = 0.5 * (q_in[tid, ji] - jnt_q0[j])
            s = wp.sin(half)
            ax = jnt_axis[j]
            qj = wp.vec4f(wp.cos(half), ax[0] * s, ax[1] * s, ax[2] * s)
            q_j = _qmul(q_pre, qj)
        else:
            q_j = q_pre
        tmp_pos[tid, j] = p_j
        tmp_quat[tid, j] = q_j

    for k in range(n_sel):
        si = sel_idx[k]
        out_pos[tid, k] = tmp_pos[tid, si]
        out_quat[tid, k] = tmp_quat[tid, si]


class WarpG1FK:
    """Single-kernel Warp FK evaluator matching either `BatchedG1FK` or `BatchedScaleBFM`'s internal FK."""

    def __init__(
        self,
        parent_idx: np.ndarray,
        local_pos: np.ndarray,
        local_quat: np.ndarray,
        jnt_axis: np.ndarray,
        jnt_q0: np.ndarray,
        joint_map: np.ndarray,
        sel_idx: np.ndarray,
        max_M: int,
        device: str = "cuda",
    ):
        wp.init()
        self.n_links = int(len(parent_idx))
        self.n_sel = int(len(sel_idx))
        self.dev = torch.device(device if ":" in str(device) or str(device) == "cpu" else f"{device}:{torch.cuda.current_device()}")
        self.wp_dev = wp.device_from_torch(self.dev)

        self.parent_wp = wp.array(parent_idx.astype(np.int32), dtype=wp.int32, device=self.wp_dev)
        self.local_pos_wp = wp.array(local_pos.astype(np.float32), dtype=wp.vec3f, device=self.wp_dev)
        self.local_quat_wp = wp.array(local_quat.astype(np.float32), dtype=wp.vec4f, device=self.wp_dev)
        self.jnt_axis_wp = wp.array(jnt_axis.astype(np.float32), dtype=wp.vec3f, device=self.wp_dev)
        self.jnt_q0_wp = wp.array(jnt_q0.astype(np.float32), dtype=wp.float32, device=self.wp_dev)
        self.joint_map_wp = wp.array(joint_map.astype(np.int32), dtype=wp.int32, device=self.wp_dev)
        self.sel_idx_wp = wp.array(sel_idx.astype(np.int32), dtype=wp.int32, device=self.wp_dev)

        # Preallocated scratch & output buffers (sized for max_M; sliced on smaller M)
        self.max_M = int(max_M)
        self._tmp_pos = torch.empty((self.max_M, self.n_links, 3), dtype=torch.float32, device=self.dev)
        self._tmp_quat = torch.empty((self.max_M, self.n_links, 4), dtype=torch.float32, device=self.dev)
        self._out_pos = torch.empty((self.max_M, self.n_sel, 3), dtype=torch.float32, device=self.dev)
        self._out_quat = torch.empty((self.max_M, self.n_sel, 4), dtype=torch.float32, device=self.dev)
        self._zero_pos = torch.zeros((self.max_M, 3), dtype=torch.float32, device=self.dev)
        self._id_quat = torch.zeros((self.max_M, 4), dtype=torch.float32, device=self.dev)
        self._id_quat[:, 0] = 1.0

    @classmethod
    def from_batched_fk(cls, fk_sim, sel_local_ids: list[int], max_M: int, device: str = "cuda") -> "WarpG1FK":
        """Build from `gpu_kinematics.BatchedG1FK` (skip_fixed=True, expects q_mj in MuJoCo order)."""
        assert not fk_sim.has_jnt_pos, "WarpG1FK assumes jnt_pos == 0 (true for all G1 XMLs)"
        n = fk_sim.n_bodies
        parent = np.array(fk_sim.parent_local, dtype=np.int32)
        lpos = fk_sim.local_pos.cpu().numpy()
        # Convert local_mat -> local_quat (wxyz)
        import gpu_kinematics as GK
        lquat = GK.mat_to_quat_wxyz(fk_sim.local_mat).cpu().numpy()
        jaxis = fk_sim.jnt_axis.cpu().numpy()
        jq0 = fk_sim.jnt_q0.cpu().numpy()
        jmap = np.array(fk_sim.joint_idx, dtype=np.int32)
        sel = np.array(sel_local_ids, dtype=np.int32)
        return cls(parent, lpos, lquat, jaxis, jq0, jmap, sel, max_M, device=device)

    @classmethod
    def from_scalebfm_wrapper(cls, w, max_M: int, device: str = "cuda") -> "WarpG1FK":
        """Build matching `HumanoidTransformerPolicyWrapperWithMode` internal FK (expects q in ScaleBFM order)."""
        n = len(w.parent_indices)
        parent = w.parent_indices.detach().cpu().numpy().astype(np.int32)
        lpos = np.zeros((n, 3), dtype=np.float32)
        lpos[1:] = w.local_translation.cpu().numpy()
        lquat = np.zeros((n, 4), dtype=np.float32)
        lquat[0, 0] = 1.0
        lquat[1:] = w.local_rotation.cpu().numpy()
        jaxis = np.zeros((n, 3), dtype=np.float32)
        jaxis[1:] = w.joint_axis.cpu().numpy()
        jq0 = np.zeros(n, dtype=np.float32)
        jmap = np.full(n, -1, dtype=np.int32)
        jmap[1:] = w.lab_to_xml_joint_indices.cpu().numpy()
        sel = w.selected_link_indices.cpu().numpy().astype(np.int32)
        return cls(parent, lpos, lquat, jaxis, jq0, jmap, sel, max_M, device=device)

    def forward(
        self,
        q_in: torch.Tensor,                      # (..., 29)
        base_pos: torch.Tensor | None = None,    # (..., 3) or None -> zeros
        base_quat: torch.Tensor | None = None,   # (..., 4) or None -> identity
        clone_out: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lead = q_in.shape[:-1]
        M = int(np.prod(lead))
        assert M <= self.max_M, f"M={M} > max_M={self.max_M}"
        q_flat = q_in.reshape(M, 29).contiguous()
        bp_flat = self._zero_pos[:M] if base_pos is None else base_pos.reshape(M, 3).contiguous()
        bq_flat = self._id_quat[:M] if base_quat is None else base_quat.reshape(M, 4).contiguous()

        out_p = self._out_pos[:M]
        out_q = self._out_quat[:M]
        wp.launch(
            _g1_fk_selected_kernel,
            dim=M,
            inputs=[
                wp.from_torch(bp_flat, dtype=wp.vec3f),
                wp.from_torch(bq_flat, dtype=wp.vec4f),
                wp.from_torch(q_flat, dtype=wp.float32),
                self.joint_map_wp,
                self.parent_wp,
                self.local_pos_wp,
                self.local_quat_wp,
                self.jnt_axis_wp,
                self.jnt_q0_wp,
                self.sel_idx_wp,
                self.n_links,
                self.n_sel,
            ],
            outputs=[
                wp.from_torch(out_p, dtype=wp.vec3f),
                wp.from_torch(out_q, dtype=wp.vec4f),
                wp.from_torch(self._tmp_pos[:M], dtype=wp.vec3f),
                wp.from_torch(self._tmp_quat[:M], dtype=wp.vec4f),
            ],
            device=self.wp_dev,
        )
        res_p = out_p.reshape(*lead, self.n_sel, 3)
        res_q = out_q.reshape(*lead, self.n_sel, 4)
        if clone_out:
            return res_p.clone(), res_q.clone()
        return res_p, res_q
