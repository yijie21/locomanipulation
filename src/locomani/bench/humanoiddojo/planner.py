"""SONIC kinematic motion planner + HumanoidDojo native 1762-D encoder wrapper.

Uses `planner_sonic.onnx` to synthesize 30 Hz kinematic walking/standing plans, resamples to 50 Hz
(`PlannedMotion`), and encodes 10-frame lookahead windows through HumanoidDojo-Main's OWN
`SonicMotionEncoder` (`model_encoder.onnx`) so tokens lie in the exact 64D space of `pi05`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from locomani.bench.humanoiddojo.math_utils import quat_conj, quat_mul, quat_normalize, quat_slerp, rot_z, yaw_of

FPS = 50.0
STANDING_Z = 0.78
MODE_IDLE = 0
MODE_SLOW_WALK = 1
MODE_SQUAT = 4
MODE_OBJECT_CARRYING = 21


def heading_quat(q: np.ndarray) -> np.ndarray:
    half = 0.5 * yaw_of(q)
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


@dataclass
class PlannedMotion:
    """50 Hz whole-body kinematic reference trajectory in MuJoCo 29-joint order."""

    pos: np.ndarray            # (T, 3) root xyz
    quat_world: np.ndarray     # (T, 4) root wxyz world heading
    q_mj: np.ndarray           # (T, 29) body joint positions (MuJoCo 29-joint order)
    dq_mj: np.ndarray          # (T, 29) body joint velocities
    target_root_z: float = STANDING_Z

    @property
    def num_frames(self) -> int:
        return int(self.q_mj.shape[0])

    @classmethod
    def from_mujoco(cls, pos: np.ndarray, quat_world: np.ndarray, q_mj: np.ndarray, fps: float = FPS) -> PlannedMotion:
        pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        quat = np.asarray(quat_world, dtype=np.float64).reshape(-1, 4)
        q = np.asarray(q_mj, dtype=np.float64).reshape(-1, 29)
        n = q.shape[0]
        if pos.shape[0] != n or quat.shape[0] != n or n < 1:
            raise ValueError(f"Expected equal length T>=1, got pos={pos.shape} quat={quat.shape} q={q.shape}")
        if float(fps) != FPS and n > 1:
            t50 = max(2, int(np.floor(((n - 1) / float(fps)) * FPS)) + 1)
            pos_r, quat_r, q_r = np.zeros((t50, 3)), np.zeros((t50, 4)), np.zeros((t50, 29))
            for f50 in range(t50):
                src = min((f50 / FPS) * float(fps), n - 1.0)
                f0, f1 = int(np.floor(src)), min(int(np.floor(src)) + 1, n - 1)
                w1 = src - f0
                pos_r[f50] = (1.0 - w1) * pos[f0] + w1 * pos[f1]
                quat_r[f50] = quat_slerp(quat[f0], quat[f1], w1)
                q_r[f50] = (1.0 - w1) * q[f0] + w1 * q[f1]
            pos, quat, q = pos_r, quat_r, q_r
        dq = np.zeros_like(q)
        if q.shape[0] > 1:
            dq[:-1] = (q[1:] - q[:-1]) * FPS
            dq[-1] = dq[-2]
        return cls(pos=pos, quat_world=quat, q_mj=q, dq_mj=dq, target_root_z=float(pos[-1, 2]))


def _resample_30_to_50(seq30: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t30 = seq30.shape[0]
    t50 = max(2, int(np.floor((t30 / 30.0) * FPS)))
    pos = np.zeros((t50, 3), dtype=np.float64)
    quat_local = np.zeros((t50, 4), dtype=np.float64)
    q_mj = np.zeros((t50, 29), dtype=np.float64)
    for f50 in range(t50):
        f30 = min((f50 / FPS) * 30.0, t30 - 1.0)
        f0, f1 = int(np.floor(f30)), min(int(np.floor(f30)) + 1, t30 - 1)
        w1 = f30 - f0
        pos[f50] = (1.0 - w1) * seq30[f0, 0:3] + w1 * seq30[f1, 0:3]
        quat_local[f50] = quat_slerp(seq30[f0, 3:7], seq30[f1, 3:7], w1)
        q_mj[f50] = (1.0 - w1) * seq30[f0, 7:36] + w1 * seq30[f1, 7:36]
    return pos, quat_local, q_mj


class SonicPlannerEncoder:
    """Combines `planner_sonic.onnx` (kinematic plans) with HumanoidDojo's native `SonicMotionEncoder`."""

    def __init__(self, planner_onnx: str | Path | None, encoder: Any, *, onnx_threads: int = 2):
        self.encoder = encoder
        self._planner = None
        if planner_onnx is not None and Path(planner_onnx).is_file():
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(onnx_threads)
            opts.inter_op_num_threads = 1
            self._planner = ort.InferenceSession(str(planner_onnx), sess_options=opts, providers=["CPUExecutionProvider"])

    def make_hold_plan(
        self,
        *,
        base_quat: np.ndarray,
        q_src_mj: np.ndarray,
        q_dst_mj: np.ndarray,
        root_z: float = STANDING_Z,
        duration_s: float = 0.6,
        blend_s: float = 0.25,
    ) -> PlannedMotion:
        t_steps = max(12, int(round(duration_s * FPS)))
        blend = max(1, int(round(blend_s * FPS)))
        q_src = np.asarray(q_src_mj, dtype=np.float64).reshape(29)
        q_dst = np.asarray(q_dst_mj, dtype=np.float64).reshape(29)
        hq = heading_quat(base_quat)
        pos = np.zeros((t_steps, 3), dtype=np.float64)
        pos[:, 2] = float(root_z)
        quats = np.tile(hq[None, :], (t_steps, 1))
        q_seq = np.zeros((t_steps, 29), dtype=np.float64)
        for i in range(t_steps):
            w = 0.5 * (1.0 - np.cos(np.pi * min(1.0, i / blend)))
            q_seq[i] = (1.0 - w) * q_src + w * q_dst
        return PlannedMotion.from_mujoco(pos, quats, q_seq, fps=FPS)

    def extract_context(self, plan: PlannedMotion, cursor: int) -> np.ndarray:
        """Sample a zero-yaw, zero-XY normalized 4-frame 30 Hz context from `plan` at `cursor`."""
        n = plan.num_frames
        c0 = min(max(int(cursor), 0), n - 1)
        p0 = plan.pos[c0].copy()
        yaw0 = yaw_of(plan.quat_world[c0])
        r_inv = rot_z(-yaw0)
        q_inv = quat_conj(heading_quat(plan.quat_world[c0]))
        ctx = np.zeros((1, 4, 36), dtype=np.float32)
        for k in range(4):
            f50 = min(c0 + k * (FPS / 30.0), n - 1.0)
            f0, f1 = int(np.floor(f50)), min(int(np.floor(f50)) + 1, n - 1)
            w1 = f50 - f0
            pk = (1.0 - w1) * plan.pos[f0] + w1 * plan.pos[f1]
            dp = r_inv @ np.array([pk[0] - p0[0], pk[1] - p0[1], 0.0], dtype=np.float64)
            qk = quat_normalize(quat_mul(q_inv, quat_slerp(plan.quat_world[f0], plan.quat_world[f1], w1)))
            jq = (1.0 - w1) * plan.q_mj[f0] + w1 * plan.q_mj[f1]
            ctx[0, k, 0:2] = dp[:2]
            ctx[0, k, 2] = pk[2]
            ctx[0, k, 3:7] = qk
            ctx[0, k, 7:36] = jq
        return ctx

    def plan_locomotion(
        self,
        *,
        base_quat: np.ndarray,
        body_q_mj: np.ndarray,
        pelvis_z: float = STANDING_Z,
        mode: int = MODE_SLOW_WALK,
        target_vel: float = 0.32,
        move_dir_local: tuple[float, float, float] = (1.0, 0.0, 0.0),
        face_yaw_delta_rad: float = 0.0,
        hold_upper_body: bool = True,
        seed: int = 1234,
        context: np.ndarray | None = None,
    ) -> PlannedMotion:
        q_mj = np.asarray(body_q_mj, dtype=np.float32).reshape(29)
        if self._planner is None:
            return self.make_hold_plan(base_quat=base_quat, q_src_mj=q_mj, q_dst_mj=q_mj, root_z=pelvis_z)
        h_target = float(np.clip(pelvis_z, 0.52, 0.79))
        if context is None:
            ctx = np.zeros((1, 4, 36), dtype=np.float32)
            ctx[0, :, 2] = h_target
            ctx[0, :, 3] = 1.0
            ctx[0, :, 7:36] = q_mj
        else:
            ctx = np.asarray(context, dtype=np.float32).reshape(1, 4, 36)
        mv = np.asarray(move_dir_local, dtype=np.float32).reshape(3)
        if float(np.linalg.norm(mv)) > 1e-6:
            mv = mv / float(np.linalg.norm(mv))
        fc = np.array([np.cos(face_yaw_delta_rad), np.sin(face_yaw_delta_rad), 0.0], dtype=np.float32)
        feeds = {
            "context_mujoco_qpos": ctx,
            "target_vel": np.array([float(target_vel)], dtype=np.float32),
            "mode": np.array([int(mode)], dtype=np.int64),
            "movement_direction": mv[None, :],
            "facing_direction": fc[None, :],
            "random_seed": np.array([int(seed)], dtype=np.int64),
            "height": np.array([h_target], dtype=np.float32),
            "has_specific_target": np.array([[0]], dtype=np.int64),
            "specific_target_positions": np.zeros((1, 4, 3), dtype=np.float32),
            "specific_target_headings": np.zeros((1, 4), dtype=np.float32),
            "allowed_pred_num_tokens": np.array([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.int64),
        }
        qpos_30, n_out = self._planner.run(None, feeds)
        t30 = min(max(int(n_out[0]), 2), 64)
        pos, quat_local, q_seq = _resample_30_to_50(np.asarray(qpos_30[0, :t30, :], dtype=np.float64))
        if hold_upper_body:
            q_seq[:, 12:29] = q_mj[12:29]
        align = quat_mul(heading_quat(base_quat), quat_conj(heading_quat(quat_local[0])))
        quat_world = np.array([quat_normalize(quat_mul(align, ql)) for ql in quat_local], dtype=np.float64)
        return PlannedMotion.from_mujoco(pos, quat_world, q_seq, fps=FPS)

    def encode_frame(self, plan: PlannedMotion, cursor: int, base_quat: np.ndarray, *, playing: bool = True) -> np.ndarray:
        """Encode one 50 Hz tick of `plan` into a 64D SONIC token via HumanoidDojo's native encoder."""
        t_len = plan.num_frames
        c = min(max(int(cursor), 0), t_len - 1)
        idx = [min(c + k * 5, t_len - 1) for k in range(10)]
        token64, _ = self.encoder.encode_g1(
            plan.q_mj[idx],
            plan.dq_mj[idx],
            plan.quat_world[idx],
            quat_normalize(base_quat),
            joint_order="mujoco",
            playing=playing,
        )
        return np.asarray(token64, dtype=np.float32)

    def encode_window(self, plan: PlannedMotion, start_cursor: int, length: int, base_quat: np.ndarray) -> np.ndarray:
        """Side-effect-free encoding of `length` future ticks of `plan` -> (length, 64) float32."""
        return np.stack(
            [self.encode_frame(plan, start_cursor + i, base_quat, playing=True) for i in range(length)],
            axis=0,
        )
