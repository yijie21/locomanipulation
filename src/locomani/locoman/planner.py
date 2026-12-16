"""SONIC v1.1 planner + encoder: kinematic plans at 50 Hz and the 64-D motion tokens that encode them.

Port of the legacy `Sonic11PlannerEncoder` / `PlannedMotion11` (`code/locoman_sonic_env.py` on branch `locoman`).
The default numerical behaviour is kept bit-identical, including the planner context whose root orientation is the
identity quaternion regardless of the robot's heading (the env's reset settle depends on it). Additions:
`PlannedMotion.from_mujoco`, `PlannerEncoder.set_plan` and the side-effect-free `encode_window` / `encoder_obs`.

Encoder observation (1751 values, SONIC v1.1 G1 mode 0): mode id (4, zero), 10 future frames at stride 5 of joint
positions and velocities (IsaacLab order), their heading-relative anchor orientation (6D) and the current one, the
lower-body subsets of the same frames, then at offset 1631 the 10 frames at stride 1 of anchor orientation and wrist
joints. Fields the G1 mode does not use stay zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from locomani.locoman import g1
from locomani.locoman.g1 import (
    LEFT_ARM_7_ISAAC_IDX,
    LOWER_BODY_ISAAC_IDX,
    RIGHT_ARM_7_ISAAC_IDX,
    UPPER_17_ISAAC_IDX,
    WRIST_ISAAC_IDX,
    calc_heading_quat,
    quat_conj,
    quat_mul,
    quat_slerp,
    quat_to_6d_rowwise,
)

FPS = 50.0
ENCODER_OBS_DIM = 1751
TOKEN_DIM = 64


@dataclass
class PlannedMotion:
    pos: np.ndarray  # (T, 3) root position (planner frame)
    quat_world: np.ndarray  # (T, 4) root orientation, wxyz, world heading
    q_isaac: np.ndarray  # (T, 29) joint positions, IsaacLab order
    dq_isaac: np.ndarray  # (T, 29) joint velocities, IsaacLab order
    final_q_mujoco: np.ndarray  # (29,) last frame, MuJoCo order
    target_root_z: float

    @property
    def num_frames(self) -> int:
        return int(self.q_isaac.shape[0])

    @classmethod
    def from_mujoco(
        cls,
        pos: np.ndarray,
        quat_world: np.ndarray,
        q_mj: np.ndarray,
        fps: float = 50,
        *,
        mujoco_to_isaaclab: np.ndarray | None = None,
    ) -> PlannedMotion:
        """A plan from a root trajectory and MuJoCo-order joint angles sampled at `fps`.

        Frames are resampled to 50 Hz when `fps` differs (linear for positions and joints, slerp for the root, the
        same interpolation `plan_locomotion` applies to the 30 Hz planner output). Velocities are forward
        differences at 50 Hz with the last frame repeating the one before (as in `plan_locomotion`).
        """
        perm = g1.MUJOCO_TO_ISAACLAB if mujoco_to_isaaclab is None else np.asarray(mujoco_to_isaaclab)
        pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        quat = np.asarray(quat_world, dtype=np.float64).reshape(-1, 4)
        q = np.asarray(q_mj, dtype=np.float64).reshape(-1, 29)
        n = q.shape[0]
        if pos.shape[0] != n or quat.shape[0] != n or n < 1:
            raise ValueError(f"from_mujoco: pos {pos.shape}, quat {quat.shape} and q {q.shape} need equal T >= 1")
        if fps <= 0:
            raise ValueError(f"from_mujoco: fps={fps}")
        if float(fps) != FPS and n > 1:
            t50 = max(2, int(np.floor(((n - 1) / float(fps)) * FPS)) + 1)
            pos_r = np.zeros((t50, 3))
            quat_r = np.zeros((t50, 4))
            q_r = np.zeros((t50, 29))
            for f50 in range(t50):
                src = min((f50 / FPS) * float(fps), n - 1.0)
                f0 = int(np.floor(src))
                f1 = min(f0 + 1, n - 1)
                w1 = src - f0
                w0 = 1.0 - w1
                pos_r[f50] = w0 * pos[f0] + w1 * pos[f1]
                quat_r[f50] = quat_slerp(quat[f0], quat[f1], w1)
                q_r[f50] = w0 * q[f0] + w1 * q[f1]
            pos, quat, q = pos_r, quat_r, q_r
        q_isaac = q[:, perm]
        dq_isaac = np.zeros_like(q_isaac)
        if q_isaac.shape[0] > 1:
            dq_isaac[:-1] = (q_isaac[1:] - q_isaac[:-1]) * FPS
            dq_isaac[-1] = dq_isaac[-2]
        return cls(
            pos=pos,
            quat_world=quat,
            q_isaac=q_isaac,
            dq_isaac=dq_isaac,
            final_q_mujoco=q[-1].copy(),
            target_root_z=float(pos[-1, 2]),
        )


def encoder_obs(plan: PlannedMotion, cursor: int, base_quat: np.ndarray) -> np.ndarray:
    """The 1751-D encoder observation for frame `cursor` of `plan` seen from `base_quat` (pure; float32)."""
    T = plan.num_frames
    c = min(int(cursor), T - 1)
    idx5 = [min(c + k * 5, T - 1) for k in range(10)]
    idx1 = [min(c + k, T - 1) for k in range(10)]

    obs = np.zeros(ENCODER_OBS_DIM, dtype=np.float32)
    obs[0:4] = 0.0  # mode_id = 0 ("g1")
    obs[4:294] = plan.q_isaac[idx5].reshape(-1)
    obs[294:584] = plan.dq_isaac[idx5].reshape(-1)

    # Heading-normalized anchor orientation (SONIC v1.1 spec)
    q_head_inv = quat_conj(calc_heading_quat(base_quat))
    rel_5 = quat_mul(np.broadcast_to(q_head_inv, (10, 4)), plan.quat_world[idx5])
    obs[584:644] = quat_to_6d_rowwise(rel_5).reshape(-1)
    rel_c = quat_mul(q_head_inv, plan.quat_world[c])
    obs[644:650] = quat_to_6d_rowwise(rel_c)

    obs[650:770] = plan.q_isaac[idx5][:, LOWER_BODY_ISAAC_IDX].reshape(-1)
    obs[770:890] = plan.dq_isaac[idx5][:, LOWER_BODY_ISAAC_IDX].reshape(-1)

    rel_1 = quat_mul(np.broadcast_to(q_head_inv, (10, 4)), plan.quat_world[idx1])
    obs[1631:1691] = quat_to_6d_rowwise(rel_1).reshape(-1)
    obs[1691:1751] = plan.q_isaac[idx1][:, WRIST_ISAAC_IDX].reshape(-1)
    return obs


def _session(path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


class PlannerEncoder:
    """planner_sonic.onnx (kinematic plans) + sonic_v1_1/model_encoder.onnx (64-D tokens), CPU, one plan active.

    `cfg` is a `LocomanConfig` (`planner_onnx`, `sonic_dir`, `onnx_threads`, and the hpp for default angles and the
    joint permutation).
    """

    def __init__(self, cfg, *, parameters: dict | None = None) -> None:
        params = parameters if parameters is not None else g1.load_parameters(cfg)
        self.default_angles = np.asarray(params["default_angles"], dtype=np.float64).copy()
        self.mujoco_to_isaaclab = np.asarray(params["mujoco_to_isaaclab"], dtype=np.int64).copy()
        self._planner = _session(cfg.path("planner_onnx"), cfg.onnx_threads)
        self._encoder = _session(cfg.sonic_file("model_encoder.onnx"), cfg.onnx_threads)
        self._active_plan: PlannedMotion | None = None
        self._cursor: int = 0

    @property
    def active_plan(self) -> PlannedMotion | None:
        return self._active_plan

    @property
    def cursor(self) -> int:
        return self._cursor

    def set_plan(self, plan: PlannedMotion, cursor: int = 0) -> None:
        if plan.num_frames < 1:
            raise ValueError("set_plan: empty plan")
        self._active_plan = plan
        self._cursor = int(cursor)

    def make_static_stand_plan(
        self,
        *,
        init_base_quat: np.ndarray,
        target_body_q_mujoco: np.ndarray | None = None,
        current_body_q_mujoco: np.ndarray | None = None,
        root_z: float = g1.STANDING_Z,
        duration_s: float = 1.2,
        blend_s: float = 0.30,
    ) -> PlannedMotion:
        T = max(12, int(round(duration_s * 50.0)))
        q_dst = np.asarray(
            target_body_q_mujoco if target_body_q_mujoco is not None else self.default_angles, dtype=np.float64
        ).copy()
        q_src = np.asarray(
            current_body_q_mujoco if current_body_q_mujoco is not None else q_dst, dtype=np.float64
        ).copy()
        heading_q = calc_heading_quat(init_base_quat)
        blend_steps = max(1, int(round(blend_s * 50.0)))

        pos = np.zeros((T, 3), dtype=np.float64)
        pos[:, 2] = root_z
        quat_world = np.tile(heading_q[None, :], (T, 1))
        q_mj = np.zeros((T, 29), dtype=np.float64)
        for f in range(T):
            alpha = min(1.0, f / blend_steps)
            w = 0.5 * (1.0 - np.cos(np.pi * alpha))
            q_mj[f] = (1.0 - w) * q_src + w * q_dst

        q_isaac = q_mj[:, self.mujoco_to_isaaclab]
        dq_isaac = np.zeros_like(q_isaac)
        dq_isaac[:-1] = (q_isaac[1:] - q_isaac[:-1]) * 50.0
        plan = PlannedMotion(
            pos=pos,
            quat_world=quat_world,
            q_isaac=q_isaac,
            dq_isaac=dq_isaac,
            final_q_mujoco=q_dst,
            target_root_z=root_z,
        )
        self._active_plan = plan
        self._cursor = 0
        return plan

    def plan_locomotion(
        self,
        *,
        base_quat: np.ndarray,
        body_q_mujoco: np.ndarray,
        current_pelvis_z: float = g1.STANDING_Z,
        mode: int = 1,  # SLOW_WALK
        target_vel: float = 0.34,
        move_dir_local: tuple[float, float, float] = (1.0, 0.0, 0.0),
        face_yaw_delta_rad: float = 0.0,
        preserve_squat_z: bool = True,
        hold_upper_body: bool = True,
        hold_left_arm: bool = False,
        hold_right_arm: bool = False,
        seed: int = 1234,
        context: np.ndarray | None = None,
    ) -> PlannedMotion:
        """A kinematic plan from the current pose (MuJoCo-order joints) and a locomotion command.

        `context` (optional, (4, 36): root xyz, root wxyz, 29 MuJoCo-order joints per frame, frames 1/30 s apart)
        replaces the legacy context of 4 identical frames with the identity root quaternion. The output's root
        orientation is re-aligned on `base_quat`'s heading at its first frame either way, so pass the quaternion of
        the context's first frame and express the context in that frame's heading. Omitted, the result is the legacy
        one bit for bit (the env's reset settle depends on it).
        """
        q_mj = np.asarray(body_q_mujoco, dtype=np.float32).reshape(29)
        h_target = float(np.clip(current_pelvis_z, 0.52, 0.79)) if preserve_squat_z else -1.0
        h0 = g1.STANDING_Z if h_target <= 0 else h_target

        if context is None:
            # Planner context: 4 identical frames at height h0 with the IDENTITY root quaternion (legacy behaviour).
            ctx = np.zeros((1, 4, 36), dtype=np.float32)
            for n in range(4):
                ctx[0, n, 2] = h0
                ctx[0, n, 3] = 1.0
                ctx[0, n, 7:36] = q_mj
        else:
            ctx = np.asarray(context, dtype=np.float32).reshape(1, 4, 36)

        mv = np.asarray(move_dir_local, dtype=np.float32).reshape(3)
        if np.linalg.norm(mv) > 1e-6:
            mv = mv / float(np.linalg.norm(mv))
        fc = np.array([np.cos(face_yaw_delta_rad), np.sin(face_yaw_delta_rad), 0.0], dtype=np.float32)

        feeds = {
            "context_mujoco_qpos": ctx,
            "target_vel": np.array([float(target_vel)], dtype=np.float32),
            "mode": np.array([int(mode)], dtype=np.int64),
            "movement_direction": mv[None, :],
            "facing_direction": fc[None, :],
            "random_seed": np.array([int(seed)], dtype=np.int64),
            "height": np.array([float(h_target)], dtype=np.float32),
            "has_specific_target": np.array([[0]], dtype=np.int64),
            "specific_target_positions": np.zeros((1, 4, 3), dtype=np.float32),
            "specific_target_headings": np.zeros((1, 4), dtype=np.float32),
            "allowed_pred_num_tokens": np.array([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]], dtype=np.int64),
        }
        qpos_30_out, n_frames_out = self._planner.run(None, feeds)
        t30 = min(max(int(n_frames_out[0]), 2), 64)
        seq30 = np.asarray(qpos_30_out[0, :t30, :], dtype=np.float64)

        t50 = max(2, int(np.floor((t30 / 30.0) * 50.0)))
        pos = np.zeros((t50, 3), dtype=np.float64)
        quat_local = np.zeros((t50, 4), dtype=np.float64)
        q_mj_seq = np.zeros((t50, 29), dtype=np.float64)

        for f50 in range(t50):
            f30 = (f50 / 50.0) * 30.0
            f0 = int(np.floor(f30))
            f1 = min(f0 + 1, t30 - 1)
            w1 = f30 - f0
            w0 = 1.0 - w1
            pos[f50] = w0 * seq30[f0, 0:3] + w1 * seq30[f1, 0:3]
            quat_local[f50] = quat_slerp(seq30[f0, 3:7], seq30[f1, 3:7], w1)
            q_mj_seq[f50] = w0 * seq30[f0, 7:36] + w1 * seq30[f1, 7:36]

        q_isaac = q_mj_seq[:, self.mujoco_to_isaaclab]
        cur_isaac = np.asarray(body_q_mujoco, dtype=np.float64)[self.mujoco_to_isaaclab]
        final_q_mj = q_mj_seq[-1].copy()

        if hold_upper_body:
            q_isaac[:, UPPER_17_ISAAC_IDX] = cur_isaac[None, UPPER_17_ISAAC_IDX]
            final_q_mj[12:29] = np.asarray(body_q_mujoco, dtype=np.float64)[12:29]
        else:
            if hold_left_arm:
                q_isaac[:, LEFT_ARM_7_ISAAC_IDX] = cur_isaac[None, LEFT_ARM_7_ISAAC_IDX]
                final_q_mj[15:22] = np.asarray(body_q_mujoco, dtype=np.float64)[15:22]
            if hold_right_arm:
                q_isaac[:, RIGHT_ARM_7_ISAAC_IDX] = cur_isaac[None, RIGHT_ARM_7_ISAAC_IDX]
                final_q_mj[22:29] = np.asarray(body_q_mujoco, dtype=np.float64)[22:29]

        dq_isaac = np.zeros_like(q_isaac)
        dq_isaac[:-1] = (q_isaac[1:] - q_isaac[:-1]) * 50.0
        dq_isaac[-1] = dq_isaac[-2]

        init_heading = calc_heading_quat(base_quat)
        ref0_heading_inv = quat_conj(calc_heading_quat(quat_local[0]))
        apply_delta = quat_mul(init_heading, ref0_heading_inv)
        quat_world = quat_mul(np.broadcast_to(apply_delta, (t50, 4)), quat_local)

        plan = PlannedMotion(
            pos=pos,
            quat_world=quat_world,
            q_isaac=q_isaac,
            dq_isaac=dq_isaac,
            final_q_mujoco=final_q_mj,
            target_root_z=h0,
        )
        self._active_plan = plan
        self._cursor = 0
        return plan

    def encode_window(self, plan: PlannedMotion, cursor: int, base_quat: np.ndarray) -> np.ndarray:
        """The 64-D token for frame `cursor` of `plan` (no change to the active plan or cursor)."""
        obs = encoder_obs(plan, cursor, base_quat)
        token = self._encoder.run(None, {"obs_dict": obs[None, :]})[0][0]
        return np.asarray(token, dtype=np.float32)

    def encode_step(self, current_base_quat: np.ndarray, advance: bool = True) -> np.ndarray:
        """Encode the active plan's current frame into a 64-D SONIC v1.1 token, then advance the cursor."""
        if self._active_plan is None:
            raise RuntimeError("encode_step: no active plan (plan_locomotion, make_static_stand_plan or set_plan)")
        token = self.encode_window(self._active_plan, self._cursor, current_base_quat)
        if advance:
            self._cursor += 1
        return token
