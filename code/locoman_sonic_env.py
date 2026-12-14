"""LocoMan Pure-MuJoCo 50 Hz SONIC v1.1 Closed-Loop Environment & Squat-Aware Planner-Encoder.

Provides:
  1. Sonic11PlannerEncoder: Pure-Python planner_sonic.onnx + sonic_v1_1/model_encoder.onnx (1751-D)
     supporting both upright CoM stabilization (dynamic balance cliff) and squat-height + 17-DoF
     upper-body manifold-preserving micro-stepping (stance-manipulation kinematic deadlock).
  2. LocoManSonicEnv: Closed-loop 2000 Hz MuJoCo / 50 Hz SONIC v1.1 simulator matching LocoMan's
     exact camera intrinsics/extrinsics, 43-joint permutation, snapshot/restore, zero-oracle 50 Hz
     viability telemetry, and dual-view HUD video rendering.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np
import onnxruntime as ort

from humano.wbc.base import MotorCommand, RobotState
from humano.wbc.sonic.controller import SonicController
from humano.wbc.sonic.policy_parameters import (
    default_angles,
    g1_action_scale,
    kds,
    kps,
    mujoco_to_isaaclab,
)

effort_limit = 4.0 * g1_action_scale * kps

LOCOMAN_REPO = Path("/ml-platform-auto-created-required-2111674479-cn-shanghai/yijie/datasets/LocoMan/LocoMan_full")
HUMANO_REPO = Path("/wuji-vefps-D/wuji-il/yijie/code/HUMANO")

# Body 29 actuators in scene_43dof.xml: [0..21] (legs 12 + waist 3 + left_arm 7) and [29..35] (right_arm 7)
BODY29_ACT_IDX = np.array(list(range(0, 22)) + list(range(29, 36)), dtype=np.int64)
BODY29_QPOS_IDX = 7 + BODY29_ACT_IDX
BODY29_QVEL_IDX = 6 + BODY29_ACT_IDX

# Hand 7 actuators in scene_43dof.xml: [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1]
LH_ACT_IDX = np.arange(22, 29, dtype=np.int64)
RH_ACT_IDX = np.arange(36, 43, dtype=np.int64)
LH_QPOS_IDX = 7 + LH_ACT_IDX
RH_QPOS_IDX = 7 + RH_ACT_IDX
LH_QVEL_IDX = 6 + LH_ACT_IDX
RH_QVEL_IDX = 6 + RH_ACT_IDX

# Permutation from MuJoCo hand order [thumb_0..2, middle_0..1, index_0..1]
# to LocoMan info.json state order [index_0..1, middle_0..1, thumb_0..2]
HAND_MJ_TO_STATE = np.array([5, 6, 3, 4, 0, 1, 2], dtype=np.int64)

# Closed dex3 finger targets in MuJoCo order [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1]
LH_CLOSED_MJ = np.array([0.0, 0.48, 1.45, -1.50, -1.70, -1.50, -1.70], dtype=np.float64)
RH_CLOSED_MJ = np.array([0.0, -0.48, -1.45, 1.50, 1.70, 1.50, 1.70], dtype=np.float64)
HAND_KP = 1.5
HAND_KD = 0.10

# Exact camera intrinsics/extrinsics from LocoMan meta/cameras.json (width=672, height=376, fy=267.0)
CAM_WIDTH = 672
CAM_HEIGHT = 376
CAM_FOVY_DEG = float(2.0 * np.rad2deg(np.arctan((CAM_HEIGHT / 2.0) / 267.0)))
CAM_POS_TORSO = np.array([0.06, 0.06, 0.45], dtype=np.float64)
CAM_QUAT_BY_PITCH = {
    30: np.array([0.6126162114378992, 0.353412590552683, -0.3536941345835999, -0.6121285628717835]),
    40: np.array([0.6411114968046109, 0.29871722939330486, -0.29895520069120396, -0.6406011657093835]),
    50: np.array([0.6647275365669335, 0.24174844974784904, -0.2419410372074624, -0.6641984068703757]),
}

TASK_SPECS = {
    "Bimanual-Coordination/task6": {
        "prompt": "Pick up the box from the floor, then put it on the table.",
        "pitch_deg": 40,
        "max_steps_50hz": 850,  # 17.0s (demos are ~11s)
    },
    "Whole-Body-Coordination/task2": {
        "prompt": "Pick up the hourglass from the workbench, then put it in the bottom drawer.",
        "pitch_deg": 50,
        "max_steps_50hz": 900,  # 18.0s (demos are ~13s)
    },
}

# IsaacLab joint subsets for Sonic11PlannerEncoder
LOWER_BODY_ISAAC_IDX = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18], dtype=np.int64)
WRIST_ISAAC_IDX = np.array([23, 24, 25, 26, 27, 28], dtype=np.int64)
ARM_14_ISAAC_IDX = np.array([11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28], dtype=np.int64)
LEFT_ARM_7_ISAAC_IDX = np.array([11, 15, 19, 21, 23, 25, 27], dtype=np.int64)
RIGHT_ARM_7_ISAAC_IDX = np.array([12, 16, 20, 22, 24, 26, 28], dtype=np.int64)
UPPER_17_ISAAC_IDX = np.array([2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28], dtype=np.int64)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-12, q / n, np.array([1.0, 0.0, 0.0, 0.0]))


def quat_conj(q: np.ndarray) -> np.ndarray:
    r = np.asarray(q, dtype=np.float64).copy()
    r[..., 1:] *= -1.0
    return r


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def calc_heading_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - t) * q0 + t * q1)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * t
    q2 = quat_normalize(q1 - q0 * dot)
    return q0 * np.cos(theta) + q2 * np.sin(theta)


def quat_to_6d_rowwise(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    return np.stack([r00, r01, r10, r11, r20, r21], axis=-1)


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    q = quat_normalize(quat_wxyz)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return (rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)


def pelvis_tilt_and_roll_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
    g = projected_gravity(quat_wxyz)
    tilt = float(np.rad2deg(np.arccos(np.clip(-float(g[2]), -1.0, 1.0))))
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    roll = float(np.rad2deg(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))))
    return tilt, roll


@dataclass
class PlannedMotion11:
    pos: np.ndarray
    quat_world: np.ndarray
    q_isaac: np.ndarray
    dq_isaac: np.ndarray
    final_q_mujoco: np.ndarray
    target_root_z: float

    @property
    def num_frames(self) -> int:
        return int(self.q_isaac.shape[0])


class Sonic11PlannerEncoder:
    """Squat-height-aware & 17-DoF upper-body-preserving SONIC v1.1 64-D token synthesizer."""

    def __init__(
        self,
        planner_onnx: Path = HUMANO_REPO / "third_party/gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx",
        encoder_onnx: Path = LOCOMAN_REPO / "sonic/sonic_v1_1/model_encoder.onnx",
    ) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._planner = ort.InferenceSession(str(planner_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
        self._encoder = ort.InferenceSession(str(encoder_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
        self._active_plan: PlannedMotion11 | None = None
        self._cursor: int = 0

    def make_static_stand_plan(
        self,
        *,
        init_base_quat: np.ndarray,
        target_body_q_mujoco: np.ndarray | None = None,
        current_body_q_mujoco: np.ndarray | None = None,
        root_z: float = 0.788740,
        duration_s: float = 1.2,
        blend_s: float = 0.30,
    ) -> PlannedMotion11:
        T = max(12, int(round(duration_s * 50.0)))
        q_dst = np.asarray(target_body_q_mujoco if target_body_q_mujoco is not None else default_angles, dtype=np.float64).copy()
        q_src = np.asarray(current_body_q_mujoco if current_body_q_mujoco is not None else q_dst, dtype=np.float64).copy()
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

        q_isaac = q_mj[:, mujoco_to_isaaclab]
        dq_isaac = np.zeros_like(q_isaac)
        dq_isaac[:-1] = (q_isaac[1:] - q_isaac[:-1]) * 50.0
        plan = PlannedMotion11(pos=pos, quat_world=quat_world, q_isaac=q_isaac, dq_isaac=dq_isaac, final_q_mujoco=q_dst, target_root_z=root_z)
        self._active_plan = plan
        self._cursor = 0
        return plan

    def plan_locomotion(
        self,
        *,
        base_quat: np.ndarray,
        body_q_mujoco: np.ndarray,
        current_pelvis_z: float = 0.788740,
        mode: int = 1,  # SLOW_WALK
        target_vel: float = 0.34,
        move_dir_local: tuple[float, float, float] = (1.0, 0.0, 0.0),
        face_yaw_delta_rad: float = 0.0,
        preserve_squat_z: bool = True,
        hold_upper_body: bool = True,
        hold_left_arm: bool = False,
        hold_right_arm: bool = False,
        seed: int = 1234,
    ) -> PlannedMotion11:
        q_mj = np.asarray(body_q_mujoco, dtype=np.float32).reshape(29)
        h_target = float(np.clip(current_pelvis_z, 0.52, 0.79)) if preserve_squat_z else -1.0
        h0 = 0.788740 if h_target <= 0 else h_target

        ctx = np.zeros((1, 4, 36), dtype=np.float32)
        for n in range(4):
            ctx[0, n, 2] = h0
            ctx[0, n, 3] = 1.0
            ctx[0, n, 7:36] = q_mj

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

        q_isaac = q_mj_seq[:, mujoco_to_isaaclab]
        cur_isaac = np.asarray(body_q_mujoco, dtype=np.float64)[mujoco_to_isaaclab]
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

        plan = PlannedMotion11(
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

    def encode_step(self, current_base_quat: np.ndarray, advance: bool = True) -> np.ndarray:
        """Encode current planned frame into a 64-D SONIC v1.1 motion token (1751-D encoder obs)."""
        assert self._active_plan is not None
        plan = self._active_plan
        T = plan.num_frames
        c = min(self._cursor, T - 1)
        idx5 = [min(c + k * 5, T - 1) for k in range(10)]
        idx1 = [min(c + k, T - 1) for k in range(10)]

        obs = np.zeros(1751, dtype=np.float32)
        obs[0:4] = 0.0  # mode_id = 0 ("g1")
        obs[4:294] = plan.q_isaac[idx5].reshape(-1)
        obs[294:584] = plan.dq_isaac[idx5].reshape(-1)

        # Heading-normalized anchor orientation (SONIC v1.1 spec)
        q_head_inv = quat_conj(calc_heading_quat(current_base_quat))
        rel_5 = quat_mul(np.broadcast_to(q_head_inv, (10, 4)), plan.quat_world[idx5])
        obs[584:644] = quat_to_6d_rowwise(rel_5).reshape(-1)
        rel_c = quat_mul(q_head_inv, plan.quat_world[c])
        obs[644:650] = quat_to_6d_rowwise(rel_c)

        obs[650:770] = plan.q_isaac[idx5][:, LOWER_BODY_ISAAC_IDX].reshape(-1)
        obs[770:890] = plan.dq_isaac[idx5][:, LOWER_BODY_ISAAC_IDX].reshape(-1)

        rel_1 = quat_mul(np.broadcast_to(q_head_inv, (10, 4)), plan.quat_world[idx1])
        obs[1631:1691] = quat_to_6d_rowwise(rel_1).reshape(-1)
        obs[1691:1751] = plan.q_isaac[idx1][:, WRIST_ISAAC_IDX].reshape(-1)

        token = self._encoder.run(None, {"obs_dict": obs[None, :]})[0][0]
        if advance:
            self._cursor += 1
        return np.asarray(token, dtype=np.float32)


@dataclass
class LocoManSnapshot:
    step_50hz: int
    sim_time: float
    pelvis_xy: np.ndarray
    pelvis_z: float
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    qacc_warmstart: np.ndarray
    state_logger: Any
    last_action: np.ndarray
    ctrl_frame_idx: int
    ctrl_tick_count: int
    ctrl_last_inf_idx: int
    ctrl_cached_cmd: Any
    last_lhc: float
    last_rhc: float
    success_hold: int


class LocoManSonicEnv:
    """Closed-loop MuJoCo 3.2 + SONIC v1.1 environment for LocoMan evaluation & counterfactual synthesis."""

    def __init__(self, task_id: str, scene_idx: int = 0, render_dual: bool = False) -> None:
        assert task_id in TASK_SPECS, f"Unsupported task_id: {task_id}"
        self.task_id = task_id
        self.spec = TASK_SPECS[task_id]
        self.scene_idx = scene_idx
        self.xml_path = LOCOMAN_REPO / f"data/eval_tasks_six_categories/{task_id}/scene_{scene_idx:02d}/scene_43dof.xml"
        self.mjModel = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mjData = mujoco.MjData(self.mjModel)

        # Apply exact LocoMan cameras.json calibration to head_camera_left
        self._ego_cam_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera_left")
        self._front_cam_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_CAMERA, "front")
        pitch_deg = int(self.spec["pitch_deg"])
        self.mjModel.cam_pos[self._ego_cam_id] = CAM_POS_TORSO
        self.mjModel.cam_quat[self._ego_cam_id] = CAM_QUAT_BY_PITCH[pitch_deg]
        self.mjModel.cam_fovy[self._ego_cam_id] = CAM_FOVY_DEG

        self._ego_renderer = mujoco.Renderer(self.mjModel, height=CAM_HEIGHT, width=CAM_WIDTH)
        self._front_renderer = mujoco.Renderer(self.mjModel, height=480, width=640) if render_dual else None

        self._pelvis_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._lw_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self._rw_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

        # Task specific body/geom IDs (strictly for ground-truth evaluation scoreboard!)
        if task_id == "Bimanual-Coordination/task6":
            self._box_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "floor_cardboard_box_box")
            self._table_geom_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_GEOM, "task_table_top")
        else:
            self._hourglass_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "task_obj_0_045_sand_clock_1_body")
            self._drawer_body_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "workbench07_lower_drawer")
            self._drawer_floor_geom = mujoco.mj_name2id(
                self.mjModel, mujoco.mjtObj.mjOBJ_GEOM, "workbench07_lower_drawer_body_coacd_collision_02"
            )

        self.sonic_ctrl = SonicController(
            model_path=LOCOMAN_REPO / "sonic/sonic_v1_1/model_decoder.onnx",
            obs_config_path=LOCOMAN_REPO / "sonic/sonic_v1_1/observation_config.yaml",
            control_dt=0.02,
            provider="cpu",
        )
        self.substeps_50hz = max(1, int(round(0.02 / float(self.mjModel.opt.timestep))))
        self.step_50hz = 0
        self.last_lhc = 0.0
        self.last_rhc = 0.0
        self.last_cmd: MotorCommand | None = None
        self._success_hold = 0
        self._init_qpos = self.mjData.qpos.copy()

    def close(self) -> None:
        self._ego_renderer.close()
        if self._front_renderer is not None:
            self._front_renderer.close()

    def reset(
        self,
        stance_offset_xy_yaw: tuple[float, float, float] | None = None,
        init_body_q_29: np.ndarray | None = None,
        settle_ticks: int = 35,
    ) -> dict[str, Any]:
        mujoco.mj_resetData(self.mjModel, self.mjData)
        if init_body_q_29 is not None:
            q0 = np.asarray(init_body_q_29, dtype=np.float64)
            self.mjData.qpos[BODY29_QPOS_IDX] = q0
        else:
            q0 = self.mjData.qpos[BODY29_QPOS_IDX].copy()

        if stance_offset_xy_yaw is not None:
            dx, dy, dyaw_deg = stance_offset_xy_yaw
            self.mjData.qpos[0] += float(dx)
            self.mjData.qpos[1] += float(dy)
            half = 0.5 * np.deg2rad(float(dyaw_deg))
            dq_yaw = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)
            self.mjData.qpos[3:7] = quat_normalize(quat_mul(dq_yaw, self.mjData.qpos[3:7]))

        mujoco.mj_forward(self.mjModel, self.mjData)

        self.sonic_ctrl.reset(reload_model=False)
        pe_boot = Sonic11PlannerEncoder()
        pe_boot.plan_locomotion(
            base_quat=self.mjData.qpos[3:7].copy(),
            body_q_mujoco=q0.copy(),
            mode=0,
            target_vel=0.0,
            move_dir_local=(1.0, 0.0, 0.0),
            preserve_squat_z=False,
            hold_upper_body=True,
        )
        stand_cmd = MotorCommand(
            q_target=q0.copy(),
            dq_target=np.zeros(29, dtype=np.float64),
            kp=kps.copy(),
            kd=kds.copy(),
            tau_ff=np.zeros(29, dtype=np.float64),
        )
        for k in range(settle_ticks):
            if k < 10:
                rs = self._make_robot_state()
                self.sonic_ctrl.log_state_only(rs)
                self._step_physics_substeps(stand_cmd, 0.0, 0.0)
            else:
                tok = pe_boot.encode_step(self.mjData.qpos[3:7].copy(), advance=True)
                rs = self._make_robot_state()
                stand_cmd = self.sonic_ctrl.step(rs, tok.astype(np.float64))
                self._step_physics_substeps(stand_cmd, 0.0, 0.0)

        self.step_50hz = 0
        self.last_lhc = 0.0
        self.last_rhc = 0.0
        self.last_cmd = stand_cmd
        self._success_hold = 0
        return self.get_gr00t_obs()

    def _make_robot_state(self) -> RobotState:
        d = self.mjData
        return RobotState(
            body_q=d.qpos[BODY29_QPOS_IDX].copy(),
            body_dq=d.qvel[BODY29_QVEL_IDX].copy(),
            base_quat=d.qpos[3:7].copy(),
            base_ang_vel=d.qvel[3:6].copy(),
            pelvis_z=float(d.qpos[2]),
        )

    def _step_physics_substeps(self, cmd: MotorCommand, lhc: float, rhc: float) -> None:
        d = self.mjData
        m = self.mjModel
        lhc_c = float(np.clip(lhc, 0.0, 1.0))
        rhc_c = float(np.clip(rhc, 0.0, 1.0))
        lh_des = lhc_c * LH_CLOSED_MJ
        rh_des = rhc_c * RH_CLOSED_MJ

        for _ in range(self.substeps_50hz):
            q29 = d.qpos[BODY29_QPOS_IDX]
            dq29 = d.qvel[BODY29_QVEL_IDX]
            tau29 = cmd.kp * (cmd.q_target - q29) + cmd.kd * (cmd.dq_target - dq29) + cmd.tau_ff
            tau29 = np.clip(tau29, -effort_limit, effort_limit)
            d.ctrl[BODY29_ACT_IDX] = tau29

            d.ctrl[LH_ACT_IDX] = np.clip(HAND_KP * (lh_des - d.qpos[LH_QPOS_IDX]) - HAND_KD * d.qvel[LH_QVEL_IDX], -3.0, 3.0)
            d.ctrl[RH_ACT_IDX] = np.clip(HAND_KP * (rh_des - d.qpos[RH_QPOS_IDX]) - HAND_KD * d.qvel[RH_QVEL_IDX], -3.0, 3.0)
            mujoco.mj_step(m, d)

    def step(self, action_66: np.ndarray, render_obs: bool = True) -> tuple[dict[str, Any] | None, dict[str, Any], bool, str]:
        act = np.asarray(action_66, dtype=np.float32).reshape(66)
        token_64 = act[:64]
        lhc = float(act[64])
        rhc = float(act[65])

        rs = self._make_robot_state()
        cmd = self.sonic_ctrl.step(rs, token_64.astype(np.float64))
        self._step_physics_substeps(cmd, lhc, rhc)

        self.step_50hz += 1
        self.last_lhc = lhc
        self.last_rhc = rhc
        self.last_cmd = cmd

        fell, tilt_deg, roll_deg = self.check_fall()
        succ, task_metrics = self.check_task_success(fell=fell)

        done = False
        outcome = "running"
        if fell:
            done = True
            outcome = "fall_down"
        elif succ:
            done = True
            outcome = "success"
        elif self.step_50hz >= int(self.spec["max_steps_50hz"]):
            done = True
            outcome = "timeout"

        info = {
            "step_50hz": self.step_50hz,
            "sim_time_s": round(self.step_50hz * 0.02, 3),
            "pelvis_z": float(self.mjData.qpos[2]),
            "pelvis_tilt_deg": tilt_deg,
            "pelvis_roll_deg": roll_deg,
            "omega_norm": float(np.linalg.norm(self.mjData.qvel[3:6])),
            "outcome": outcome,
            **task_metrics,
        }
        obs = self.get_gr00t_obs() if render_obs else None
        return obs, info, done, outcome

    def check_fall(self) -> tuple[bool, float, float]:
        quat = self.mjData.qpos[3:7]
        z = float(self.mjData.qpos[2])
        tilt, roll = pelvis_tilt_and_roll_deg(quat)
        fell = bool(z < 0.33 or tilt > 72.0)
        return fell, tilt, roll

    def check_task_success(self, fell: bool = False) -> tuple[bool, dict[str, float]]:
        d = self.mjData
        if self.task_id == "Bimanual-Coordination/task6":
            box_pos = d.xpos[self._box_id].copy()
            tab_pos = d.geom_xpos[self._table_geom_id].copy()
            tab_size = self.mjModel.geom_size[self._table_geom_id].copy()
            top_z = float(tab_pos[2] + tab_size[2])
            on_xy = abs(box_pos[0] - tab_pos[0]) <= (tab_size[0] + 0.03) and abs(box_pos[1] - tab_pos[1]) <= (tab_size[1] + 0.03)
            # Resting on tabletop (top_z ~ 0.74m, box center ~ 0.92-0.98m), NOT held high in mid-air (>1.03m)
            on_z = (top_z + 0.13) <= float(box_pos[2]) <= (top_z + 0.28)
            on_table = bool(not fell and on_xy and on_z)
            self._success_hold = (self._success_hold + 1) if on_table else 0
            return self._success_hold >= 20, {
                "obj_z": float(box_pos[2]),
                "dist_to_goal_xy": float(np.linalg.norm(box_pos[:2] - tab_pos[:2])),
            }
        else:
            hg_pos = d.xpos[self._hourglass_id].copy()
            gpos = d.geom_xpos[self._drawer_floor_geom].copy()
            gmat = d.geom_xmat[self._drawer_floor_geom].reshape(3, 3)
            rel = gmat.T @ (hg_pos - gpos)  # [height_above_drawer_floor, lateral_y, front_back_z]
            in_drawer = bool(
                not fell
                and (0.03 <= float(rel[0]) <= 0.24)
                and (abs(float(rel[1])) <= 0.228)
                and (abs(float(rel[2])) <= 0.345)
            )
            front_center = gpos + gmat @ np.array([0.08, 0.0, 0.18])
            xy_dist = float(np.linalg.norm(hg_pos[:2] - front_center[:2]))
            self._success_hold = (self._success_hold + 1) if in_drawer else 0
            return self._success_hold >= 15, {
                "obj_z": float(hg_pos[2]),
                "dist_to_goal_xy": xy_dist,
            }

    def render_ego_rgb(self) -> np.ndarray:
        self._ego_renderer.update_scene(self.mjData, camera=self._ego_cam_id)
        return self._ego_renderer.render().copy()

    def get_state_dict(self) -> dict[str, np.ndarray]:
        d = self.mjData
        q29 = d.qpos[BODY29_QPOS_IDX].astype(np.float32)
        lh_state = d.qpos[LH_QPOS_IDX][HAND_MJ_TO_STATE].astype(np.float32)
        rh_state = d.qpos[RH_QPOS_IDX][HAND_MJ_TO_STATE].astype(np.float32)
        p_grav = projected_gravity(d.qpos[3:7])
        return {
            "left_leg": q29[0:6],
            "right_leg": q29[6:12],
            "waist": q29[12:15],
            "left_arm": q29[15:22],
            "left_hand": lh_state,
            "right_arm": q29[22:29],
            "right_hand": rh_state,
            "projected_gravity": p_grav,
        }

    def get_flat_state43(self) -> np.ndarray:
        s = self.get_state_dict()
        return np.concatenate(
            [s["left_leg"], s["right_leg"], s["waist"], s["left_arm"], s["left_hand"], s["right_arm"], s["right_hand"]]
        ).astype(np.float64)

    def get_gr00t_obs(self) -> dict[str, Any]:
        ego = self.render_ego_rgb()
        st = self.get_state_dict()
        return {
            "video": {"head_camera_left": ego[None, None, ...]},  # [B=1, T=1, H, W, 3]
            "state": {k: v[None, None, ...] for k, v in st.items()},
            "language": {"annotation.human.task_description": [[self.spec["prompt"]]]},
            "_raw_ego_rgb": ego,
        }

    def get_zero_oracle_50hz_vec(self) -> np.ndarray:
        """Strictly onboard 50 Hz proprioceptive vector (86-D) for neural Viability Critic V_phi."""
        d = self.mjData
        quat = d.qpos[3:7]
        tilt, roll = pelvis_tilt_and_roll_deg(quat)
        p_grav = projected_gravity(quat)
        ang_vel = d.qvel[3:6].astype(np.float32)  # gyro
        q29 = d.qpos[BODY29_QPOS_IDX].astype(np.float32)
        dq29 = d.qvel[BODY29_QVEL_IDX].astype(np.float32)
        q_tgt = self.last_cmd.q_target.astype(np.float32) if self.last_cmd is not None else q29
        q_err = q_tgt - q29
        p_pos = d.xpos[self._pelvis_id]
        lw_rel = (d.xpos[self._lw_id] - p_pos).astype(np.float32)
        rw_rel = (d.xpos[self._rw_id] - p_pos).astype(np.float32)
        hands = np.concatenate([d.qpos[LH_QPOS_IDX], d.qpos[RH_QPOS_IDX]]).astype(np.float32)
        scalars = np.array([tilt / 90.0, roll / 90.0, float(d.qpos[2]), self.last_lhc, self.last_rhc], dtype=np.float32)
        # 5 + 3 + 3 + 29 + 29 + 29? Let's keep compact: 5 + 3 + 3 + 29(q29) + 29(q_err) + 29(dq29*0.1) + 6 + 14 = 118-D
        return np.concatenate([scalars, p_grav, ang_vel * 0.25, q29, q_err, dq29 * 0.1, lw_rel, rw_rel, hands]).astype(np.float32)

    def take_snapshot(self) -> LocoManSnapshot:
        d = self.mjData
        c = self.sonic_ctrl
        return LocoManSnapshot(
            step_50hz=self.step_50hz,
            sim_time=float(d.time),
            pelvis_xy=d.qpos[0:2].copy(),
            pelvis_z=float(d.qpos[2]),
            qpos=d.qpos.copy(),
            qvel=d.qvel.copy(),
            ctrl=d.ctrl.copy(),
            qacc_warmstart=d.qacc_warmstart.copy(),
            state_logger=copy.deepcopy(c._state_logger),
            last_action=c._last_action.copy(),
            ctrl_frame_idx=int(c._frame_index),
            ctrl_tick_count=int(c._control_tick_count),
            ctrl_last_inf_idx=int(c._last_inference_index),
            ctrl_cached_cmd=copy.deepcopy(c._cached_motor_command),
            last_lhc=self.last_lhc,
            last_rhc=self.last_rhc,
            success_hold=self._success_hold,
        )

    def restore_snapshot(self, snap: LocoManSnapshot) -> dict[str, Any]:
        d = self.mjData
        d.time = snap.sim_time
        d.qpos[:] = snap.qpos
        d.qvel[:] = snap.qvel
        d.ctrl[:] = snap.ctrl
        d.qacc_warmstart[:] = snap.qacc_warmstart
        mujoco.mj_forward(self.mjModel, d)

        c = self.sonic_ctrl
        c._state_logger = copy.deepcopy(snap.state_logger)
        c._last_action[:] = snap.last_action
        c._frame_index = snap.ctrl_frame_idx
        c._control_tick_count = snap.ctrl_tick_count
        c._last_inference_index = snap.ctrl_last_inf_idx
        c._cached_motor_command = copy.deepcopy(snap.ctrl_cached_cmd)

        self.step_50hz = snap.step_50hz
        self.last_lhc = snap.last_lhc
        self.last_rhc = snap.last_rhc
        self.last_cmd = c._cached_motor_command
        self._success_hold = snap.success_hold
        return self.get_gr00t_obs()

    def render_dual_hud(
        self,
        ego_rgb: np.ndarray | None = None,
        title: str = "",
        v_dyn: float | None = None,
        v_prog: float | None = None,
        badge: str | None = None,
    ) -> np.ndarray:
        """Render 1280x540 dual-view (3rd-person + 1st-person) RGB frame with optional V_phi meters."""
        if self._front_renderer is None:
            self._front_renderer = mujoco.Renderer(self.mjModel, height=480, width=640)
        self._front_renderer.update_scene(self.mjData, camera=self._front_cam_id)
        front = self._front_renderer.render()
        ego = self.render_ego_rgb() if ego_rgb is None else ego_rgb

        # Resize both to height 460, width 640
        f_bgr = cv2.cvtColor(cv2.resize(front, (640, 460)), cv2.COLOR_RGB2BGR)
        e_rs = cv2.resize(ego, (640, 358))
        e_pad = np.full((460, 640, 3), 18, dtype=np.uint8)
        e_pad[51:409, :, :] = cv2.cvtColor(e_rs, cv2.COLOR_RGB2BGR)

        canvas = np.full((540, 1280, 3), 15, dtype=np.uint8)
        canvas[80:, :640] = f_bgr
        canvas[80:, 640:] = e_pad

        t_s = self.step_50hz * 0.02
        cv2.putText(canvas, f"{title}  |  t = {t_s:4.1f}s", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 248, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, "3rd-Person Overview", (16, 526), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 215, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, "1st-Person (head_camera_left)", (656, 526), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 215, 230), 1, cv2.LINE_AA)

        if v_dyn is not None and v_prog is not None:
            for idx, (lbl, val, col) in enumerate([
                ("V_dyn (Balance)", float(np.clip(v_dyn, 0, 1)), (80, 220, 120) if v_dyn >= 0.45 else (70, 80, 245)),
                ("V_prog (Progress)", float(np.clip(v_prog, 0, 1)), (245, 180, 70) if v_prog >= 0.40 else (80, 120, 245)),
            ]):
                x0 = 18 + idx * 310
                cv2.putText(canvas, f"{lbl}: {val:.2f}", (x0, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 240), 1, cv2.LINE_AA)
                cv2.rectangle(canvas, (x0 + 155, 52), (x0 + 285, 68), (48, 56, 70), -1)
                cv2.rectangle(canvas, (x0 + 155, 52), (x0 + 155 + int(130 * val), 68), col, -1)

        if badge:
            b_col = (40, 175, 95) if "SUCCESS" in badge or "BRIDGE" in badge else (55, 95, 215)
            if "FALL" in badge:
                b_col = (50, 50, 225)
            cv2.rectangle(canvas, (850, 14), (1262, 66), b_col, -1)
            cv2.putText(canvas, badge[:32], (864, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
