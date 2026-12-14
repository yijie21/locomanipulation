"""Six-Category Leak-Free LocoMan 50 Hz SONIC v1.1 Environment.

Supports all 6 official LocoMan capability categories with:
  1. Strict physical isolation between:
     - split='train_raw': 3D-verified disjoint raw_trajectories training scenes (for RFT & Co-Evolution)
     - split='eval_official': All 20 official eval_tasks_six_categories scenes (scene_00..19), 100% frozen blind test!
  2. Official LocoMan eval_timeouts.json durations and camera.json downward pitch calibrations.
  3. Empirically verified local-frame physical success predicates across human teleop demonstrations.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from humano.wbc.base import MotorCommand, RobotState
from humano.wbc.sonic.controller import SonicController
from humano.wbc.sonic.policy_parameters import kds, kps

from locoman_sonic_env import (
    BODY29_ACT_IDX,
    BODY29_QPOS_IDX,
    BODY29_QVEL_IDX,
    CAM_FOVY_DEG,
    CAM_HEIGHT,
    CAM_POS_TORSO,
    CAM_QUAT_BY_PITCH,
    CAM_WIDTH,
    HAND_KD,
    HAND_KP,
    HAND_MJ_TO_STATE,
    LH_ACT_IDX,
    LH_CLOSED_MJ,
    LH_QPOS_IDX,
    LH_QVEL_IDX,
    LOCOMAN_REPO,
    RH_ACT_IDX,
    RH_CLOSED_MJ,
    RH_QPOS_IDX,
    RH_QVEL_IDX,
    Sonic11PlannerEncoder,
    effort_limit,
    pelvis_tilt_and_roll_deg,
    projected_gravity,
    quat_mul,
    quat_normalize,
)

DISJOINT_MANIFEST_PATH = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp/code_v3/train_disjoint_scenes_6cat.json')

SIX_CAT_SPECS: dict[str, dict[str, Any]] = {
    'Upper-Body-Manipulation/task6': {
        'task_index': 0,
        'short_cat': 'Upper-Body',
        'prompt': 'Pick up the candle from the cabinet top, then put it in the trash bin.',
        'pitch_deg': 40,
        'max_steps_50hz': 650,   # Official eval_timeouts.json: 13.0s
    },
    'Lower-Body-Control/task6': {
        'task_index': 1,
        'short_cat': 'Lower-Body',
        'prompt': 'Step on the pedal to open the trash bin lid.',
        'pitch_deg': 50,
        'max_steps_50hz': 700,   # Official eval_timeouts.json: 14.0s
    },
    'Whole-Body-Coordination/task2': {
        'task_index': 2,
        'short_cat': 'Whole-Body',
        'prompt': 'Pick up the hourglass from the workbench, then put it in the bottom drawer.',
        'pitch_deg': 50,
        'max_steps_50hz': 1100,  # Official eval_timeouts.json: 22.0s
    },
    'Bimanual-Coordination/task6': {
        'task_index': 3,
        'short_cat': 'Bimanual',
        'prompt': 'Pick up the box from the floor, then put it on the table.',
        'pitch_deg': 40,
        'max_steps_50hz': 850,   # Official eval_timeouts.json: 17.0s
    },
    'Postural-Adaptation/task6': {
        'task_index': 4,
        'short_cat': 'Postural',
        'prompt': 'Pick up the watering can from the floor, then put it on the table.',
        'pitch_deg': 40,
        'max_steps_50hz': 900,   # Official eval_timeouts.json: 18.0s
    },
    'Long-Horizon-Execution/task6': {
        'task_index': 5,
        'short_cat': 'Long-Horizon',
        'prompt': 'Open the top drawer, then put the can inside.',
        'pitch_deg': 40,
        'max_steps_50hz': 1000,  # Official eval_timeouts.json: 20.0s
    },
}

ALL_SIX_CAT_TASKS = list(SIX_CAT_SPECS.keys())

_DISJOINT_CACHE: dict[str, list[dict[str, Any]]] | None = None
_BOOT_PE: Sonic11PlannerEncoder | None = None


def get_disjoint_manifest() -> dict[str, list[dict[str, Any]]]:
    global _DISJOINT_CACHE
    if _DISJOINT_CACHE is None:
        _DISJOINT_CACHE = json.loads(DISJOINT_MANIFEST_PATH.read_text())
    return _DISJOINT_CACHE


def get_boot_planner() -> Sonic11PlannerEncoder:
    global _BOOT_PE
    if _BOOT_PE is None:
        _BOOT_PE = Sonic11PlannerEncoder()
    return _BOOT_PE


@dataclass
class LocoMan6CatSnapshot:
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
    ever_opened_drawer: bool
    ever_engaged: bool


class LocoMan6CatEnv:
    """Closed-loop MuJoCo 3.2 + SONIC v1.1 environment across all 6 LocoMan categories."""

    def __init__(
        self,
        task_id: str,
        scene_idx: int = 0,
        split: str = 'eval_official',
        render_dual: bool = False,
    ) -> None:
        assert task_id in SIX_CAT_SPECS, f'Unsupported task_id: {task_id}'
        assert split in ('eval_official', 'train_raw'), f'Invalid split: {split}'
        self.task_id = task_id
        self.spec = SIX_CAT_SPECS[task_id]
        self.task_index = int(self.spec['task_index'])
        self.scene_idx = int(scene_idx)
        self.split = split

        if split == 'eval_official':
            assert 0 <= self.scene_idx < 20, f'Official eval scenes must be in 0..19, got {self.scene_idx}'
            self.xml_path = LOCOMAN_REPO / f'data/eval_tasks_six_categories/{task_id}/scene_{self.scene_idx:02d}/scene_43dof.xml'
            self._custom_init_qpos: np.ndarray | None = None
        else:
            entries = get_disjoint_manifest()[task_id]
            entry = entries[self.scene_idx % len(entries)]
            self.xml_path = LOCOMAN_REPO / 'data' / entry['xml_rel_to_data']
            self._custom_init_qpos = np.array(entry['init_qpos'], dtype=np.float64)

        self.mjModel = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.mjData = mujoco.MjData(self.mjModel)

        self._ego_cam_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_CAMERA, 'head_camera_left')
        self._front_cam_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_CAMERA, 'front')
        pitch_deg = int(self.spec['pitch_deg'])
        self.mjModel.cam_pos[self._ego_cam_id] = CAM_POS_TORSO
        self.mjModel.cam_quat[self._ego_cam_id] = CAM_QUAT_BY_PITCH[pitch_deg]
        self.mjModel.cam_fovy[self._ego_cam_id] = CAM_FOVY_DEG

        self._ego_renderer = mujoco.Renderer(self.mjModel, height=CAM_HEIGHT, width=CAM_WIDTH)
        self._front_renderer = mujoco.Renderer(self.mjModel, height=480, width=640) if render_dual else None

        self._pelvis_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
        self._lw_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, 'left_wrist_yaw_link')
        self._rw_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, 'right_wrist_yaw_link')

        # Lookup task specific body/geom/joint IDs (STRICTLY for terminal episode scoreboard!)
        m = self.mjModel
        if task_id == 'Upper-Body-Manipulation/task6':
            self._candle_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'thor_candle_1_Candle_1_Cylinder')
            self._bin_floor_geom = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_GEOM, 'thor_garbage_can_bin_24_bin_24_Cylinder_PrimitiveCollider_0'
            )
        elif task_id == 'Lower-Body-Control/task6':
            lid_j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'randomized_custom_step_trash_can_lid_hinge_joint')
            ped_j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'randomized_custom_step_trash_can_pedal_hinge_joint')
            self._lid_qadr = int(m.jnt_qposadr[lid_j])
            self._ped_qadr = int(m.jnt_qposadr[ped_j])
            self._pedal_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'randomized_custom_step_trash_can_pedal')
        elif task_id == 'Whole-Body-Coordination/task2':
            self._hourglass_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'task_obj_0_045_sand_clock_1_body')
            self._drawer_floor_geom = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_GEOM, 'workbench07_lower_drawer_body_coacd_collision_02'
            )
        elif task_id == 'Bimanual-Coordination/task6':
            self._box_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'floor_cardboard_box_box')
            self._table_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'task_table_top')
        elif task_id == 'Postural-Adaptation/task6':
            self._shower_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'shower_23cm_floor_shower_visual')
            self._table_geom_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'square_table_2real_05pct_tabletop_collision')
        elif task_id == 'Long-Horizon-Execution/task6':
            uj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'drawer_upper_drawer_slide')
            self._upper_slide_qadr = int(m.jnt_qposadr[uj])
            self._can_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'drawer_top_071_can_base3_can_body')
            self._upper_bot_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'drawer_upper_bottom_collision')

        self.sonic_ctrl = SonicController(
            model_path=LOCOMAN_REPO / 'sonic/sonic_v1_1/model_decoder.onnx',
            obs_config_path=LOCOMAN_REPO / 'sonic/sonic_v1_1/observation_config.yaml',
            control_dt=0.02,
            provider='cpu',
        )
        self.substeps_50hz = max(1, int(round(0.02 / float(self.mjModel.opt.timestep))))
        self.step_50hz = 0
        self.last_lhc = 0.0
        self.last_rhc = 0.0
        self.last_cmd: MotorCommand | None = None
        self._success_hold = 0
        self._ever_opened_drawer = False
        self._ever_engaged = False
        self._init_obj_pos = np.zeros(3, dtype=np.float64)

    def close(self) -> None:
        self._ego_renderer.close()
        if self._front_renderer is not None:
            self._front_renderer.close()

    def _get_primary_obj_pos(self) -> np.ndarray:
        d = self.mjData
        if self.task_id == 'Upper-Body-Manipulation/task6':
            return d.xpos[self._candle_id].copy()
        if self.task_id == 'Lower-Body-Control/task6':
            return np.array([float(d.qpos[self._lid_qadr]), float(d.qpos[self._ped_qadr]), 0.0], dtype=np.float64)
        if self.task_id == 'Whole-Body-Coordination/task2':
            return d.xpos[self._hourglass_id].copy()
        if self.task_id == 'Bimanual-Coordination/task6':
            return d.xpos[self._box_id].copy()
        if self.task_id == 'Postural-Adaptation/task6':
            return d.geom_xpos[self._shower_geom_id].copy()
        return d.xpos[self._can_id].copy()

    def reset(
        self,
        stance_offset_xy_yaw: tuple[float, float, float] | None = None,
        settle_ticks: int = 30,
    ) -> dict[str, Any]:
        mujoco.mj_resetData(self.mjModel, self.mjData)
        if self._custom_init_qpos is not None:
            self.mjData.qpos[:] = self._custom_init_qpos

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
        pe_boot = get_boot_planner()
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
        self._ever_opened_drawer = False
        self._ever_engaged = False
        self._init_obj_pos = self._get_primary_obj_pos()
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
        outcome = 'running'
        if fell:
            done = True
            outcome = 'fall_down'
        elif succ:
            done = True
            outcome = 'success'
        elif self.step_50hz >= int(self.spec['max_steps_50hz']):
            done = True
            outcome = 'timeout'

        info = {
            'step_50hz': self.step_50hz,
            'sim_time_s': round(self.step_50hz * 0.02, 3),
            'pelvis_z': float(self.mjData.qpos[2]),
            'pelvis_tilt_deg': tilt_deg,
            'pelvis_roll_deg': roll_deg,
            'omega_norm': float(np.linalg.norm(self.mjData.qvel[3:6])),
            'outcome': outcome,
            'ever_engaged': self._ever_engaged,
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
        cur_p = self._get_primary_obj_pos()
        if np.linalg.norm(cur_p - self._init_obj_pos) >= 0.08:
            self._ever_engaged = True

        if self.task_id == 'Upper-Body-Manipulation/task6':
            cpos = d.xpos[self._candle_id].copy()
            bpos = d.geom_xpos[self._bin_floor_geom].copy()
            xy_dist = float(np.linalg.norm(cpos[:2] - bpos[:2]))
            dz = float(cpos[2] - bpos[2])
            in_bin = bool(not fell and xy_dist <= 0.148 and (-0.02 <= dz <= 0.36))
            self._success_hold = (self._success_hold + 1) if in_bin else 0
            return self._success_hold >= 15, {'obj_z': float(cpos[2]), 'dist_to_goal_xy': xy_dist}

        if self.task_id == 'Lower-Body-Control/task6':
            lid_q = float(d.qpos[self._lid_qadr])
            if lid_q >= 0.14:
                self._ever_engaged = True
            ped_pos = d.xpos[self._pedal_body_id].copy()
            p_pos = d.xpos[self._pelvis_id].copy()
            xy_dist = float(np.linalg.norm(p_pos[:2] - ped_pos[:2]))
            lid_open = bool(not fell and lid_q >= 0.80)
            self._success_hold = (self._success_hold + 1) if lid_open else 0
            return self._success_hold >= 10, {'obj_z': lid_q, 'dist_to_goal_xy': xy_dist}

        if self.task_id == 'Whole-Body-Coordination/task2':
            hg_pos = d.xpos[self._hourglass_id].copy()
            gpos = d.geom_xpos[self._drawer_floor_geom].copy()
            gmat = d.geom_xmat[self._drawer_floor_geom].reshape(3, 3)
            rel = gmat.T @ (hg_pos - gpos)
            in_drawer = bool(
                not fell
                and (0.03 <= float(rel[0]) <= 0.24)
                and (abs(float(rel[1])) <= 0.228)
                and (abs(float(rel[2])) <= 0.345)
            )
            front_center = gpos + gmat @ np.array([0.08, 0.0, 0.18])
            xy_dist = float(np.linalg.norm(hg_pos[:2] - front_center[:2]))
            self._success_hold = (self._success_hold + 1) if in_drawer else 0
            return self._success_hold >= 15, {'obj_z': float(hg_pos[2]), 'dist_to_goal_xy': xy_dist}

        if self.task_id == 'Bimanual-Coordination/task6':
            box_pos = d.xpos[self._box_id].copy()
            tab_pos = d.geom_xpos[self._table_geom_id].copy()
            tab_size = self.mjModel.geom_size[self._table_geom_id].copy()
            top_z = float(tab_pos[2] + tab_size[2])
            on_xy = abs(box_pos[0] - tab_pos[0]) <= (tab_size[0] + 0.03) and abs(box_pos[1] - tab_pos[1]) <= (tab_size[1] + 0.03)
            on_z = (top_z + 0.13) <= float(box_pos[2]) <= (top_z + 0.28)
            on_table = bool(not fell and on_xy and on_z)
            self._success_hold = (self._success_hold + 1) if on_table else 0
            return self._success_hold >= 20, {
                'obj_z': float(box_pos[2]),
                'dist_to_goal_xy': float(np.linalg.norm(box_pos[:2] - tab_pos[:2])),
            }

        if self.task_id == 'Postural-Adaptation/task6':
            spos = d.geom_xpos[self._shower_geom_id].copy()
            tpos = d.geom_xpos[self._table_geom_id].copy()
            tmat = d.geom_xmat[self._table_geom_id].reshape(3, 3)
            tsize = self.mjModel.geom_size[self._table_geom_id].copy()
            rel = tmat.T @ (spos - tpos)
            on_xy = abs(float(rel[0])) <= (float(tsize[0]) + 0.035) and abs(float(rel[1])) <= (float(tsize[1]) + 0.035)
            on_z = (float(tsize[2]) + 0.015) <= float(rel[2]) <= (float(tsize[2]) + 0.23)
            on_table = bool(not fell and on_xy and on_z)
            self._success_hold = (self._success_hold + 1) if on_table else 0
            return self._success_hold >= 20, {
                'obj_z': float(spos[2]),
                'dist_to_goal_xy': float(np.linalg.norm(spos[:2] - tpos[:2])),
            }

        # Long-Horizon-Execution/task6
        slide_q = float(d.qpos[self._upper_slide_qadr])
        if slide_q >= 0.06:
            self._ever_opened_drawer = True
            self._ever_engaged = True
        can_pos = d.xpos[self._can_id].copy()
        bpos = d.geom_xpos[self._upper_bot_geom].copy()
        bmat = d.geom_xmat[self._upper_bot_geom].reshape(3, 3)
        bsize = self.mjModel.geom_size[self._upper_bot_geom].copy()  # [0.184, 0.204, 0.002]
        rel = bmat.T @ (can_pos - bpos)
        in_upper = bool(
            not fell
            and self._ever_opened_drawer
            and abs(float(rel[0])) <= (float(bsize[0]) + 0.015)
            and abs(float(rel[1])) <= (float(bsize[1]) + 0.015)
            and (0.005 <= float(rel[2]) <= 0.125)
        )
        self._success_hold = (self._success_hold + 1) if in_upper else 0
        return self._success_hold >= 15, {
            'obj_z': float(can_pos[2]),
            'dist_to_goal_xy': float(np.linalg.norm(can_pos[:2] - bpos[:2])),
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
            'left_leg': q29[0:6],
            'right_leg': q29[6:12],
            'waist': q29[12:15],
            'left_arm': q29[15:22],
            'left_hand': lh_state,
            'right_arm': q29[22:29],
            'right_hand': rh_state,
            'projected_gravity': p_grav,
        }

    def get_flat_state43(self) -> np.ndarray:
        s = self.get_state_dict()
        return np.concatenate(
            [s['left_leg'], s['right_leg'], s['waist'], s['left_arm'], s['left_hand'], s['right_arm'], s['right_hand']]
        ).astype(np.float64)

    def get_gr00t_obs(self) -> dict[str, Any]:
        ego = self.render_ego_rgb()
        st = self.get_state_dict()
        return {
            'video': {'head_camera_left': ego[None, None, ...]},
            'state': {k: v[None, None, ...] for k, v in st.items()},
            'language': {'annotation.human.task_description': [[self.spec['prompt']]]},
            '_raw_ego_rgb': ego,
        }

    def get_zero_oracle_50hz_vec(self) -> np.ndarray:
        """Strictly onboard 50 Hz proprioceptive + 6-way prompt one-hot vector (124-D) for V_phi."""
        d = self.mjData
        quat = d.qpos[3:7]
        tilt, roll = pelvis_tilt_and_roll_deg(quat)
        p_grav = projected_gravity(quat)
        ang_vel = d.qvel[3:6].astype(np.float32)
        q29 = d.qpos[BODY29_QPOS_IDX].astype(np.float32)
        dq29 = d.qvel[BODY29_QVEL_IDX].astype(np.float32)
        q_tgt = self.last_cmd.q_target.astype(np.float32) if self.last_cmd is not None else q29
        q_err = q_tgt - q29
        p_pos = d.xpos[self._pelvis_id]
        lw_rel = (d.xpos[self._lw_id] - p_pos).astype(np.float32)
        rw_rel = (d.xpos[self._rw_id] - p_pos).astype(np.float32)
        hands = np.concatenate([d.qpos[LH_QPOS_IDX], d.qpos[RH_QPOS_IDX]]).astype(np.float32)
        scalars = np.array([tilt / 90.0, roll / 90.0, float(d.qpos[2]), self.last_lhc, self.last_rhc], dtype=np.float32)
        task_oh = np.zeros(6, dtype=np.float32)
        task_oh[self.task_index] = 1.0
        # 118-D proprioception + 6-D onboard language-task indicator = 124-D!
        return np.concatenate([scalars, p_grav, ang_vel * 0.25, q29, q_err, dq29 * 0.1, lw_rel, rw_rel, hands, task_oh]).astype(np.float32)

    def take_snapshot(self) -> LocoMan6CatSnapshot:
        d = self.mjData
        c = self.sonic_ctrl
        return LocoMan6CatSnapshot(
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
            ever_opened_drawer=self._ever_opened_drawer,
            ever_engaged=self._ever_engaged,
        )

    def restore_snapshot(self, snap: LocoMan6CatSnapshot) -> dict[str, Any]:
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
        self._ever_opened_drawer = snap.ever_opened_drawer
        self._ever_engaged = snap.ever_engaged
        return self.get_gr00t_obs()

    def render_dual_hud(
        self,
        ego_rgb: np.ndarray | None = None,
        title: str = '',
        v_dyn: float | None = None,
        v_prog: float | None = None,
        badge: str | None = None,
    ) -> np.ndarray:
        if self._front_renderer is None:
            self._front_renderer = mujoco.Renderer(self.mjModel, height=480, width=640)
        self._front_renderer.update_scene(self.mjData, camera=self._front_cam_id)
        front = self._front_renderer.render()
        ego = self.render_ego_rgb() if ego_rgb is None else ego_rgb

        f_bgr = cv2.cvtColor(cv2.resize(front, (640, 460)), cv2.COLOR_RGB2BGR)
        e_rs = cv2.resize(ego, (640, 358))
        e_pad = np.full((460, 640, 3), 18, dtype=np.uint8)
        e_pad[51:409, :, :] = cv2.cvtColor(e_rs, cv2.COLOR_RGB2BGR)

        canvas = np.full((540, 1280, 3), 15, dtype=np.uint8)
        canvas[80:, :640] = f_bgr
        canvas[80:, 640:] = e_pad

        t_s = self.step_50hz * 0.02
        cv2.putText(canvas, f'{title}  |  t = {t_s:4.1f}s', (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (240, 248, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, '3rd-Person Overview', (16, 526), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 215, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, '1st-Person (head_camera_left)', (656, 526), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 215, 230), 1, cv2.LINE_AA)

        if v_dyn is not None and v_prog is not None:
            for idx, (lbl, val, col) in enumerate([
                ('V_dyn (Balance)', float(np.clip(v_dyn, 0, 1)), (80, 220, 120) if v_dyn >= 0.45 else (70, 80, 245)),
                ('V_prog (Progress)', float(np.clip(v_prog, 0, 1)), (245, 180, 70) if v_prog >= 0.40 else (80, 120, 245)),
            ]):
                x0 = 18 + idx * 310
                cv2.putText(canvas, f'{lbl}: {val:.2f}', (x0, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 230, 240), 1, cv2.LINE_AA)
                cv2.rectangle(canvas, (x0 + 155, 52), (x0 + 285, 68), (48, 56, 70), -1)
                cv2.rectangle(canvas, (x0 + 155, 52), (x0 + 155 + int(130 * val), 68), col, -1)

        if badge:
            b_col = (40, 175, 95) if ('SUCCESS' in badge or 'MANIFOLD' in badge or 'FLOW' in badge) else (55, 95, 215)
            if 'FALL' in badge:
                b_col = (50, 50, 225)
            cv2.rectangle(canvas, (845, 14), (1262, 66), b_col, -1)
            cv2.putText(canvas, badge[:32], (858, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
