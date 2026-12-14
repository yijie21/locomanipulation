"""Full 36-Task Leak-Free LocoMan 50 Hz SONIC v1.1 Environment (vePFS Fast-Staged).

Supports all 36 official LocoMan tasks across all 6 capability categories with:
  1. Strict physical isolation between:
     - split="train_raw": 3D-verified disjoint raw_trajectories scenes (>= 8mm from all 20 eval scenes)
     - split="eval_official": All 20 official eval_tasks_six_categories scenes (scene_00..19) per task (720 total scenes!)
  2. Official LocoMan eval_timeouts.json durations and camera_downward_pitch_deg calibrations.
  3. 154-D strictly onboard 50 Hz proprioceptive + 36-way language-task vector for DifferentiableViabilityCritic36.
  4. Fast vePFS mesh/XML loading (<0.20s vs 6.0s on FSX).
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

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
FAST_LOCOMAN_REPO = MVP / "LocoMan_fast"
DISJOINT_36_PATH = MVP / "code_v5_36tasks/train_disjoint_scenes_36tasks.json"
TASK_MAP_36_PATH = MVP / "code_v5_36tasks/task_index_map_36tasks.json"
MJB_CACHE_36_DIR = FAST_LOCOMAN_REPO / "mjb_cache_36tasks"

import xml.etree.ElementTree as _ET

import atexit as _atexit
_CACHED_ENV_MODEL_36: dict[str, Any] = {}


def _cleanup_cached_renderers_36() -> None:
    for k in ("ego_renderer", "front_renderer"):
        ro = _CACHED_ENV_MODEL_36.get(k)
        if ro is not None:
            try:
                ro.close()
            except Exception:
                pass
    _CACHED_ENV_MODEL_36.clear()


_atexit.register(_cleanup_cached_renderers_36)


def _get_cached_model_and_renderers_36(
    task_id: str,
    split: str,
    xml_path: Path,
    custom_init_qpos: np.ndarray | None,
    pitch_deg: int,
    render_dual: bool,
) -> tuple[mujoco.MjModel, mujoco.Renderer, mujoco.Renderer | None]:
    slug = task_id.replace("/", "__")
    mjb_path: Path | None = None
    if split == "eval_official":
        cand = MJB_CACHE_36_DIR / ("eval__" + slug + ".mjb")
        if cand.exists():
            mjb_path = cand
    else:
        if custom_init_qpos is not None:
            cand_nq = MJB_CACHE_36_DIR / ("raw__" + slug + "__nq%d.mjb" % len(custom_init_qpos))
            if cand_nq.exists():
                mjb_path = cand_nq
        if mjb_path is None:
            cand_raw = MJB_CACHE_36_DIR / ("raw__" + slug + ".mjb")
            if cand_raw.exists():
                mjb_path = cand_raw

    cache_key = (task_id, str(mjb_path) if mjb_path is not None else str(xml_path), int(pitch_deg), bool(render_dual))
    if _CACHED_ENV_MODEL_36.get("key") != cache_key:
        old_ego = _CACHED_ENV_MODEL_36.get("ego_renderer")
        old_front = _CACHED_ENV_MODEL_36.get("front_renderer")
        for r_old in (old_ego, old_front):
            if r_old is not None:
                try:
                    r_old.close()
                except Exception:
                    pass
        _CACHED_ENV_MODEL_36.clear()

        if mjb_path is not None and mjb_path.exists():
            m = mujoco.MjModel.from_binary_path(str(mjb_path))
        else:
            m = mujoco.MjModel.from_xml_path(str(xml_path))

        ego_cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera_left")
        m.cam_pos[ego_cam_id] = CAM_POS_TORSO
        m.cam_quat[ego_cam_id] = CAM_QUAT_BY_PITCH[int(pitch_deg)]
        m.cam_fovy[ego_cam_id] = CAM_FOVY_DEG

        free_qadr = {}
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                free_qadr[int(m.jnt_bodyid[j])] = int(m.jnt_qposadr[j])

        ego_r = mujoco.Renderer(m, height=CAM_HEIGHT, width=CAM_WIDTH)
        front_r = mujoco.Renderer(m, height=480, width=640) if render_dual else None

        _CACHED_ENV_MODEL_36["key"] = cache_key
        _CACHED_ENV_MODEL_36["model"] = m
        _CACHED_ENV_MODEL_36["orig_bp"] = m.body_pos.copy()
        _CACHED_ENV_MODEL_36["orig_bq"] = m.body_quat.copy()
        _CACHED_ENV_MODEL_36["orig_q0"] = m.qpos0.copy()
        _CACHED_ENV_MODEL_36["free_qadr"] = free_qadr
        _CACHED_ENV_MODEL_36["ego_renderer"] = ego_r
        _CACHED_ENV_MODEL_36["front_renderer"] = front_r

    m = _CACHED_ENV_MODEL_36["model"]
    m.body_pos[:] = _CACHED_ENV_MODEL_36["orig_bp"]
    m.body_quat[:] = _CACHED_ENV_MODEL_36["orig_bq"]
    m.qpos0[:] = _CACHED_ENV_MODEL_36["orig_q0"]
    free_qadr = _CACHED_ENV_MODEL_36["free_qadr"]

    root = _ET.parse(xml_path).getroot()
    for elem in root.iter("body"):
        nm = elem.attrib.get("name", "")
        if not nm:
            continue
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        if bid <= 0:
            continue
        if "pos" in elem.attrib:
            pos = np.array([float(x) for x in elem.attrib["pos"].split()], dtype=np.float64)
            m.body_pos[bid] = pos
            if bid in free_qadr:
                m.qpos0[free_qadr[bid] : free_qadr[bid] + 3] = pos
        if "quat" in elem.attrib:
            q = np.array([float(x) for x in elem.attrib["quat"].split()], dtype=np.float64)
            qn = np.linalg.norm(q)
            if qn > 0:
                q = q / qn
            m.body_quat[bid] = q
            if bid in free_qadr:
                m.qpos0[free_qadr[bid] + 3 : free_qadr[bid] + 7] = q

    return m, _CACHED_ENV_MODEL_36["ego_renderer"], _CACHED_ENV_MODEL_36["front_renderer"]


def _load_36task_specs() -> dict[str, dict[str, Any]]:
    tmap = json.loads(TASK_MAP_36_PATH.read_text())
    timeouts = json.loads((FAST_LOCOMAN_REPO / "data/eval_tasks_six_categories/eval_timeouts.json").read_text())["sonic_1_1"]
    specs: dict[str, dict[str, Any]] = {}
    for idx36, tid in enumerate(sorted(tmap.keys())):
        tm = tmap[tid]
        to_s = float(timeouts[tid])
        specs[tid] = {
            "task_index": idx36,                        # 0..35 for 36-D critic one-hot & RNG seeds
            "native_lerobot_task_index": int(tm["task_index"]),  # 0..34 for LeRobot tasks.jsonl
            "category": tid.split("/")[0],
            "prompt": str(tm["prompt"]),
            "pitch_deg": int(tm["pitch_deg"]),
            "timeout_s": to_s,
            "max_steps_50hz": int(round(to_s * 50.0)),
        }
    return specs


THIRTY_SIX_SPECS = _load_36task_specs()
ALL_36_TASKS = list(THIRTY_SIX_SPECS.keys())

_DISJOINT_36_CACHE: dict[str, list[dict[str, Any]]] | None = None
_BOOT_PE_36: Sonic11PlannerEncoder | None = None


def get_disjoint_36_manifest() -> dict[str, list[dict[str, Any]]]:
    global _DISJOINT_36_CACHE
    if _DISJOINT_36_CACHE is None:
        _DISJOINT_36_CACHE = json.loads(DISJOINT_36_PATH.read_text())
    return _DISJOINT_36_CACHE


def get_boot_planner_36() -> Sonic11PlannerEncoder:
    global _BOOT_PE_36
    if _BOOT_PE_36 is None:
        _BOOT_PE_36 = Sonic11PlannerEncoder(
            encoder_onnx=FAST_LOCOMAN_REPO / "sonic/sonic_v1_1/model_encoder.onnx",
        )
    return _BOOT_PE_36


@dataclass
class LocoMan36Snapshot:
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


class LocoMan36TasksEnv:
    """Closed-loop MuJoCo 3.2 + SONIC v1.1 environment across all 36 LocoMan tasks."""

    def __init__(
        self,
        task_id: str,
        scene_idx: int = 0,
        split: str = "eval_official",
        render_dual: bool = False,
    ) -> None:
        assert task_id in THIRTY_SIX_SPECS, f"Unsupported task_id: {task_id}"
        assert split in ("eval_official", "train_raw"), f"Invalid split: {split}"
        self.task_id = task_id
        self.spec = THIRTY_SIX_SPECS[task_id]
        self.task_index = int(self.spec["task_index"])  # 0..35
        self.scene_idx = int(scene_idx)
        self.split = split

        if split == "eval_official":
            assert 0 <= self.scene_idx < 20, f"Official eval scenes must be in 0..19, got {self.scene_idx}"
            self.xml_path = FAST_LOCOMAN_REPO / f"data/eval_tasks_six_categories/{task_id}/scene_{self.scene_idx:02d}/scene_43dof.xml"
            self._custom_init_qpos: np.ndarray | None = None
        else:
            entries = get_disjoint_36_manifest()[task_id]
            entry = entries[self.scene_idx % len(entries)]
            self.xml_path = FAST_LOCOMAN_REPO / "data" / entry["xml_rel_to_data"]
            self._custom_init_qpos = np.array(entry["init_qpos"], dtype=np.float64) if "init_qpos" in entry else None

        pitch_deg = int(self.spec["pitch_deg"])
        self.mjModel, self._ego_renderer, self._front_renderer = _get_cached_model_and_renderers_36(
            task_id=self.task_id,
            split=self.split,
            xml_path=self.xml_path,
            custom_init_qpos=self._custom_init_qpos,
            pitch_deg=pitch_deg,
            render_dual=render_dual,
        )
        self.mjData = mujoco.MjData(self.mjModel)

        self._ego_cam_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera_left")
        self._front_cam_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_CAMERA, "front")

        self._pelvis_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self._lw_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
        self._rw_id = mujoco.mj_name2id(self.mjModel, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")

        global _SHARED_SONIC_CTRL_36
        if "_SHARED_SONIC_CTRL_36" not in globals() or _SHARED_SONIC_CTRL_36 is None:
            _SHARED_SONIC_CTRL_36 = SonicController(
                model_path=FAST_LOCOMAN_REPO / "sonic/sonic_v1_1/model_decoder.onnx",
                obs_config_path=FAST_LOCOMAN_REPO / "sonic/sonic_v1_1/observation_config.yaml",
                control_dt=0.02,
                provider="cpu",
            )
        self.sonic_ctrl = _SHARED_SONIC_CTRL_36
        self.substeps_50hz = max(1, int(round(0.02 / float(self.mjModel.opt.timestep))))
        self.step_50hz = 0
        self.last_lhc = 0.0
        self.last_rhc = 0.0
        self.last_cmd: MotorCommand | None = None
        self._success_hold = 0
        self._ever_opened_drawer = False
        self._ever_engaged = False
        self._init_obj_pos = np.zeros(3, dtype=np.float64)
        self._init_pelvis_pos = np.zeros(3, dtype=np.float64)

    def close(self) -> None:
        # Renderers are managed by _CACHED_ENV_MODEL_36 and closed cleanly upon task switch.
        pass

    def _bid(self, exact_or_sub: str) -> int:
        m = self.mjModel
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, exact_or_sub)
        if bid >= 0:
            return bid
        for b in range(1, m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if exact_or_sub in nm:
                return b
        raise KeyError(f"Body {exact_or_sub} not found in {self.task_id}")

    def _gid(self, exact_or_sub: str) -> int:
        m = self.mjModel
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, exact_or_sub)
        if gid >= 0:
            return gid
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if exact_or_sub in nm:
                return g
        raise KeyError(f"Geom {exact_or_sub} not found in {self.task_id}")

    def _jq(self, exact_or_sub: str) -> float:
        m = self.mjModel
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, exact_or_sub)
        if jid < 0:
            for j in range(m.njnt):
                nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
                if exact_or_sub in nm:
                    jid = j
                    break
        assert jid >= 0, f"Joint {exact_or_sub} not found in {self.task_id}"
        return float(self.mjData.qpos[int(m.jnt_qposadr[jid])])

    def _body_geom_center_and_aabb(self, body_substrs: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m, d = self.mjModel, self.mjData
        mins, maxs, centers = [], [], []
        for b in range(1, m.nbody):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if any(sub in nm for sub in body_substrs):
                gn = int(m.body_geomnum[b])
                ga = int(m.body_geomadr[b])
                for k in range(gn):
                    gid = ga + k
                    gp = d.geom_xpos[gid].copy()
                    rb = max(0.02, float(m.geom_rbound[gid]))
                    sz = np.maximum(m.geom_size[gid].copy(), 0.02)
                    ext = np.minimum(rb, np.maximum(sz, 0.04))
                    centers.append(gp)
                    mins.append(gp - ext)
                    maxs.append(gp + ext)
                if gn == 0:
                    bp = d.xpos[b].copy()
                    centers.append(bp)
                    mins.append(bp - 0.05)
                    maxs.append(bp + 0.05)
        assert centers, f"No geoms matched {body_substrs} in {self.task_id}"
        c_arr = np.mean(np.stack(centers, axis=0), axis=0)
        b_min = np.min(np.stack(mins, axis=0), axis=0)
        b_max = np.max(np.stack(maxs, axis=0), axis=0)
        return c_arr, b_min, b_max

    def _get_primary_obj_pos(self) -> np.ndarray:
        d = self.mjData
        t = self.task_id
        if t == "Upper-Body-Manipulation/task1":
            return np.array([self._jq("microwave006_door_hinge"), 0.0, 0.0])
        if t == "Upper-Body-Manipulation/task2":
            return np.array([self._jq("laptop001_display_hinge"), 0.0, 0.0])
        if t == "Upper-Body-Manipulation/task3":
            return np.array([self._jq("drawer_upper_drawer_slide"), 0.0, 0.0])
        if t == "Upper-Body-Manipulation/task4":
            return d.xpos[self._bid("source_green_cylinder_on_square_table_object")].copy()
        if t == "Upper-Body-Manipulation/task5":
            return np.array([self._jq("room_door_blender_door_hinge_joint"), self._jq("room_door_blender_handle_rotate_joint"), 0.0])
        if t == "Upper-Body-Manipulation/task6":
            return d.xpos[self._bid("thor_candle_1_Candle_1_Cylinder")].copy()

        if t in ("Lower-Body-Control/task1", "Lower-Body-Control/task4"):
            return np.array([self._jq("infinigen_door_1013_door_hinge_left_0"), 0.0, 0.0])
        if t == "Lower-Body-Control/task2":
            return d.xpos[self._bid("green_grasp_cylinder_object")].copy()
        if t == "Lower-Body-Control/task3":
            return d.xpos[self._bid("football_football_body")].copy()
        if t == "Lower-Body-Control/task5":
            return d.xpos[self._pelvis_id].copy()
        if t == "Lower-Body-Control/task6":
            return np.array([self._jq("randomized_custom_step_trash_can_lid_hinge_joint"), 0.0, 0.0])

        if t == "Whole-Body-Coordination/task1":
            return d.xpos[self._bid("office_chair002_body")].copy()
        if t == "Whole-Body-Coordination/task2":
            return d.xpos[self._bid("task_obj_0_045_sand_clock_1_body")].copy()
        if t in ("Whole-Body-Coordination/task3", "Whole-Body-Coordination/task4"):
            return d.xpos[self._bid("task_obj_0_001_bottle_13_body")].copy()
        if t == "Whole-Body-Coordination/task5":
            c, _, _ = self._body_geom_center_and_aabb(["drink011_yogurt_bottle"])
            return c
        if t == "Whole-Body-Coordination/task6":
            return d.xpos[self._bid("pushable_hand_truck_object")].copy()

        if t == "Bimanual-Coordination/task1":
            return d.xpos[self._bid("rectangular_cargo_box_object")].copy()
        if t == "Bimanual-Coordination/task2":
            return d.xpos[self._bid("robocasa_stool013_object")].copy()
        if t == "Bimanual-Coordination/task3":
            return d.xpos[self._bid("green_box_2real_05pct_on_third_shelf_object")].copy()
        if t == "Bimanual-Coordination/task4":
            return d.xpos[self._bid("handled_storage_box_object")].copy()
        if t == "Bimanual-Coordination/task5":
            return d.xpos[self._bid("free_green_box_target_container_on_drawer_seed7_object")].copy()
        if t == "Bimanual-Coordination/task6":
            return d.xpos[self._bid("floor_cardboard_box_box")].copy()

        if t == "Postural-Adaptation/task1":
            return d.xpos[self._bid("thor_mug_1_Mug_1_mug_1")].copy()
        if t == "Postural-Adaptation/task2":
            return d.xpos[self._bid("can_071_base3_on_third_shelf_can_body")].copy()
        if t == "Postural-Adaptation/task3":
            return d.xpos[self._bid("can_071_base3_on_second_shelf_can_body")].copy()
        if t == "Postural-Adaptation/task4":
            return d.xpos[self._bid("shopping_basket007_basket_body")].copy()
        if t == "Postural-Adaptation/task5":
            return d.xpos[self._bid("thor_scrub_brush_1_Scrub_Brush_1_Cylinder_221")].copy()
        if t == "Postural-Adaptation/task6":
            return d.geom_xpos[self._gid("shower_23cm_floor_shower_visual")].copy()

        if t == "Long-Horizon-Execution/task1":
            return d.xpos[self._bid("thor_liftable_plunger_plunger_plunger_3_Plunger_3_plunger")].copy()
        if t == "Long-Horizon-Execution/task2":
            return d.xpos[self._bid("task_obj_0_001_bottle_8_body")].copy()
        if t == "Long-Horizon-Execution/task3":
            return d.xpos[self._bid("thor_liftable_soap_bottle_soapbottle_soap_bottle_7_Soap_Bottle_7_soap_bottle_7")].copy()
        if t == "Long-Horizon-Execution/task4":
            return d.xpos[self._bid("thor_wine_bottle_1_Wine_Bottle_1_wine_bottle_1")].copy()
        if t == "Long-Horizon-Execution/task5":
            return d.xpos[self._bid("thor_mug1_Mug_1_mug_1")].copy()
        return d.xpos[self._bid("drawer_top_071_can_base3_can_body")].copy()

    def reset(
        self,
        stance_offset_xy_yaw: tuple[float, float, float] | None = None,
        settle_ticks: int = 30,
    ) -> dict[str, Any]:
        mujoco.mj_resetData(self.mjModel, self.mjData)
        if self._custom_init_qpos is not None:
            k_nq = min(self.mjModel.nq, len(self._custom_init_qpos))
            self.mjData.qpos[:k_nq] = self._custom_init_qpos[:k_nq]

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
        pe_boot = get_boot_planner_36()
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
        self._init_pelvis_pos = self.mjData.xpos[self._pelvis_id].copy()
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
        d, m = self.mjData, self.mjModel
        lh_des = float(np.clip(lhc, 0.0, 1.0)) * LH_CLOSED_MJ
        rh_des = float(np.clip(rhc, 0.0, 1.0)) * RH_CLOSED_MJ
        for _ in range(self.substeps_50hz):
            q29 = d.qpos[BODY29_QPOS_IDX]
            dq29 = d.qvel[BODY29_QVEL_IDX]
            tau29 = np.clip(cmd.kp * (cmd.q_target - q29) + cmd.kd * (cmd.dq_target - dq29) + cmd.tau_ff, -effort_limit, effort_limit)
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
            "ever_engaged": self._ever_engaged,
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
        d, m = self.mjData, self.mjModel
        t = self.task_id
        cur_p = self._get_primary_obj_pos()
        if np.linalg.norm(cur_p - self._init_obj_pos) >= 0.07:
            self._ever_engaged = True

        def _hold(cond: bool, req: int, oz: float, dist_xy: float) -> tuple[bool, dict[str, float]]:
            self._success_hold = (self._success_hold + 1) if (not fell and cond) else 0
            return self._success_hold >= req, {"obj_z": float(oz), "dist_to_goal_xy": float(dist_xy)}

        # --- Category 1: Upper-Body-Manipulation ---
        if t == "Upper-Body-Manipulation/task1":
            q = self._jq("microwave006_door_hinge")
            if q <= -0.45:
                self._ever_opened_drawer = True
                self._ever_engaged = True
            return _hold(self._ever_opened_drawer and (q >= -0.18), 10, q, abs(q))

        if t == "Upper-Body-Manipulation/task2":
            q = self._jq("laptop001_display_hinge")
            if q >= -2.45:
                self._ever_engaged = True
            return _hold(q >= -1.62, 10, q, max(0.0, -1.50 - q))

        if t == "Upper-Body-Manipulation/task3":
            q = self._jq("drawer_upper_drawer_slide")
            if q >= 0.04:
                self._ever_engaged = True
            return _hold(q >= 0.14, 10, q, max(0.0, 0.18 - q))

        if t == "Upper-Body-Manipulation/task4":
            cpos = d.xpos[self._bid("source_green_cylinder_on_square_table_object")].copy()
            bc, bmin, bmax = self._body_geom_center_and_aabb(["green_box_target_container"])
            in_box = (
                (bmin[0] - 0.035 <= cpos[0] <= bmax[0] + 0.035)
                and (bmin[1] - 0.035 <= cpos[1] <= bmax[1] + 0.035)
                and (bmin[2] - 0.02 <= cpos[2] <= bmax[2] + 0.16)
                and (float(np.linalg.norm(cpos[:2] - self._init_obj_pos[:2])) >= 0.07)
            )
            return _hold(in_box, 15, cpos[2], float(np.linalg.norm(cpos[:2] - bc[:2])))

        if t == "Upper-Body-Manipulation/task5":
            hq = self._jq("room_door_blender_handle_rotate_joint")
            dq = self._jq("room_door_blender_door_hinge_joint")
            if abs(hq) >= 0.08 or abs(dq) >= 0.08:
                self._ever_engaged = True
            return _hold(abs(dq) >= 0.38, 10, dq, max(0.0, 0.50 - abs(dq)))

        if t == "Upper-Body-Manipulation/task6":
            cpos = d.xpos[self._bid("thor_candle_1_Candle_1_Cylinder")].copy()
            bpos = d.geom_xpos[self._gid("thor_garbage_can_bin_24_bin_24_Cylinder_PrimitiveCollider_0")].copy()
            xy_d = float(np.linalg.norm(cpos[:2] - bpos[:2]))
            dz = float(cpos[2] - bpos[2])
            return _hold(xy_d <= 0.148 and (-0.02 <= dz <= 0.36), 15, cpos[2], xy_d)

        # --- Category 2: Lower-Body-Control ---
        if t == "Lower-Body-Control/task1":
            dq = self._jq("infinigen_door_1013_door_hinge_left_0")
            if abs(dq) >= 0.04:
                self._ever_engaged = True
            return _hold(abs(dq) >= 0.14, 10, dq, max(0.0, 0.18 - abs(dq)))

        if t == "Lower-Body-Control/task2":
            opos = d.xpos[self._bid("green_grasp_cylinder_object")].copy()
            dx = float(opos[0] - self._init_obj_pos[0])
            disp = float(np.linalg.norm(opos[:2] - self._init_obj_pos[:2]))
            return _hold(dx >= 0.065 or disp >= 0.085, 10, opos[2], max(0.0, 0.10 - disp))

        if t == "Lower-Body-Control/task3":
            bpos = d.xpos[self._bid("football_football_body")].copy()
            gid_b = self._bid("kick_football_goal")
            gpos = d.xpos[gid_b].copy()
            gmat = d.xmat[gid_b].reshape(3, 3)
            rel = gmat.T @ (bpos - gpos)
            in_goal = (float(rel[0]) >= -0.08) and (abs(float(rel[1])) <= 0.74) and (float(rel[2]) <= 0.98)
            return _hold(in_goal, 8, bpos[2], float(np.linalg.norm(bpos[:2] - gpos[:2])))

        if t == "Lower-Body-Control/task4":
            dq = self._jq("infinigen_door_1013_door_hinge_left_0")
            if abs(dq) >= 0.10:
                self._ever_engaged = True
            return _hold(abs(dq) >= 0.55, 10, dq, max(0.0, 0.65 - abs(dq)))

        if t == "Lower-Body-Control/task5":
            ppos = d.xpos[self._pelvis_id].copy()
            bc, _, _ = self._body_geom_center_and_aabb(["randomized_block"])
            vec = bc[:2] - self._init_pelvis_pos[:2]
            u = vec / max(1e-4, float(np.linalg.norm(vec)))
            passed = float(np.dot(ppos[:2] - bc[:2], u))
            if passed >= -0.15:
                self._ever_engaged = True
            return _hold(passed >= 0.10 and ppos[2] >= 0.65, 10, ppos[2], max(0.0, 0.15 - passed))

        if t == "Lower-Body-Control/task6":
            lid_q = self._jq("randomized_custom_step_trash_can_lid_hinge_joint")
            if lid_q >= 0.14:
                self._ever_engaged = True
            ped_pos = d.xpos[self._bid("randomized_custom_step_trash_can_pedal")].copy()
            p_pos = d.xpos[self._pelvis_id].copy()
            return _hold(lid_q >= 0.80, 10, lid_q, float(np.linalg.norm(p_pos[:2] - ped_pos[:2])))

        # --- Category 3: Whole-Body-Coordination ---
        if t == "Whole-Body-Coordination/task1":
            cpos = d.xpos[self._bid("office_chair002_body")].copy()
            dpos = d.xpos[self._bid("study_desk_object")].copy()
            dist_now = float(np.linalg.norm(cpos[:2] - dpos[:2]))
            dist_init = float(np.linalg.norm(self._init_obj_pos[:2] - dpos[:2]))
            return _hold(dist_now <= min(0.66, dist_init - 0.16), 15, cpos[2], dist_now)

        if t == "Whole-Body-Coordination/task2":
            hg_pos = d.xpos[self._bid("task_obj_0_045_sand_clock_1_body")].copy()
            g_id = self._gid("workbench07_lower_drawer_body_coacd_collision_02")
            gpos = d.geom_xpos[g_id].copy()
            gmat = d.geom_xmat[g_id].reshape(3, 3)
            rel = gmat.T @ (hg_pos - gpos)
            in_dr = (0.03 <= float(rel[0]) <= 0.24) and (abs(float(rel[1])) <= 0.228) and (abs(float(rel[2])) <= 0.345)
            fc = gpos + gmat @ np.array([0.08, 0.0, 0.18])
            return _hold(in_dr, 15, hg_pos[2], float(np.linalg.norm(hg_pos[:2] - fc[:2])))

        if t == "Whole-Body-Coordination/task3":
            bpos = d.xpos[self._bid("task_obj_0_001_bottle_13_body")].copy()
            tc, tmin, tmax = self._body_geom_center_and_aabb(["step_trash_can_body", "step_trash_can_bin", "step_trash_can_object"])
            xy_d = float(np.linalg.norm(bpos[:2] - tc[:2]))
            in_bin = (xy_d <= 0.22) and (tmin[2] - 0.03 <= bpos[2] <= tmax[2] + 0.16) and (float(np.linalg.norm(bpos[:2] - self._init_obj_pos[:2])) >= 0.25)
            return _hold(in_bin, 12, bpos[2], xy_d)

        if t == "Whole-Body-Coordination/task4":
            bpos = d.xpos[self._bid("task_obj_0_001_bottle_13_body")].copy()
            tc, tmin, tmax = self._body_geom_center_and_aabb(["custom_step_trash_can_bin"])
            xy_d = float(np.linalg.norm(bpos[:2] - tc[:2]))
            in_bin = (xy_d <= 0.20) and (tmin[2] - 0.03 <= bpos[2] <= tmax[2] + 0.16)
            return _hold(in_bin, 12, bpos[2], xy_d)

        if t == "Whole-Body-Coordination/task5":
            bc, _, _ = self._body_geom_center_and_aabb(["drink011_yogurt_bottle"])
            dz = float(bc[2] - self._init_obj_pos[2])
            pz = float(d.qpos[2])
            # Lifted from floor (dz >= 0.15m) while robot has stood up / holds above floor
            return _hold(dz >= 0.15 and pz >= 0.62, 15, bc[2], max(0.0, 0.20 - dz))

        if t == "Whole-Body-Coordination/task6":
            cpos = d.xpos[self._bid("pushable_hand_truck_object")].copy()
            gc, gmin, gmax = self._body_geom_center_and_aabb(["destination_garage_garage"])
            disp_x = float(cpos[0] - self._init_obj_pos[0])
            in_gar = (disp_x >= 0.85) and (abs(float(cpos[1] - gc[1])) <= 0.68)
            return _hold(in_gar, 15, cpos[2], float(np.linalg.norm(cpos[:2] - gc[:2])))

        # --- Category 4: Bimanual-Coordination ---
        if t == "Bimanual-Coordination/task1":
            bpos = d.xpos[self._bid("rectangular_cargo_box_object")].copy()
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "comasset_hand_truck_f8gm_hand_truck_top_board_collision")
            if gid >= 0:
                gpos = d.geom_xpos[gid].copy()
            else:
                fid = self._gid("comasset_hand_truck_f8gm_hand_truck_frame_visual")
                fmat = d.geom_xmat[fid].reshape(3, 3)
                gpos = d.geom_xpos[fid].copy() + fmat @ np.array([-0.1328, 0.0020, -0.0584], dtype=np.float64)
            xy_d = float(np.linalg.norm(bpos[:2] - gpos[:2]))
            on_ht = (xy_d <= 0.44) and (gpos[2] + 0.05 <= bpos[2] <= gpos[2] + 0.66) and (float(np.linalg.norm(bpos[:2] - self._init_obj_pos[:2])) >= 0.35)
            return _hold(on_ht, 15, bpos[2], xy_d)

        if t == "Bimanual-Coordination/task2":
            spos = d.xpos[self._bid("robocasa_stool013_object")].copy()
            dz = float(spos[2] - self._init_obj_pos[2])
            xy_disp = float(np.linalg.norm(spos[:2] - self._init_obj_pos[:2]))
            return _hold(dz >= 0.032 and xy_disp >= 0.055, 15, spos[2], max(0.0, 0.08 - xy_disp))

        if t == "Bimanual-Coordination/task3":
            bpos = d.xpos[self._bid("green_box_2real_05pct_on_third_shelf_object")].copy()
            gid = self._gid("supplied_shelf_rack_collision_shelf_1")
            gpos = d.geom_xpos[gid].copy()
            gmat = d.geom_xmat[gid].reshape(3, 3)
            gsz = m.geom_size[gid].copy()
            rel = gmat.T @ (bpos - gpos)
            on_sh = (abs(float(rel[0])) <= float(gsz[0]) + 0.13) and (abs(float(rel[1])) <= float(gsz[1]) + 0.13) and (0.015 <= float(rel[2]) <= 0.25)
            return _hold(on_sh, 15, bpos[2], float(np.linalg.norm(bpos[:2] - gpos[:2])))

        if t == "Bimanual-Coordination/task4":
            bpos = d.xpos[self._bid("handled_storage_box_object")].copy()
            dz = float(bpos[2] - self._init_obj_pos[2])
            return _hold(dz >= 0.12 and float(d.qpos[2]) >= 0.65, 15, bpos[2], max(0.0, 0.18 - dz))

        if t == "Bimanual-Coordination/task5":
            bpos = d.xpos[self._bid("free_green_box_target_container_on_drawer_seed7_object")].copy()
            tc, tmin, tmax = self._body_geom_center_and_aabb(["table_aug_round_4_visual", "round_table_2real_05pct"])
            xy_d = float(np.linalg.norm(bpos[:2] - tc[:2]))
            on_tab = (xy_d <= 0.38) and (0.76 <= bpos[2] <= 1.06)
            return _hold(on_tab, 15, bpos[2], xy_d)

        if t == "Bimanual-Coordination/task6":
            box_pos = d.xpos[self._bid("floor_cardboard_box_box")].copy()
            gid = self._gid("task_table_top")
            tab_pos = d.geom_xpos[gid].copy()
            tab_size = m.geom_size[gid].copy()
            top_z = float(tab_pos[2] + tab_size[2])
            on_xy = abs(box_pos[0] - tab_pos[0]) <= (tab_size[0] + 0.03) and abs(box_pos[1] - tab_pos[1]) <= (tab_size[1] + 0.03)
            on_z = (top_z + 0.13) <= float(box_pos[2]) <= (top_z + 0.28)
            return _hold(on_xy and on_z, 20, box_pos[2], float(np.linalg.norm(box_pos[:2] - tab_pos[:2])))

        # --- Category 5: Postural-Adaptation ---
        if t == "Postural-Adaptation/task1":
            mpos = d.xpos[self._bid("thor_mug_1_Mug_1_mug_1")].copy()
            tc, _, _ = self._body_geom_center_and_aabb(["thor_side_table_215_1_Side_Table_215_1_Mesh"])
            xy_d = float(np.linalg.norm(mpos[:2] - tc[:2]))
            on_low = (xy_d <= 0.44) and (0.18 <= mpos[2] <= 0.56)
            return _hold(on_low, 15, mpos[2], xy_d)

        if t == "Postural-Adaptation/task2":
            cpos = d.xpos[self._bid("can_071_base3_on_third_shelf_can_body")].copy()
            gid = self._gid("supplied_shelf_rack_collision_shelf_1")
            gpos = d.geom_xpos[gid].copy()
            gmat = d.geom_xmat[gid].reshape(3, 3)
            gsz = m.geom_size[gid].copy()
            rel = gmat.T @ (cpos - gpos)
            on_sh = (abs(float(rel[0])) <= float(gsz[0]) + 0.11) and (abs(float(rel[1])) <= float(gsz[1]) + 0.11) and (0.015 <= float(rel[2]) <= 0.22)
            return _hold(on_sh, 15, cpos[2], float(np.linalg.norm(cpos[:2] - gpos[:2])))

        if t == "Postural-Adaptation/task3":
            cpos = d.xpos[self._bid("can_071_base3_on_second_shelf_can_body")].copy()
            gid = self._gid("supplied_shelf_rack_collision_shelf_2")
            gpos = d.geom_xpos[gid].copy()
            gmat = d.geom_xmat[gid].reshape(3, 3)
            gsz = m.geom_size[gid].copy()
            rel = gmat.T @ (cpos - gpos)
            on_sh = (abs(float(rel[0])) <= float(gsz[0]) + 0.11) and (abs(float(rel[1])) <= float(gsz[1]) + 0.11) and (0.01 <= float(rel[2]) <= 0.20)
            return _hold(on_sh, 15, cpos[2], float(np.linalg.norm(cpos[:2] - gpos[:2])))

        if t == "Postural-Adaptation/task4":
            bpos = d.xpos[self._bid("shopping_basket007_basket_body")].copy()
            dz = float(bpos[2] - self._init_obj_pos[2])
            return _hold(dz >= 0.15 and float(d.qpos[2]) >= 0.64, 15, bpos[2], max(0.0, 0.20 - dz))

        if t == "Postural-Adaptation/task5":
            bpos = d.xpos[self._bid("thor_scrub_brush_1_Scrub_Brush_1_Cylinder_221")].copy()
            cc, _, _ = self._body_geom_center_and_aabb(["thor_bathroom_cart_1_Cart_1_FP401_Cube_050"])
            xy_d = float(np.linalg.norm(bpos[:2] - cc[:2]))
            on_bot = (xy_d <= 0.38) and (0.16 <= bpos[2] <= 0.78)
            return _hold(on_bot, 15, bpos[2], xy_d)

        if t == "Postural-Adaptation/task6":
            spos = d.geom_xpos[self._gid("shower_23cm_floor_shower_visual")].copy()
            gid = self._gid("square_table_2real_05pct_tabletop_collision")
            tpos = d.geom_xpos[gid].copy()
            tmat = d.geom_xmat[gid].reshape(3, 3)
            tsize = m.geom_size[gid].copy()
            rel = tmat.T @ (spos - tpos)
            on_xy = abs(float(rel[0])) <= (float(tsize[0]) + 0.035) and abs(float(rel[1])) <= (float(tsize[1]) + 0.035)
            on_z = (float(tsize[2]) + 0.015) <= float(rel[2]) <= (float(tsize[2]) + 0.23)
            return _hold(on_xy and on_z, 20, spos[2], float(np.linalg.norm(spos[:2] - tpos[:2])))

        # --- Category 6: Long-Horizon-Execution ---
        if t == "Long-Horizon-Execution/task1":
            lq = self._jq("thor_toilet_toilet_toilet_1_Toilet_1_joint")
            if lq <= -0.35:
                self._ever_opened_drawer = True
                self._ever_engaged = True
            ppos = d.xpos[self._bid("thor_liftable_plunger_plunger_plunger_3_Plunger_3_plunger")].copy()
            tc, _, _ = self._body_geom_center_and_aabb(["thor_toilet_toilet_toilet_1_Toilet_1_Mesh"])
            xy_d = float(np.linalg.norm(ppos[:2] - tc[:2]))
            in_tl = self._ever_opened_drawer and (xy_d <= 0.38) and (0.24 <= ppos[2] <= 0.80)
            return _hold(in_tl, 15, ppos[2], xy_d)

        if t == "Long-Horizon-Execution/task2":
            dq = self._jq("right_side_drawer_seed6_upper_drawer_slide")
            if dq >= 0.05:
                self._ever_opened_drawer = True
                self._ever_engaged = True
            bpos = d.xpos[self._bid("task_obj_0_001_bottle_8_body")].copy()
            xpos_box = d.xpos[self._bid("free_green_box_target_container_on_drawer_object")].copy()
            tc, _, _ = self._body_geom_center_and_aabb(["table_aug_round_4_visual", "round_table_2real_05pct"])
            xy_tab = float(np.linalg.norm(xpos_box[:2] - tc[:2]))
            ok = (
                self._ever_opened_drawer
                and (float(np.linalg.norm(bpos[:2] - xpos_box[:2])) <= 0.22)
                and (abs(float(bpos[2] - xpos_box[2])) <= 0.20)
                and (xy_tab <= 0.40)
                and (xpos_box[2] >= 0.72)
            )
            return _hold(ok, 15, xpos_box[2], xy_tab)

        if t == "Long-Horizon-Execution/task3":
            dq = self._jq("bathroom_sink_cabinet_side_door_hinge")
            if dq <= -0.35:
                self._ever_opened_drawer = True
                self._ever_engaged = True
            spos = d.xpos[self._bid("thor_liftable_soap_bottle_soapbottle_soap_bottle_7_Soap_Bottle_7_soap_bottle_7")].copy()
            cc, cmin, cmax = self._body_geom_center_and_aabb(["bathroom_sink_cabinet_cabinet"])
            xy_d = float(np.linalg.norm(spos[:2] - cc[:2]))
            in_cab = (
                self._ever_opened_drawer
                and (cmin[0] - 0.04 <= spos[0] <= cmax[0] + 0.04)
                and (cmin[1] - 0.04 <= spos[1] <= cmax[1] + 0.04)
                and (0.015 <= spos[2] <= 0.50)
            )
            return _hold(in_cab, 15, spos[2], xy_d)

        if t == "Long-Horizon-Execution/task4":
            fq = self._jq("thor_fridge_23_Fridge_23_Mesh_f0a65560__1")
            if fq >= 0.40:
                self._ever_opened_drawer = True
                self._ever_engaged = True
            bpos = d.xpos[self._bid("thor_wine_bottle_1_Wine_Bottle_1_wine_bottle_1")].copy()
            fc, fmin, fmax = self._body_geom_center_and_aabb(["thor_fridge_23_Fridge_23_FridgeBodyMesh"])
            xy_d = float(np.linalg.norm(bpos[:2] - fc[:2]))
            in_fr = (
                self._ever_opened_drawer
                and (fmin[0] - 0.05 <= bpos[0] <= fmax[0] + 0.05)
                and (fmin[1] - 0.05 <= bpos[1] <= fmax[1] + 0.05)
                and (0.65 <= bpos[2] <= 1.38)
                and (fq <= 0.30)
            )
            return _hold(in_fr, 12, bpos[2], xy_d)

        if t == "Long-Horizon-Execution/task5":
            dq = self._jq("thor_dresser_205_pull_out_Dresser_205_1_joint")
            if dq >= 0.07:
                self._ever_opened_drawer = True
                self._ever_engaged = True
            cpos = d.xpos[self._bid("thor_candle1_Candle_1_Cylinder")].copy()
            bwc, _, _ = self._body_geom_center_and_aabb(["thor_bowl18_Bowl_18_bowl_18"])
            candle_ok = (float(np.linalg.norm(cpos[:2] - bwc[:2])) <= 0.145) and (-0.03 <= float(cpos[2] - bwc[2]) <= 0.18)
            mpos = d.xpos[self._bid("thor_mug1_Mug_1_mug_1")].copy()
            drc, dmin, dmax = self._body_geom_center_and_aabb(["thor_dresser_205_pull_out_Dresser_205_1_DrawerMesh_0"])
            mug_ok = (
                (dmin[0] - 0.04 <= mpos[0] <= dmax[0] + 0.04)
                and (dmin[1] - 0.04 <= mpos[1] <= dmax[1] + 0.04)
                and (dmin[2] - 0.02 <= mpos[2] <= dmax[2] + 0.18)
            )
            return _hold(self._ever_opened_drawer and candle_ok and mug_ok and (dq <= 0.06), 12, mpos[2], float(np.linalg.norm(mpos[:2] - drc[:2])))

        # Long-Horizon-Execution/task6
        slide_q = self._jq("drawer_upper_drawer_slide")
        if slide_q >= 0.06:
            self._ever_opened_drawer = True
            self._ever_engaged = True
        can_pos = d.xpos[self._bid("drawer_top_071_can_base3_can_body")].copy()
        gid = self._gid("drawer_upper_bottom_collision")
        bpos = d.geom_xpos[gid].copy()
        bmat = d.geom_xmat[gid].reshape(3, 3)
        bsize = m.geom_size[gid].copy()
        rel = bmat.T @ (can_pos - bpos)
        in_up = (
            self._ever_opened_drawer
            and abs(float(rel[0])) <= (float(bsize[0]) + 0.015)
            and abs(float(rel[1])) <= (float(bsize[1]) + 0.015)
            and (0.005 <= float(rel[2]) <= 0.125)
        )
        return _hold(in_up, 15, can_pos[2], float(np.linalg.norm(can_pos[:2] - bpos[:2])))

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
            "video": {"head_camera_left": ego[None, None, ...]},
            "state": {k: v[None, None, ...] for k, v in st.items()},
            "language": {"annotation.human.task_description": [[self.spec["prompt"]]]},
            "_raw_ego_rgb": ego,
        }

    def get_zero_oracle_50hz_vec(self) -> np.ndarray:
        """Strictly onboard 50 Hz proprioceptive + 36-way language-task one-hot vector (154-D) for V_phi."""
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
        task_oh = np.zeros(36, dtype=np.float32)
        task_oh[self.task_index] = 1.0
        return np.concatenate([scalars, p_grav, ang_vel * 0.25, q29, q_err, dq29 * 0.1, lw_rel, rw_rel, hands, task_oh]).astype(np.float32)

    def take_snapshot(self) -> LocoMan36Snapshot:
        d, c = self.mjData, self.sonic_ctrl
        return LocoMan36Snapshot(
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

    def restore_snapshot(self, snap: LocoMan36Snapshot) -> dict[str, Any]:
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
