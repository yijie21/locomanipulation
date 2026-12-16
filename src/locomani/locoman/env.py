"""`LocomanEnv`: the legacy `LocoMan36TasksEnv` (orphan branch `locoman`, `code_v5_36tasks/locoman_36tasks_env.py`)
with paths from `LocomanConfig`, indices from joint names, the `humano` shim, a stub split and `truth()`.

Step semantics are the legacy ones: one `step(action66)` is one 50 Hz tick. The 64-D motion token goes through the
SONIC decoder (`sonic.SonicController.step`), the body follows an explicit torque PD (clip 4 * action_scale * kps)
and each Dex3 hand a PD toward `closure * CLOSED` (KP 1.5, KD 0.1, clip 3 N m), for round(0.02 / timestep) physics
substeps. `reset` runs the legacy settle: 10 history-only ticks holding q0, then 20 SONIC ticks driven by a static
boot plan (mode 0, zero velocity). A tick ends `fall_down` (pelvis z < 0.33 or tilt > 72 deg), `success` (the
legacy per-task check, held for its tick count) or `timeout` (the task deadline).

Splits:
  eval_official  `<data_root>/eval_tasks_six_categories/<task>/scene_XX/scene_43dof.xml`, XX = 0..19
  train_raw      the disjoint raw-trajectory scenes (`manifest.disjoint_scenes`), with their initial qpos; the ones in
                 `manifest.EXCLUDED_TRAIN_RAW` are refused
  stub           `stub_scene`: the deploy tree's G1 + Dex3, a table and a box; tasks `Stub/stand`, `Stub/lift_box`

The legacy kept one compiled model and its renderers in a module cache shared by every env. Here each env owns a
copy of a cached pristine model and creates its renderers lazily, so two envs can coexist; `close()` frees the
renderers. Environments built from one config share a SONIC controller and boot planner (legacy behaviour): step
one env at a time, or pass `controller=` (a `sonic.SonicController`) to give an env its own.

With `render=False` nothing is rendered: observations carry state and language only (`video` is empty and
`_raw_ego_rgb` is None). With `render=True` MuJoCo uses EGL on `cfg.egl_device` (0 is the NVIDIA card here, 1 the
Intel iGPU); MuJoCo picks its GL backend when first imported, so build the env before anything imports `mujoco`.
"""

from __future__ import annotations

import copy
import os
import sys
import xml.etree.ElementTree as ET
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from locomani.locoman import g1, manifest, stub_scene
from locomani.locoman.sonic import MotorCommand, RobotState

FRONT_HEIGHT, FRONT_WIDTH = 480, 640
FALL_Z = 0.33
FALL_TILT_DEG = 72.0
ENGAGE_DIST = 0.07

# Primary object of each task (legacy `_get_primary_obj_pos`): kind and names.
#   joint: the joints' positions padded to 3; body: xpos of the body; geom: geom_xpos; aabb: the mean geom centre of
#   bodies whose names contain the substring; pelvis: the robot's pelvis.
_PRIMARY: dict[str, tuple[str, tuple[str, ...]]] = {
    "Upper-Body-Manipulation/task1": ("joint", ("microwave006_door_hinge",)),
    "Upper-Body-Manipulation/task2": ("joint", ("laptop001_display_hinge",)),
    "Upper-Body-Manipulation/task3": ("joint", ("drawer_upper_drawer_slide",)),
    "Upper-Body-Manipulation/task4": ("body", ("source_green_cylinder_on_square_table_object",)),
    "Upper-Body-Manipulation/task5": (
        "joint",
        ("room_door_blender_door_hinge_joint", "room_door_blender_handle_rotate_joint"),
    ),
    "Upper-Body-Manipulation/task6": ("body", ("thor_candle_1_Candle_1_Cylinder",)),
    "Lower-Body-Control/task1": ("joint", ("infinigen_door_1013_door_hinge_left_0",)),
    "Lower-Body-Control/task2": ("body", ("green_grasp_cylinder_object",)),
    "Lower-Body-Control/task3": ("body", ("football_football_body",)),
    "Lower-Body-Control/task4": ("joint", ("infinigen_door_1013_door_hinge_left_0",)),
    "Lower-Body-Control/task5": ("pelvis", ()),
    "Lower-Body-Control/task6": ("joint", ("randomized_custom_step_trash_can_lid_hinge_joint",)),
    "Whole-Body-Coordination/task1": ("body", ("office_chair002_body",)),
    "Whole-Body-Coordination/task2": ("body", ("task_obj_0_045_sand_clock_1_body",)),
    "Whole-Body-Coordination/task3": ("body", ("task_obj_0_001_bottle_13_body",)),
    "Whole-Body-Coordination/task4": ("body", ("task_obj_0_001_bottle_13_body",)),
    "Whole-Body-Coordination/task5": ("aabb", ("drink011_yogurt_bottle",)),
    "Whole-Body-Coordination/task6": ("body", ("pushable_hand_truck_object",)),
    "Bimanual-Coordination/task1": ("body", ("rectangular_cargo_box_object",)),
    "Bimanual-Coordination/task2": ("body", ("robocasa_stool013_object",)),
    "Bimanual-Coordination/task3": ("body", ("green_box_2real_05pct_on_third_shelf_object",)),
    "Bimanual-Coordination/task4": ("body", ("handled_storage_box_object",)),
    "Bimanual-Coordination/task5": ("body", ("free_green_box_target_container_on_drawer_seed7_object",)),
    "Bimanual-Coordination/task6": ("body", ("floor_cardboard_box_box",)),
    "Postural-Adaptation/task1": ("body", ("thor_mug_1_Mug_1_mug_1",)),
    "Postural-Adaptation/task2": ("body", ("can_071_base3_on_third_shelf_can_body",)),
    "Postural-Adaptation/task3": ("body", ("can_071_base3_on_second_shelf_can_body",)),
    "Postural-Adaptation/task4": ("body", ("shopping_basket007_basket_body",)),
    "Postural-Adaptation/task5": ("body", ("thor_scrub_brush_1_Scrub_Brush_1_Cylinder_221",)),
    "Postural-Adaptation/task6": ("geom", ("shower_23cm_floor_shower_visual",)),
    "Long-Horizon-Execution/task1": ("body", ("thor_liftable_plunger_plunger_plunger_3_Plunger_3_plunger",)),
    "Long-Horizon-Execution/task2": ("body", ("task_obj_0_001_bottle_8_body",)),
    "Long-Horizon-Execution/task3": (
        "body",
        ("thor_liftable_soap_bottle_soapbottle_soap_bottle_7_Soap_Bottle_7_soap_bottle_7",),
    ),
    "Long-Horizon-Execution/task4": ("body", ("thor_wine_bottle_1_Wine_Bottle_1_wine_bottle_1",)),
    "Long-Horizon-Execution/task5": ("body", ("thor_mug1_Mug_1_mug_1",)),
    "Long-Horizon-Execution/task6": ("body", ("drawer_top_071_can_base3_can_body",)),
    "Stub/stand": ("body", (stub_scene.BOX_BODY,)),
    "Stub/lift_box": ("body", (stub_scene.BOX_BODY,)),
}


@dataclass
class LocomanSnapshot:
    """Everything `restore_snapshot` needs to continue an episode bit for bit (legacy `LocoMan36Snapshot`)."""

    step_50hz: int
    sim_time: float
    qpos: np.ndarray
    qvel: np.ndarray
    act: np.ndarray
    ctrl: np.ndarray
    qacc_warmstart: np.ndarray
    controller: dict  # sonic.SonicController.get_state()
    last_cmd: MotorCommand | None
    last_lhc: float
    last_rhc: float
    success_hold: int
    ever_opened_drawer: bool
    ever_engaged: bool
    init_obj_pos: np.ndarray
    init_pelvis_pos: np.ndarray
    task_metrics: dict


# --- shared resources -------------------------------------------------------------------------------------------------
_MODELS: OrderedDict = OrderedDict()  # key -> (pristine MjModel, free-joint qpos addresses by body)
_MODEL_CACHE_SIZE = 2
_RUNTIME: dict = {}  # cfg key -> (SonicController, PlannerEncoder)


def _cfg_key(cfg) -> tuple:
    return tuple(str(cfg.path(n)) for n in ("official_root", "sonic_dir", "parameters_hpp", "planner_onnx")) + (
        int(cfg.onnx_threads),
    )


def shared_runtime(cfg):
    """The (SonicController, boot PlannerEncoder) shared by every env built from `cfg`."""
    key = _cfg_key(cfg)
    if key not in _RUNTIME:
        from locomani.locoman.planner import PlannerEncoder
        from locomani.locoman.sonic import SonicController

        controller = SonicController(cfg)
        _RUNTIME[key] = (controller, PlannerEncoder(cfg, parameters=controller.parameters))
    return _RUNTIME[key]


def _prepare_egl(device: int) -> None:
    """MuJoCo picks its GL backend at import and the EGL card when it creates a context."""
    if "mujoco" not in sys.modules:
        os.environ["MUJOCO_GL"] = "egl"
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(device))


def _pristine_model(key, load):
    import mujoco

    if key in _MODELS:
        _MODELS.move_to_end(key)
        return _MODELS[key]
    model = load()
    free_qadr = {}
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            free_qadr[int(model.jnt_bodyid[j])] = int(model.jnt_qposadr[j])
    _MODELS[key] = (model, free_qadr)
    while len(_MODELS) > _MODEL_CACHE_SIZE:
        _MODELS.popitem(last=False)
    return _MODELS[key]


def _apply_scene_xml_poses(model, free_qadr: dict, xml_path: Path) -> None:
    """Set body poses (and free-body qpos0) from the scene XML, as the legacy did for a per-task MJB."""
    import mujoco

    for elem in ET.parse(xml_path).getroot().iter("body"):
        name = elem.attrib.get("name", "")
        if not name:
            continue
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid <= 0:
            continue
        if "pos" in elem.attrib:
            pos = np.array([float(x) for x in elem.attrib["pos"].split()], dtype=np.float64)
            model.body_pos[bid] = pos
            if bid in free_qadr:
                model.qpos0[free_qadr[bid] : free_qadr[bid] + 3] = pos
        if "quat" in elem.attrib:
            q = np.array([float(x) for x in elem.attrib["quat"].split()], dtype=np.float64)
            qn = np.linalg.norm(q)
            if qn > 0:
                q = q / qn
            model.body_quat[bid] = q
            if bid in free_qadr:
                model.qpos0[free_qadr[bid] + 3 : free_qadr[bid] + 7] = q


class LocomanEnv:
    """Closed-loop MuJoCo + SONIC v1.1 environment for the 36 LocoMan tasks and the stub scene."""

    def __init__(
        self,
        cfg,
        task_id: str,
        scene_idx: int = 0,
        split: str = "eval_official",
        render: bool = True,
        stub: stub_scene.StubScene | None = None,
        *,
        render_dual: bool = False,
        controller=None,
    ) -> None:
        import mujoco

        if split not in manifest.SPLITS:
            raise ValueError(f"split must be one of {manifest.SPLITS}, got {split!r}")
        self.cfg = cfg
        self.task_id = task_id
        self.scene_idx = int(scene_idx)
        self.split = split
        self.render = bool(render)
        self.render_dual = bool(render_dual) and self.render
        if self.render:
            _prepare_egl(cfg.egl_device)
        self.stub = (stub or stub_scene.StubScene()) if split == "stub" else None
        self._custom_init_qpos: np.ndarray | None = None
        self.xml_path: Path | None = None

        if split == "stub":
            self.spec = self.stub.task_spec(task_id)
            robot_xml = cfg.path("stub_robot_xml")
            model, free_qadr = _pristine_model(
                ("stub", str(robot_xml), self.stub),
                lambda: mujoco.MjModel.from_xml_string(stub_scene.build_stub_xml(robot_xml, self.stub)),
            )
            self.mjModel = copy.deepcopy(model)
        else:
            if task_id not in manifest.task_map():
                raise KeyError(f"unknown LocoMan task {task_id!r}")
            if split == "train_raw" and (why := manifest.excluded_train_raw(task_id, self.scene_idx)):
                raise ValueError(f"train_raw scene {self.scene_idx} of {task_id} is excluded: {why}")
            self.spec = manifest.task_spec(task_id, manifest.load_timeouts(cfg.path("data_root")))
            self.mjModel = self._load_real_model(mujoco)
        self.task_index = self.spec["task_index"]  # 0..35 (None for stub tasks)

        self.im = g1.index_map(self.mjModel, expect_legacy=split != "stub")
        m = self.mjModel
        ego = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, g1.EGO_CAMERA)
        if ego < 0:
            raise KeyError(f"camera {g1.EGO_CAMERA!r} is not in the scene")
        m.cam_pos[ego] = g1.CAM_POS_TORSO
        m.cam_quat[ego] = g1.CAM_QUAT_BY_PITCH[int(self.spec["pitch_deg"])]
        m.cam_fovy[ego] = g1.CAM_FOVY_DEG
        self._ego_cam_id = ego
        self._front_cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, g1.FRONT_CAMERA)
        self._ego_renderer = None
        self._front_renderer = None
        self.mjData = mujoco.MjData(m)

        self._pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, g1.PELVIS_BODY)
        self._lw_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, g1.WRIST_BODIES["left"])
        self._rw_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, g1.WRIST_BODIES["right"])
        self._free_bodies = {
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.jnt_bodyid[j])): int(m.jnt_qposadr[j])
            for j in range(m.njnt)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        }

        if controller is None:
            controller, boot = shared_runtime(cfg)
        else:
            from locomani.locoman.planner import PlannerEncoder

            boot = PlannerEncoder(cfg, parameters=controller.parameters)
        self.sonic_ctrl = controller
        self._boot_planner = boot
        self.effort_limit = g1.effort_limit(controller.parameters)
        if split == "stub":
            self._custom_init_qpos = stub_scene.initial_qpos(
                m, self.stub, official_root=cfg.path("official_root"), default_angles=controller.default_angles
            )

        self.substeps_50hz = max(1, int(round(0.02 / float(m.opt.timestep))))
        self.step_50hz = 0
        self.last_lhc = 0.0
        self.last_rhc = 0.0
        self.last_cmd: MotorCommand | None = None
        self._success_hold = 0
        self._ever_opened_drawer = False
        self._ever_engaged = False
        self._init_obj_pos = np.zeros(3, dtype=np.float64)
        self._init_pelvis_pos = np.zeros(3, dtype=np.float64)
        self._task_metrics: dict = {}
        self._last_obs = None

    # -- construction ------------------------------------------------------------------------------------------------
    def _load_real_model(self, mujoco):
        cfg, tid = self.cfg, self.task_id
        data = cfg.path("data_root")
        slug = tid.replace("/", "__")
        cache = cfg.path("mjb_cache")
        mjb = None
        if self.split == "eval_official":
            if not 0 <= self.scene_idx < manifest.NOMINAL_SCENES:
                raise ValueError(f"official eval scenes are 0..19, got {self.scene_idx}")
            self.xml_path = data / "eval_tasks_six_categories" / tid / f"scene_{self.scene_idx:02d}" / "scene_43dof.xml"
            if cache is not None and (cache / f"eval__{slug}.mjb").is_file():
                mjb = cache / f"eval__{slug}.mjb"
        else:
            entries = manifest.disjoint_scenes(tid)
            entry = entries[self.scene_idx % len(entries)]
            self.xml_path = data / entry["xml_rel_to_data"]
            if "init_qpos" in entry:
                self._custom_init_qpos = np.array(entry["init_qpos"], dtype=np.float64)
            if cache is not None:
                cands = [cache / f"raw__{slug}.mjb"]
                if self._custom_init_qpos is not None:
                    cands.insert(0, cache / f"raw__{slug}__nq{len(self._custom_init_qpos)}.mjb")
                mjb = next((c for c in cands if c.is_file()), None)
        if not self.xml_path.is_file():
            raise FileNotFoundError(f"scene XML not found: {self.xml_path}")
        if mjb is not None:
            model, free_qadr = _pristine_model(("mjb", str(mjb)), lambda: mujoco.MjModel.from_binary_path(str(mjb)))
        else:
            xml = self.xml_path
            model, free_qadr = _pristine_model(("xml", str(xml)), lambda: mujoco.MjModel.from_xml_path(str(xml)))
        model = copy.deepcopy(model)
        _apply_scene_xml_poses(model, free_qadr, self.xml_path)
        return model

    def close(self) -> None:
        for r in (self._ego_renderer, self._front_renderer):
            if r is not None:
                r.close()
        self._ego_renderer = self._front_renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- name lookups (legacy: exact name, else first name containing the substring) ---------------------------------
    def _bid(self, exact_or_sub: str) -> int:
        import mujoco

        m = self.mjModel
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, exact_or_sub)
        if bid >= 0:
            return bid
        for b in range(1, m.nbody):
            if exact_or_sub in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""):
                return b
        raise KeyError(f"Body {exact_or_sub} not found in {self.task_id}")

    def _gid(self, exact_or_sub: str) -> int:
        import mujoco

        m = self.mjModel
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, exact_or_sub)
        if gid >= 0:
            return gid
        for g in range(m.ngeom):
            if exact_or_sub in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""):
                return g
        raise KeyError(f"Geom {exact_or_sub} not found in {self.task_id}")

    def _jid(self, exact_or_sub: str) -> int:
        import mujoco

        m = self.mjModel
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, exact_or_sub)
        if jid < 0:
            for j in range(m.njnt):
                if exact_or_sub in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""):
                    jid = j
                    break
        if jid < 0:
            raise KeyError(f"Joint {exact_or_sub} not found in {self.task_id}")
        return jid

    def _jq(self, exact_or_sub: str) -> float:
        return float(self.mjData.qpos[int(self.mjModel.jnt_qposadr[self._jid(exact_or_sub)])])

    def _body_geom_center_and_aabb(self, body_substrs: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import mujoco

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
        if not centers:
            raise KeyError(f"No geoms matched {body_substrs} in {self.task_id}")
        c_arr = np.mean(np.stack(centers, axis=0), axis=0)
        return c_arr, np.min(np.stack(mins, axis=0), axis=0), np.max(np.stack(maxs, axis=0), axis=0)

    def _get_primary_obj_pos(self) -> np.ndarray:
        d = self.mjData
        kind, names = _PRIMARY[self.task_id]
        if kind == "joint":
            vals = [self._jq(n) for n in names]
            return np.array(vals + [0.0] * (3 - len(vals)), dtype=np.float64)
        if kind == "body":
            return d.xpos[self._bid(names[0])].copy()
        if kind == "geom":
            return d.geom_xpos[self._gid(names[0])].copy()
        if kind == "aabb":
            return self._body_geom_center_and_aabb(list(names))[0]
        return d.xpos[self._pelvis_id].copy()

    # -- episode -----------------------------------------------------------------------------------------------------
    def reset(
        self, stance_offset_xy_yaw: tuple[float, float, float] | None = None, settle_ticks: int = 30
    ) -> dict[str, Any]:
        import mujoco

        m, d, im = self.mjModel, self.mjData, self.im
        b = im.base_qpos
        mujoco.mj_resetData(m, d)
        if self._custom_init_qpos is not None:
            k_nq = min(m.nq, len(self._custom_init_qpos))
            d.qpos[:k_nq] = self._custom_init_qpos[:k_nq]
        q0 = d.qpos[im.body_qpos].copy()
        if stance_offset_xy_yaw is not None:
            dx, dy, dyaw_deg = stance_offset_xy_yaw
            d.qpos[b] += float(dx)
            d.qpos[b + 1] += float(dy)
            half = 0.5 * np.deg2rad(float(dyaw_deg))
            dq_yaw = np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)
            d.qpos[b + 3 : b + 7] = g1.quat_normalize(g1.quat_mul(dq_yaw, d.qpos[b + 3 : b + 7]))
        mujoco.mj_forward(m, d)

        ctrl = self.sonic_ctrl
        ctrl.reset(reload_model=False)
        boot = self._boot_planner
        boot.plan_locomotion(
            base_quat=d.qpos[b + 3 : b + 7].copy(),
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
            kp=ctrl.kps.copy(),
            kd=ctrl.kds.copy(),
            tau_ff=np.zeros(29, dtype=np.float64),
        )
        for k in range(settle_ticks):
            if k < 10:
                ctrl.log_state_only(self._make_robot_state())
                self._step_physics_substeps(stand_cmd, 0.0, 0.0)
            else:
                tok = boot.encode_step(d.qpos[b + 3 : b + 7].copy(), advance=True)
                stand_cmd = ctrl.step(self._make_robot_state(), tok.astype(np.float64))
                self._step_physics_substeps(stand_cmd, 0.0, 0.0)

        self.step_50hz = 0
        self.last_lhc = 0.0
        self.last_rhc = 0.0
        self.last_cmd = stand_cmd
        self._success_hold = 0
        self._ever_opened_drawer = False
        self._ever_engaged = False
        self._init_obj_pos = self._get_primary_obj_pos()
        self._init_pelvis_pos = d.xpos[self._pelvis_id].copy()
        self._task_metrics = {}
        self._last_obs = self.get_gr00t_obs()
        return self._last_obs

    def _make_robot_state(self) -> RobotState:
        d, im = self.mjData, self.im
        b, v = im.base_qpos, im.base_qvel
        return RobotState(
            body_q=d.qpos[im.body_qpos].copy(),
            body_dq=d.qvel[im.body_qvel].copy(),
            base_quat=d.qpos[b + 3 : b + 7].copy(),
            base_ang_vel=d.qvel[v + 3 : v + 6].copy(),
            pelvis_z=float(d.qpos[b + 2]),
        )

    def _step_physics_substeps(self, cmd: MotorCommand, lhc: float, rhc: float) -> None:
        import mujoco

        d, m, im = self.mjData, self.mjModel, self.im
        lh_des = float(np.clip(lhc, 0.0, 1.0)) * g1.LH_CLOSED_MJ
        rh_des = float(np.clip(rhc, 0.0, 1.0)) * g1.RH_CLOSED_MJ
        lim, clip = self.effort_limit, g1.HAND_TAU_CLIP
        for _ in range(self.substeps_50hz):
            q29 = d.qpos[im.body_qpos]
            dq29 = d.qvel[im.body_qvel]
            tau29 = np.clip(cmd.kp * (cmd.q_target - q29) + cmd.kd * (cmd.dq_target - dq29) + cmd.tau_ff, -lim, lim)
            d.ctrl[im.body_act] = tau29
            d.ctrl[im.lh_act] = np.clip(
                g1.HAND_KP * (lh_des - d.qpos[im.lh_qpos]) - g1.HAND_KD * d.qvel[im.lh_qvel], -clip, clip
            )
            d.ctrl[im.rh_act] = np.clip(
                g1.HAND_KP * (rh_des - d.qpos[im.rh_qpos]) - g1.HAND_KD * d.qvel[im.rh_qvel], -clip, clip
            )
            mujoco.mj_step(m, d)
        # mj_step leaves kinematics and contacts from before its last integration. Refresh them at the new qpos, as
        # the official physics.step does, so the camera, the judge and the policy state describe the same instant.
        # mj_forward does not touch qacc_warmstart, so the trajectory is unchanged.
        mujoco.mj_forward(m, d)

    def step(self, action_66: np.ndarray, render_obs: bool = True) -> tuple[dict | None, dict, bool, str]:
        act = np.asarray(action_66, dtype=np.float32).reshape(66)
        lhc, rhc = float(act[64]), float(act[65])
        cmd = self.sonic_ctrl.step(self._make_robot_state(), act[:64].astype(np.float64))
        self._step_physics_substeps(cmd, lhc, rhc)
        self.step_50hz += 1
        self.last_lhc, self.last_rhc, self.last_cmd = lhc, rhc, cmd

        fell, tilt_deg, roll_deg = self.check_fall()
        succ, task_metrics = self.check_task_success(fell=fell)
        done, outcome = False, "running"
        if fell:
            done, outcome = True, "fall_down"
        elif succ:
            done, outcome = True, "success"
        elif self.step_50hz >= int(self.spec["max_steps_50hz"]):
            done, outcome = True, "timeout"
        d, b, v = self.mjData, self.im.base_qpos, self.im.base_qvel
        info = {
            "step_50hz": self.step_50hz,
            "sim_time_s": round(self.step_50hz * 0.02, 3),
            "pelvis_z": float(d.qpos[b + 2]),
            "pelvis_tilt_deg": tilt_deg,
            "pelvis_roll_deg": roll_deg,
            "omega_norm": float(np.linalg.norm(d.qvel[v + 3 : v + 6])),
            "outcome": outcome,
            "ever_engaged": self._ever_engaged,
            **task_metrics,
        }
        obs = self.get_gr00t_obs() if render_obs else None
        if obs is not None:
            self._last_obs = obs
        return obs, info, done, outcome

    def check_fall(self) -> tuple[bool, float, float]:
        b = self.im.base_qpos
        quat = self.mjData.qpos[b + 3 : b + 7]
        z = float(self.mjData.qpos[b + 2])
        tilt, roll = g1.pelvis_tilt_and_roll_deg(quat)
        return bool(z < FALL_Z or tilt > FALL_TILT_DEG), tilt, roll

    # -- task success (legacy per-task checks, verbatim thresholds) ---------------------------------------------------
    def check_task_success(self, fell: bool = False) -> tuple[bool, dict[str, float]]:
        cur_p = self._get_primary_obj_pos()
        if np.linalg.norm(cur_p - self._init_obj_pos) >= ENGAGE_DIST:
            self._ever_engaged = True

        def _hold(cond: bool, req: int, oz: float, dist_xy: float) -> tuple[bool, dict[str, float]]:
            self._success_hold = (self._success_hold + 1) if (not fell and cond) else 0
            self._task_metrics = {"obj_z": float(oz), "dist_to_goal_xy": float(dist_xy)}
            return self._success_hold >= req, dict(self._task_metrics)

        if self.split == "stub":
            cond, req, metrics = stub_scene.task_condition(
                self.task_id, self.stub, self.mjData, self._bid(stub_scene.BOX_BODY), float(self._init_obj_pos[2]),
                self.step_50hz,
            )  # fmt: skip
            return _hold(cond, req, metrics["obj_z"], metrics["dist_to_goal_xy"])
        return self._check_locoman(_hold)

    def _check_locoman(self, _hold):  # noqa: C901 - one branch per task, as in the legacy env
        import mujoco

        d, m = self.mjData, self.mjModel
        t = self.task_id
        b = self.im.base_qpos
        pelvis_z = float(d.qpos[b + 2])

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
            tc, tmin, tmax = self._body_geom_center_and_aabb(
                ["step_trash_can_body", "step_trash_can_bin", "step_trash_can_object"]
            )
            xy_d = float(np.linalg.norm(bpos[:2] - tc[:2]))
            in_bin = (
                (xy_d <= 0.22)
                and (tmin[2] - 0.03 <= bpos[2] <= tmax[2] + 0.16)
                and (float(np.linalg.norm(bpos[:2] - self._init_obj_pos[:2])) >= 0.25)
            )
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
            # Lifted from floor (dz >= 0.15 m) while the robot has stood up / holds above the floor
            return _hold(dz >= 0.15 and pelvis_z >= 0.62, 15, bc[2], max(0.0, 0.20 - dz))

        if t == "Whole-Body-Coordination/task6":
            cpos = d.xpos[self._bid("pushable_hand_truck_object")].copy()
            gc, gmin, gmax = self._body_geom_center_and_aabb(["destination_garage_garage"])
            disp_x = float(cpos[0] - self._init_obj_pos[0])
            in_gar = (disp_x >= 0.85) and (abs(float(cpos[1] - gc[1])) <= 0.68)
            return _hold(in_gar, 15, cpos[2], float(np.linalg.norm(cpos[:2] - gc[:2])))

        # --- Category 4: Bimanual-Coordination ---
        if t == "Bimanual-Coordination/task1":
            bpos = d.xpos[self._bid("rectangular_cargo_box_object")].copy()
            gid = mujoco.mj_name2id(
                m, mujoco.mjtObj.mjOBJ_GEOM, "comasset_hand_truck_f8gm_hand_truck_top_board_collision"
            )
            if gid >= 0:
                gpos = d.geom_xpos[gid].copy()
            else:
                fid = self._gid("comasset_hand_truck_f8gm_hand_truck_frame_visual")
                fmat = d.geom_xmat[fid].reshape(3, 3)
                gpos = d.geom_xpos[fid].copy() + fmat @ np.array([-0.1328, 0.0020, -0.0584], dtype=np.float64)
            xy_d = float(np.linalg.norm(bpos[:2] - gpos[:2]))
            on_ht = (
                (xy_d <= 0.44)
                and (gpos[2] + 0.05 <= bpos[2] <= gpos[2] + 0.66)
                and (float(np.linalg.norm(bpos[:2] - self._init_obj_pos[:2])) >= 0.35)
            )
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
            on_sh = (
                (abs(float(rel[0])) <= float(gsz[0]) + 0.13)
                and (abs(float(rel[1])) <= float(gsz[1]) + 0.13)
                and (0.015 <= float(rel[2]) <= 0.25)
            )
            return _hold(on_sh, 15, bpos[2], float(np.linalg.norm(bpos[:2] - gpos[:2])))

        if t == "Bimanual-Coordination/task4":
            bpos = d.xpos[self._bid("handled_storage_box_object")].copy()
            dz = float(bpos[2] - self._init_obj_pos[2])
            return _hold(dz >= 0.12 and pelvis_z >= 0.65, 15, bpos[2], max(0.0, 0.18 - dz))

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
            on_xy = abs(box_pos[0] - tab_pos[0]) <= (tab_size[0] + 0.03) and abs(box_pos[1] - tab_pos[1]) <= (
                tab_size[1] + 0.03
            )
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
            on_sh = (
                (abs(float(rel[0])) <= float(gsz[0]) + 0.11)
                and (abs(float(rel[1])) <= float(gsz[1]) + 0.11)
                and (0.015 <= float(rel[2]) <= 0.22)
            )
            return _hold(on_sh, 15, cpos[2], float(np.linalg.norm(cpos[:2] - gpos[:2])))

        if t == "Postural-Adaptation/task3":
            cpos = d.xpos[self._bid("can_071_base3_on_second_shelf_can_body")].copy()
            gid = self._gid("supplied_shelf_rack_collision_shelf_2")
            gpos = d.geom_xpos[gid].copy()
            gmat = d.geom_xmat[gid].reshape(3, 3)
            gsz = m.geom_size[gid].copy()
            rel = gmat.T @ (cpos - gpos)
            on_sh = (
                (abs(float(rel[0])) <= float(gsz[0]) + 0.11)
                and (abs(float(rel[1])) <= float(gsz[1]) + 0.11)
                and (0.01 <= float(rel[2]) <= 0.20)
            )
            return _hold(on_sh, 15, cpos[2], float(np.linalg.norm(cpos[:2] - gpos[:2])))

        if t == "Postural-Adaptation/task4":
            bpos = d.xpos[self._bid("shopping_basket007_basket_body")].copy()
            dz = float(bpos[2] - self._init_obj_pos[2])
            return _hold(dz >= 0.15 and pelvis_z >= 0.64, 15, bpos[2], max(0.0, 0.20 - dz))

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
            spos = d.xpos[
                self._bid("thor_liftable_soap_bottle_soapbottle_soap_bottle_7_Soap_Bottle_7_soap_bottle_7")
            ].copy()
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
            candle_ok = (float(np.linalg.norm(cpos[:2] - bwc[:2])) <= 0.145) and (
                -0.03 <= float(cpos[2] - bwc[2]) <= 0.18
            )
            mpos = d.xpos[self._bid("thor_mug1_Mug_1_mug_1")].copy()
            drc, dmin, dmax = self._body_geom_center_and_aabb(["thor_dresser_205_pull_out_Dresser_205_1_DrawerMesh_0"])
            mug_ok = (
                (dmin[0] - 0.04 <= mpos[0] <= dmax[0] + 0.04)
                and (dmin[1] - 0.04 <= mpos[1] <= dmax[1] + 0.04)
                and (dmin[2] - 0.02 <= mpos[2] <= dmax[2] + 0.18)
            )
            return _hold(
                self._ever_opened_drawer and candle_ok and mug_ok and (dq <= 0.06),
                12,
                mpos[2],
                float(np.linalg.norm(mpos[:2] - drc[:2])),
            )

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

    # -- observations ------------------------------------------------------------------------------------------------
    def _renderer(self, which: str):
        import mujoco

        if not self.render:
            raise RuntimeError("this env was built with render=False")
        if which == "ego":
            if self._ego_renderer is None:
                self._ego_renderer = mujoco.Renderer(self.mjModel, height=g1.CAM_HEIGHT, width=g1.CAM_WIDTH)
            return self._ego_renderer
        if self._front_renderer is None:
            self._front_renderer = mujoco.Renderer(self.mjModel, height=FRONT_HEIGHT, width=FRONT_WIDTH)
        return self._front_renderer

    def render_ego_rgb(self) -> np.ndarray:
        r = self._renderer("ego")
        r.update_scene(self.mjData, camera=self._ego_cam_id)
        return r.render().copy()

    def render_front_rgb(self) -> np.ndarray:
        if self._front_cam_id < 0:
            raise KeyError(f"camera {g1.FRONT_CAMERA!r} is not in the scene")
        r = self._renderer("front")
        r.update_scene(self.mjData, camera=self._front_cam_id)
        return r.render().copy()

    def get_state_dict(self) -> dict[str, np.ndarray]:
        d, im = self.mjData, self.im
        b = im.base_qpos
        q29 = d.qpos[im.body_qpos].astype(np.float32)
        return {
            "left_leg": q29[0:6],
            "right_leg": q29[6:12],
            "waist": q29[12:15],
            "left_arm": q29[15:22],
            "left_hand": d.qpos[im.lh_qpos][g1.HAND_MJ_TO_STATE].astype(np.float32),
            "right_arm": q29[22:29],
            "right_hand": d.qpos[im.rh_qpos][g1.HAND_MJ_TO_STATE].astype(np.float32),
            "projected_gravity": g1.projected_gravity(d.qpos[b + 3 : b + 7]),
        }

    def get_flat_state43(self) -> np.ndarray:
        s = self.get_state_dict()
        keys = ("left_leg", "right_leg", "waist", "left_arm", "left_hand", "right_arm", "right_hand")
        return np.concatenate([s[k] for k in keys]).astype(np.float64)

    def get_gr00t_obs(self) -> dict[str, Any]:
        """The GR00T observation (batch and time axes of 1). With render=False: no video, `_raw_ego_rgb` None."""
        st = self.get_state_dict()
        ego = self.render_ego_rgb() if self.render else None
        return {
            "video": {g1.EGO_CAMERA: ego[None, None, ...]} if ego is not None else {},
            "state": {k: v[None, None, ...] for k, v in st.items()},
            "language": {"annotation.human.task_description": [[self.spec["prompt"]]]},
            "_raw_ego_rgb": ego,
        }

    def get_zero_oracle_50hz_vec(self) -> np.ndarray:
        """Onboard 50 Hz proprioception + 36-way task one-hot (154-D), the risk predictor's per-tick input."""
        d, im = self.mjData, self.im
        b, v = im.base_qpos, im.base_qvel
        quat = d.qpos[b + 3 : b + 7]
        tilt, roll = g1.pelvis_tilt_and_roll_deg(quat)
        p_grav = g1.projected_gravity(quat)
        ang_vel = d.qvel[v + 3 : v + 6].astype(np.float32)
        q29 = d.qpos[im.body_qpos].astype(np.float32)
        dq29 = d.qvel[im.body_qvel].astype(np.float32)
        q_tgt = self.last_cmd.q_target.astype(np.float32) if self.last_cmd is not None else q29
        p_pos = d.xpos[self._pelvis_id]
        lw_rel = (d.xpos[self._lw_id] - p_pos).astype(np.float32)
        rw_rel = (d.xpos[self._rw_id] - p_pos).astype(np.float32)
        hands = np.concatenate([d.qpos[im.lh_qpos], d.qpos[im.rh_qpos]]).astype(np.float32)
        scalars = np.array(
            [tilt / 90.0, roll / 90.0, float(d.qpos[b + 2]), self.last_lhc, self.last_rhc], dtype=np.float32
        )
        task_oh = np.zeros(36, dtype=np.float32)
        if self.task_index is not None:
            task_oh[self.task_index] = 1.0
        return np.concatenate(
            [scalars, p_grav, ang_vel * 0.25, q29, q_tgt - q29, dq29 * 0.1, lw_rel, rw_rel, hands, task_oh]
        ).astype(np.float32)

    # -- simulator truth (the Teacher reads this, decision Q3 A) ------------------------------------------------------
    def _pose(self, body: int) -> dict[str, np.ndarray]:
        return {"pos": self.mjData.xpos[body].copy(), "quat": self.mjData.xquat[body].copy()}

    def hand_closure(self) -> tuple[float, float]:
        """Measured closure of each hand in [0, 1]: projection of the finger angles onto the closed pose."""
        d, im = self.mjData, self.im
        out = []
        for qadr, closed in ((im.lh_qpos, g1.LH_CLOSED_MJ), (im.rh_qpos, g1.RH_CLOSED_MJ)):
            out.append(float(np.clip(d.qpos[qadr] @ closed / (closed @ closed), 0.0, 1.0)))
        return out[0], out[1]

    def truth(self) -> dict[str, Any]:
        """Simulator ground truth: pelvis and wrist poses, hand closures, the task's primary object, every free
        body's pose by name, the tick counter and the task-check state. Arrays are copies (positions m, wxyz)."""
        import mujoco

        d, m = self.mjData, self.mjModel
        fell, tilt, roll = self.check_fall()
        kind, names = _PRIMARY[self.task_id]
        primary: dict[str, Any] = {"kind": kind, "names": names, "value": self._get_primary_obj_pos()}
        if kind == "body":
            primary.update(self._pose(self._bid(names[0])))
        elif kind == "pelvis":
            primary.update(self._pose(self._pelvis_id))
        elif kind == "geom":
            gid = self._gid(names[0])
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, d.geom_xmat[gid])
            primary.update(pos=d.geom_xpos[gid].copy(), quat=quat)
        primary["init_value"] = self._init_obj_pos.copy()
        lc, rc = self.hand_closure()
        return {
            "task_id": self.task_id,
            "split": self.split,
            "scene_idx": self.scene_idx,
            "step": int(self.step_50hz),
            "time_s": round(self.step_50hz * 0.02, 3),
            "pelvis": self._pose(self._pelvis_id),
            "wrists": {"left": self._pose(self._lw_id), "right": self._pose(self._rw_id)},
            "hands": {"left_cmd": self.last_lhc, "right_cmd": self.last_rhc, "left": lc, "right": rc},
            "primary_object": primary,
            "free_bodies": {
                name: {"pos": d.qpos[a : a + 3].copy(), "quat": d.qpos[a + 3 : a + 7].copy()}
                for name, a in self._free_bodies.items()
            },
            "fall": {"fell": fell, "tilt_deg": tilt, "roll_deg": roll},
            "task": {
                **self._task_metrics,
                "success_hold": self._success_hold,
                "ever_engaged": self._ever_engaged,
                "ever_opened": self._ever_opened_drawer,
                "max_steps_50hz": int(self.spec["max_steps_50hz"]),
            },
            "init_pelvis_pos": self._init_pelvis_pos.copy(),
            "model_nbody": int(m.nbody),
        }

    # -- snapshots ---------------------------------------------------------------------------------------------------
    def take_snapshot(self) -> LocomanSnapshot:
        d = self.mjData
        return LocomanSnapshot(
            step_50hz=self.step_50hz,
            sim_time=float(d.time),
            qpos=d.qpos.copy(),
            qvel=d.qvel.copy(),
            act=d.act.copy(),
            ctrl=d.ctrl.copy(),
            qacc_warmstart=d.qacc_warmstart.copy(),
            controller=self.sonic_ctrl.get_state(),
            last_cmd=copy.deepcopy(self.last_cmd),
            last_lhc=self.last_lhc,
            last_rhc=self.last_rhc,
            success_hold=self._success_hold,
            ever_opened_drawer=self._ever_opened_drawer,
            ever_engaged=self._ever_engaged,
            init_obj_pos=self._init_obj_pos.copy(),
            init_pelvis_pos=self._init_pelvis_pos.copy(),
            task_metrics=dict(self._task_metrics),
        )

    def restore_snapshot(self, snap: LocomanSnapshot) -> dict[str, Any]:
        import mujoco

        d = self.mjData
        d.time = snap.sim_time
        d.qpos[:] = snap.qpos
        d.qvel[:] = snap.qvel
        d.act[:] = snap.act
        d.ctrl[:] = snap.ctrl
        d.qacc_warmstart[:] = snap.qacc_warmstart
        mujoco.mj_forward(self.mjModel, d)
        self.sonic_ctrl.set_state(snap.controller)
        self.step_50hz = snap.step_50hz
        self.last_lhc = snap.last_lhc
        self.last_rhc = snap.last_rhc
        self.last_cmd = copy.deepcopy(snap.last_cmd)
        self._success_hold = snap.success_hold
        self._ever_opened_drawer = snap.ever_opened_drawer
        self._ever_engaged = snap.ever_engaged
        self._init_obj_pos = snap.init_obj_pos.copy()
        self._init_pelvis_pos = snap.init_pelvis_pos.copy()
        self._task_metrics = dict(snap.task_metrics)
        self._last_obs = self.get_gr00t_obs()
        return self._last_obs
