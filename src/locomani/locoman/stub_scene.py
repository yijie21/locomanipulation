"""The stand-in scene for `split="stub"`: G1 + Dex3 (43 DoF), a floor, a table and a box.

No LocoMan scene is on this machine, so the runtime is exercised on this scene. It is built around
`g1_29dof_with_hand.xml` from the SONIC deploy tree; its differences from LocoMan's `scene_43dof.xml` matter only to
code that hard-codes indices (the env derives them from joint names, `g1.index_map`):

  * actuators: body 29 first, then left hand 7, then right hand 7 (LocoMan: tree order, hands after each arm);
  * right hand joints in tree order thumb/index/middle (LocoMan and the left hand: thumb/middle/index);
  * torque motors with unit gear like LocoMan's; the physics step is set here (`StubScene.timestep`).

Tasks: `Stub/stand` succeeds once the robot has survived `stand_ticks` ticks; `Stub/lift_box` succeeds when the box
has stayed `lift_height` above its start for `lift_hold` consecutive ticks. The initial pose comes from the official
`standing_pose.json` ("settled") or from the hpp default angles.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from locomani.locoman import g1

BOX_BODY = "stub_box"
TABLE_GEOM = "stub_table_top"
FLOOR_GEOM = "floor"
STUB_PITCH_DEG = 40


@dataclass(frozen=True)
class StubScene:
    stand_ticks: int = 400  # Stub/stand: success after surviving this many 50 Hz ticks
    lift_height: float = 0.10  # Stub/lift_box: box centre above its start (m)
    lift_hold: int = 15  # Stub/lift_box: consecutive ticks at that height
    lift_timeout_ticks: int = 1000
    timestep: float = 0.0005  # physics step (s); the legacy env described LocoMan as 2000 Hz MuJoCo
    table_xy: tuple[float, float] = (0.62, 0.0)  # table centre in front of the robot (robot faces +x)
    table_half: tuple[float, float] = (0.22, 0.40)  # table top half extents (m)
    table_height: float = 0.72  # top surface height (m)
    box_half: tuple[float, float, float] = (0.10, 0.16, 0.08)
    box_mass: float = 0.4
    box_x: float = 0.52  # box centre x on the table
    init_pose: str = "settled"  # "settled" (official standing_pose.json) or "default" (hpp default_angles)

    def task_spec(self, task_id: str) -> dict:
        if task_id not in STUB_TASKS:
            raise KeyError(f"unknown stub task {task_id!r} (one of {', '.join(STUB_TASKS)})")
        steps = self.stand_ticks + 50 if task_id == "Stub/stand" else self.lift_timeout_ticks
        return {
            "task_index": None,
            "native_lerobot_task_index": None,
            "category": "Stub",
            "prompt": STUB_TASKS[task_id],
            "pitch_deg": STUB_PITCH_DEG,
            "timeout_s": steps * 0.02,
            "max_steps_50hz": int(steps),
        }


STUB_TASKS = {
    "Stub/stand": "Stand still.",
    "Stub/lift_box": "Pick up the box from the table.",
}


def _fmt(values) -> str:
    return " ".join(f"{float(v):.10g}" for v in values)


def build_stub_xml(robot_xml, scene: StubScene | None = None) -> str:
    """The stub scene as an MJCF string (meshes resolved against the robot file's folder)."""
    scene = scene or StubScene()
    robot_xml = Path(robot_xml).resolve()
    root = ET.parse(robot_xml).getroot()
    root.set("model", "locoman_stub")
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("meshdir", str(robot_xml.parent / compiler.get("meshdir", "meshes")))
    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(1, option)
    option.set("timestep", f"{scene.timestep:.10g}")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3", specular="0 0 0")
    # the offscreen framebuffer must hold the ego image (672 x 376) and the front view (640 x 480); MuJoCo's default is
    # 640 x 480, so render=True on the stub failed at the ego camera
    ET.SubElement(visual, "global", offwidth=str(max(g1.CAM_WIDTH, 640)), offheight=str(max(g1.CAM_HEIGHT, 480)))

    world = root.find("worldbody")
    torso = next(b for b in world.iter("body") if b.get("name") == "torso_link")
    ET.SubElement(
        torso,
        "camera",
        name=g1.EGO_CAMERA,
        pos=_fmt(g1.CAM_POS_TORSO),
        quat=_fmt(g1.CAM_QUAT_BY_PITCH[STUB_PITCH_DEG]),
        fovy=f"{g1.CAM_FOVY_DEG:.10g}",
    )
    ET.SubElement(world, "light", pos="0 0 3", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name=FLOOR_GEOM, type="plane", size="0 0 0.05", rgba="0.35 0.4 0.45 1")
    ET.SubElement(world, "camera", name=g1.FRONT_CAMERA, pos="2.4 0 1.4", xyaxes="0 1 0 -0.45 0 1")

    tx, ty = scene.table_xy
    hx, hy = scene.table_half
    h = scene.table_height
    table = ET.SubElement(world, "body", name="stub_table", pos=_fmt((tx, ty, 0.0)))
    ET.SubElement(table, "geom", name=TABLE_GEOM, type="box", size=_fmt((hx, hy, 0.02)), pos=_fmt((0, 0, h - 0.02)))
    ET.SubElement(
        table, "geom", name="stub_table_base", type="box", size=_fmt((hx * 0.6, hy * 0.6, (h - 0.04) / 2)),
        pos=_fmt((0, 0, (h - 0.04) / 2)), rgba="0.4 0.3 0.2 1",
    )  # fmt: skip

    bx, by, bz = scene.box_half
    box = ET.SubElement(world, "body", name=BOX_BODY, pos=_fmt((scene.box_x, ty, h + bz + 0.002)))
    ET.SubElement(box, "freejoint", name="stub_box_free")
    ET.SubElement(
        box, "geom", name="stub_box_geom", type="box", size=_fmt((bx, by, bz)), mass=f"{scene.box_mass:.10g}",
        rgba="0.8 0.55 0.25 1", friction="1.2 0.02 0.002",
    )  # fmt: skip
    return ET.tostring(root, encoding="unicode")


def standing_pose(official_root) -> dict:
    """The official eval's settled standing pose (height above the floor, roll/pitch, 43 joints by name)."""
    path = Path(official_root) / "eval" / "sync_eval_mujoco" / "standing_pose.json"
    return json.loads(path.read_text())["settled"]


def initial_qpos(model, scene: StubScene, *, official_root=None, default_angles=None) -> np.ndarray:
    """A full qpos with the robot standing at the origin facing +x and every other body at its model pose."""
    import mujoco

    im = g1.index_map(model)
    qpos = model.qpos0.copy()
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, FLOOR_GEOM)
    floor_z = float(model.geom_pos[floor, 2]) if floor >= 0 else 0.0
    b = im.base_qpos
    if scene.init_pose == "settled":
        pose = standing_pose(official_root)
        roll, pitch = pose["roll_pitch_rad"]
        cr, sr, cp, sp = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2)
        qpos[b : b + 3] = [0.0, 0.0, floor_z + float(pose["height_m"])]
        qpos[b + 3 : b + 7] = g1.quat_normalize(np.array([cr * cp, sr * cp, cr * sp, -sr * sp]))
        joints = pose["joints"]
        qpos[im.body_qpos] = [joints[n] for n in g1.BODY_JOINTS]
        qpos[im.lh_qpos] = [joints[n] for n in g1.hand_joint_names("left")]
        qpos[im.rh_qpos] = [joints[n] for n in g1.hand_joint_names("right")]
    elif scene.init_pose == "default":
        if default_angles is None:
            raise ValueError("init_pose='default' needs the hpp default_angles")
        qpos[b : b + 3] = [0.0, 0.0, floor_z + 0.793]
        qpos[b + 3 : b + 7] = [1.0, 0.0, 0.0, 0.0]
        qpos[im.body_qpos] = np.asarray(default_angles, dtype=np.float64)
        qpos[im.lh_qpos] = 0.0
        qpos[im.rh_qpos] = 0.0
    else:
        raise ValueError(f"StubScene.init_pose={scene.init_pose!r}: 'settled' or 'default'")
    return qpos


def task_condition(task_id: str, scene: StubScene, data, box_body: int, box_init_z: float, tick: int):
    """(condition met this tick, consecutive ticks required, metrics) for a stub task; the caller adds `not fell`."""
    box = data.xpos[box_body]
    dz = float(box[2] - box_init_z)
    if task_id == "Stub/stand":
        return tick >= scene.stand_ticks, 1, {"obj_z": float(box[2]), "dist_to_goal_xy": 0.0}
    if task_id == "Stub/lift_box":
        return dz >= scene.lift_height, scene.lift_hold, {"obj_z": float(box[2]), "dist_to_goal_xy": max(0.0, -dz)}
    raise KeyError(f"unknown stub task {task_id!r}")
