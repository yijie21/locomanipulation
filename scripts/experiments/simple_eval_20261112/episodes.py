"""SIMPLE's released evaluation episodes rebuilt as MuJoCo scenes for ScaleBFM (2026-11-12).

Each episode of `USC-PSI-Lab/psi-data` simple-eval stores its layout: the table slab, the target and the distractors with
their poses, the robot's start. `build` writes that layout as a scene directory the ScaleBFM runtime loads
(scene_locomani.xml, scene_meta.json), with SIMPLE's own robot (G1 with Dex3 hands), object and table contact settings and
solver options (third_party/SIMPLE/src/simple/engines/mujoco.py), and SIMPLE's head camera on the torso. `lifted` is SIMPLE's success check for the pick tasks.

    python episodes.py XMovePickTeleop        # lists the task's 30 episodes
    python episodes.py --floor outputs/scene/simple_g1_sonic   # SIMPLE's robot on an empty floor (self model data)
"""

import glob
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

try:  # every episode is a scene of its own, ~180 MB compiled: keep them out of the runtime's model cache (an unwritable
    import locomani.paths as _paths  # cache makes runtime.load_model compile without saving)

    _paths.MJB_CACHE = "/dev/null/no_model_cache"
except ImportError:  # listing episodes needs no runtime
    pass

REPO = Path(__file__).resolve().parents[3]
SIMPLE = Path(os.environ.get("SIMPLE_ROOT", "/workspace/code/locomanipulation/third_party/SIMPLE"))
OUT = Path(os.environ.get("SIMPLE_EVAL_OUT", REPO / "outputs" / "simple_eval_20261112"))
ROBOT = SIMPLE / "data" / "robots" / "g1_sonic"
# SIMPLE_LEVELS (2026-11-24, selfmodel_s_20261124): more folders after the three test levels, e.g. "0,1,2,3,4" with
# dr-level-3 and dr-level-4 linked to SIMPLE's unused "hard-old" and "hard" episodes in a development tree
# (SIMPLE_EVAL_OUT): their positions 30-49 then name themselves L3_e*, L4_e* as every step expects (level * 10 + index)
LEVELS = tuple(os.environ.get("SIMPLE_LEVELS", "0,1,2").split(","))
OBJ_PULL = (
    -9.81 * 0.1
)  # N on every object besides its weight (SIMPLE's "pseudo gravity"; a 0.1 kg object weighs double)
# m; XMoveBendPickTeleop's last version (eef474f^, 2026-08-27) tests reward >= 0.8 of its 0.1 m lift, the others 0.9
LIFT = {"XMovePickTeleop": 0.09, "XMoveBendPickTeleop": 0.08, "BendPickMP": 0.09, "TabletopGraspMP": 0.018}
LIFT["BendPickTeleop"] = 0.08  # 2026-11-29: its reward >= 0.8 of the 0.1 m lift (g1_wholebody_bend_pick_teleop.py)

# 2026-11-29 (simple_newtasks_20261129): BendPickAndPlaceTeleop's pick_lifted (the object rose 5 cm); its success is the place check
# (simple_bench.py: SIMPLE's check_object_in_container / check_hand_object_contact), not this
LIFT["BendPickAndPlaceTeleop"] = 0.05


AMO_PELVIS = (
    0.785  # m, engines/mujoco.py: the ground lies this far under the AMO robot's layout height (robots/g1_wholebody.py)
)
RES = {"graspnet1b": "graspnet", "objects": "objects"}  # an asset's res_id -> its folder under data/assets
HEAD_CAM = "head"
HEAD_CAM_POS = [0.05366004 + 0.0039635, 0.01752999, 0.4738702 - 0.044]  # in torso_link
HEAD_CAM_QUAT = [0.91496, 0.0, 0.40355, 0.0]  # the camera's x forward, z up frame in torso_link
HEAD_CAM_WH = (640, 360)
HEAD_CAM_FOVY = float(np.degrees(2 * np.arctan(np.tan(np.radians(110) / 2) * 360 / 640)))  # 110 deg across the width


def episodes(task: str) -> list[dict]:
    """The task's evaluation episodes, 10 per randomisation level: dict(task, level, index, cfg)."""
    out = []
    for lv in LEVELS:
        (f,) = glob.glob(str(OUT / "x" / task / "*" / f"dr-level-{lv}" / "meta" / "episodes.jsonl"))
        for line in open(f):
            e = json.loads(line)
            c = e["environment_config"]
            out.append(dict(task=task, level=lv, index=e["episode_index"], instruction=e["tasks"][0],
                            cfg=json.loads(c) if isinstance(c, str) else c))  # fmt: skip
    return out


def robot_spec() -> mujoco.MjSpec:
    """SIMPLE's robot (G1 with Dex3 hands) with its solver options, hand contacts and head camera, on a ground plane.
    The head camera is also named `head_camera`, the name selfwm_20261029/env.py's Env renders from."""
    spec = mujoco.MjSpec.from_file(str(ROBOT / "g1_29dof_with_hand.xml"))
    spec.meshdir = str(ROBOT / "meshes")
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 2
    for g in spec.geoms:  # SIMPLE: the hands' contacts are made stiffer
        if "hand" in (g.name or g.meshname):
            g.solimp[:3] = [0.9, 0.99, 0.0001]
            g.solref[:2] = [0.005, 1]
    q = np.zeros(4)  # SIMPLE's head camera (engines/mujoco.py, mount eye_in_head): on the torso, pitched down 47.6 deg
    mujoco.mju_mulQuat(q, np.array(HEAD_CAM_QUAT), np.array([0.5, 0.5, -0.5, -0.5]))
    for name in (HEAD_CAM, "head_camera"):
        spec.body("torso_link").add_camera(name=name, pos=HEAD_CAM_POS, quat=q, fovy=HEAD_CAM_FOVY)
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1],
                            friction=[1.0, 0.005, 0.0001], rgba=[0.75, 0.75, 0.72, 1])  # fmt: skip
    return spec


def write_scene(spec: mujoco.MjSpec, out: Path, meta: dict) -> None:
    spec.compile()
    for name, text in (("scene_locomani.xml", spec.to_xml()), ("scene_meta.json", json.dumps(meta))):
        tmp = out / f"{name}.{os.getpid()}.tmp"  # two runs building the same scene: never leave a half-written file
        tmp.write_text(text)
        os.replace(tmp, out / name)


def floor(out: Path) -> Path:
    """SIMPLE's robot on an empty floor: the scene the self model's data is recorded in (REACH_SCENE_DIR)."""
    out.mkdir(parents=True, exist_ok=True)
    write_scene(robot_spec(), out, dict(surfaces={}, objects={}, simple=dict(floor=True)))
    return out


def build(ep: dict, out: Path | None = None) -> dict:
    """Write the episode's scene; -> dict(dir, start xy, start yaw, target body, objects, table top)."""
    cfg = ep["cfg"]
    out = out or OUT / "scene" / f"{ep['task']}_L{ep['level']}_e{ep['index']}"
    out.mkdir(parents=True, exist_ok=True)
    spec = robot_spec()
    w = spec.worldbody
    info = dict(dir=str(out), objects={}, tables={})
    looks = set()
    lift = 0.0
    if cfg["robot_cfg"]["uid"] != "g1_sonic":  # SIMPLE's AMO tasks put the table top at z 0 and the ground below it
        t, r = cfg["layout"]["actors"]["table"], cfg["dr_state_dict"]["spatial"][cfg["robot_cfg"]["uid"]]
        lift = AMO_PELVIS - r["position"][2] - (t["pose"]["position"][2] + 0.5 * t["size"][2])
    info["lift"] = lift
    for key, a in cfg["layout"]["actors"].items():
        pos, quat = list(a["pose"]["position"]), a["pose"]["quaternion"]
        pos[2] += lift
        if a.get("uid") == "box":  # a table: a slab
            b = w.add_body(name=key, pos=pos, quat=quat)
            b.add_geom(name=f"{key}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=0.5 * np.array(a["size"]), condim=6,
                       friction=[2, 0.04, 0.0005], priority=10, rgba=[0.72, 0.6, 0.42, 1])  # fmt: skip
            info["tables"][key] = dict(top=pos[2] + 0.5 * a["size"][2], pos=pos, size=a["size"], quat=quat)
        elif "asset" in a and a["asset"].get("res_id") in RES:  # an object, or the basket things are placed in
            label, uid = a["asset"]["label"], int(a["asset"]["uid"])
            models = SIMPLE / "data/assets" / RES[a["asset"]["res_id"]] / "models" / f"{uid:03d}" / "coacd_0.05"
            pieces = sorted(glob.glob(str(models / "*.obj")))
            assert pieces, f"no collision pieces for object {uid}"
            b = w.add_body(name=label, pos=pos, quat=quat)
            look = OUT / "visual" / f"{RES[a['asset']['res_id']]}_{uid:03d}"  # visuals.py: what the camera sees
            if look.with_suffix(".obj").exists() and f"{label}_look" not in looks:
                looks.add(f"{label}_look")
                spec.add_mesh(name=f"{label}_look", file=str(look.with_suffix(".obj")))
                spec.add_texture(
                    name=f"{label}_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(look.with_suffix(".png"))
                )
                mat = spec.add_material(name=f"{label}_mat")
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{label}_tex"
            seen = f"{label}_look" in looks
            if seen:
                b.add_geom(name=f"{label}_look", meshname=f"{label}_look", type=mujoco.mjtGeom.mjGEOM_MESH, density=0,
                           contype=0, conaffinity=0, group=1, material=f"{label}_mat")  # fmt: skip
            for i, f in enumerate(pieces):
                spec.add_mesh(name=f"{label}_mesh_convex{i}", file=f)
                b.add_geom(name=f"{label}_convex_{i}", meshname=f"{label}_mesh_convex{i}", type=mujoco.mjtGeom.mjGEOM_MESH,
                           condim=4, mass=0.1 / len(pieces), friction=[0.8, 0.05, 0.005], solref=[0.005, 2],
                           group=3 if seen else 0, rgba=[0.55, 0.55, 0.55, 1])  # fmt: skip
            b.add_freejoint(name=f"{label}_joint")
            info["objects"][key] = dict(body=label, uid=uid, pos=pos, quat=quat)
        elif key == cfg["robot_cfg"]["uid"] or "robot" in key:
            info["start"] = dict(xy=pos[:2], quat=quat)
        else:
            info.setdefault("skipped", []).append(key)
    if "start" not in info:
        s = cfg["dr_state_dict"]["spatial"][cfg["robot_cfg"]["uid"]]
        info["start"] = dict(xy=s["position"][:2], quat=s["quaternion"])
    q = info["start"]["quat"]
    info["start"]["yaw"] = float(2 * np.arctan2(q[3], q[0]))
    info["target"] = info["objects"]["target"]["body"]
    write_scene(spec, out, dict(surfaces={}, objects={}, simple=info))
    return info


def pull_objects(m: mujoco.MjModel, d: mujoco.MjData, info: dict) -> None:
    """SIMPLE's extra downward force on every object; call after each reset (a reset clears it)."""
    for o in info["objects"].values():
        d.xfrc_applied[m.body(o["body"]).id, 2] = OBJ_PULL


def lifted(task: str, z0: float, z: float) -> bool:
    """SIMPLE's pick success: the target's body origin rose by the task's lift."""
    return z - z0 >= LIFT[task]


if __name__ == "__main__":
    if sys.argv[1] == "--floor":  # python episodes.py --floor DIR: the self model's data scene
        print(floor(Path(sys.argv[2])))
        sys.exit(0)
    for e in episodes(sys.argv[1]):
        i = build(e)
        t = i["objects"]["target"]
        print(e["level"], e["index"], e["instruction"], "| start", np.round(i["start"]["xy"], 2), round(i["start"]["yaw"], 2),
              "| target", t["body"], np.round(t["pos"], 2), "| tables", {k: round(v["top"], 2) for k, v in i["tables"].items()},
              "| skipped", i.get("skipped"))  # fmt: skip
