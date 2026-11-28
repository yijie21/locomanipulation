"""selfbench_20261127: the Isaac Sim half shared by the first-look renders (sb_render_look.py) and the episode films
(sb_film.py). Isaac only draws: physics is MuJoCo's, and no rigid body of the stage is ever simulated here.

Call `boot` first (it starts Kit; every pxr / omni import below happens after it, inside the functions).
Pitfalls these functions settle (memory simready-isaac-render-pitfalls):
- SimReady shaders name ../source_assets/OmniPBR.mdl, missing from the download: repointed to Kit's own OmniPBR.mdl,
  else RTX draws them grey; their PhysX variant is switched off, else the replicator steps make tall ones fall over;
- physics never plays (/app/player/playSimulations off), so the doors, the robot and the objects stay where written;
- our own camera prims at the stage root (replicator's land under /Replicator); path tracing, set after each stage
  opens (a stage's render settings replace it), and a few warm-up frames after it opens (door poses were stale).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

STATE = {}


def boot(width: int, height: int):
    """Kit, headless, with omni.kit.scripting excluded (the downloaded rooms carry scripting hooks)."""
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": width, "height": height,
                         "extra_args": ["--/app/extensions/excluded/0=omni.kit.scripting",
                                        "--/log/outputStreamLevel=error"]})  # fmt: skip
    import omni.kit.app

    if omni.kit.app.get_app().get_extension_manager().is_extension_enabled("omni.kit.scripting"):
        print(json.dumps(dict(error="omni.kit.scripting is enabled; stopping")), flush=True)
        app.close()
        sys.exit(2)
    STATE["app"] = app
    return app


def open_room(usd: str, spp: int = 16, frames: int = 4):
    """Open a clean room stage; physics off, path traced. -> the stage."""
    import carb.settings
    import omni.usd
    from isaacsim.core.utils.stage import is_stage_loading

    app, ctx = STATE["app"], omni.usd.get_context()
    ctx.open_stage(usd)
    for _ in range(30):
        app.update()
    while is_stage_loading():
        app.update()
    st = carb.settings.get_settings()
    st.set("/app/player/playSimulations", False)
    path_traced(spp, frames)
    return ctx.get_stage()


def path_traced(spp: int, frames: int) -> None:
    import carb.settings

    st = carb.settings.get_settings()
    st.set("/rtx/rendermode", "PathTracing")
    st.set("/rtx/pathtracing/spp", spp)
    st.set("/rtx/pathtracing/totalSpp", spp * frames)
    st.set("/rtx/pathtracing/optixDenoiser/enabled", True)


def world(prim):
    from pxr import Usd, UsdGeom

    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def set_local(prim, M) -> None:
    from pxr import UsdGeom

    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(M)


def set_world(prim, M) -> None:
    from pxr import Gf, Sdf

    parent = world(prim.GetParent()) if prim.GetParent().GetPath() != Sdf.Path.absoluteRootPath else Gf.Matrix4d(1)
    set_local(prim, M * parent.GetInverse())


def gf(T: np.ndarray):
    """A 4x4 numpy pose (column vectors) as a USD matrix (row vectors)."""
    from pxr import Gf

    return Gf.Matrix4d(*np.asarray(T, float).T.ravel().tolist())


def pose(p, q) -> np.ndarray:
    """4x4 from a position and a MuJoCo (w, x, y, z) quaternion."""
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def hide(stage, paths) -> list:
    from pxr import UsdGeom

    out = []
    for pth in paths:
        p = stage.GetPrimAtPath(pth)
        if p.IsValid():
            UsdGeom.Imageable(p).MakeInvisible()
            out.append(p)
    return out


def open_doors(stage, furniture: str) -> list:
    """Every revolute joint whose moving body is a part of that furniture (fridge doors, lattice doors) turned to 90 % of
    its widest limit about the joint's own axis and anchor; -> [(prim, old local matrix)] to put back."""
    from pxr import Gf, UsdGeom, UsdPhysics

    saved = []
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.RevoluteJoint):
            continue
        j = UsdPhysics.RevoluteJoint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b1 or not str(b1[0]).startswith(furniture + "/"):
            continue
        lo, hi = j.GetLowerLimitAttr().Get() or 0.0, j.GetUpperLimitAttr().Get() or 0.0
        ang = 0.9 * (lo if abs(lo) > abs(hi) else hi)
        B0 = world(stage.GetPrimAtPath(b0[0])) if b0 else Gf.Matrix4d(1)
        anchor = B0.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
        axis_local = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[str(j.GetAxisAttr().Get())]
        axis = B0.TransformDir(Gf.Rotation(j.GetLocalRot0Attr().Get()).TransformDir(axis_local)).GetNormalized()
        door = stage.GetPrimAtPath(b1[0])
        old = UsdGeom.Xformable(door).GetLocalTransformation()
        G = (Gf.Matrix4d().SetTranslate(-anchor) * Gf.Matrix4d().SetRotate(Gf.Rotation(axis, ang))
             * Gf.Matrix4d().SetTranslate(anchor))  # fmt: skip
        set_world(door, world(door) * G)
        saved.append((door, old))
    return saved


def put_back(hidden: list, doors: list) -> None:
    from pxr import UsdGeom

    for p in hidden:
        UsdGeom.Imageable(p).MakeVisible()
    for door, old in doors:
        set_local(door, old)


def asset_usd(objects_dir: str, asset: str) -> str:
    d = Path(objects_dir) / asset / "simready_usd"
    return str(next(iter(sorted(d.glob("sm_*.usd")) or sorted(d.glob("*.usd*")))))


def fix_materials(prim) -> int:
    """Un-instance the asset, then repoint every ../source_assets/<x>.mdl to the bare <x>.mdl (Kit's MDL library)."""
    from pxr import Sdf, Usd

    while True:
        inst = [q for q in Usd.PrimRange(prim) if q.IsInstance()]
        if not inst:
            break
        for q in inst:
            q.SetInstanceable(False)
    n = 0
    for q in Usd.PrimRange(prim):
        at = q.GetAttribute("info:mdl:sourceAsset")
        v = at.Get() if at else None
        if v is not None and "source_assets/" in v.path:
            at.Set(Sdf.AssetPath(os.path.basename(v.path)))
            n += 1
    return n


def label_(prim, label: str) -> None:
    try:
        from isaacsim.core.utils.semantics import add_update_semantics
    except ImportError:  # older layout
        from omni.isaac.core.utils.semantics import add_update_semantics
    add_update_semantics(prim, label)


label = label_


def add_asset(stage, path: str, usd: str, label: str | None = None):
    """A SimReady asset referenced at `path`, physics variants off, materials fixed, semantics labelled. -> (prim, the
    centre of its bounding box in its own frame: the origin of the MuJoCo conversion's body, mj/<asset>/all.obj)."""
    from pxr import Usd, UsdGeom

    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(usd)
    for vs in ("PhysX", "MuJoCo", "Newton"):
        if prim.GetVariantSets().HasVariantSet(vs):
            prim.GetVariantSet(vs).SetVariantSelection("Disabled")
    fix_materials(prim)
    if label:
        label_(prim, label)
    set_local(prim, gf(np.eye(4)))
    r = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(
        prim).ComputeAlignedRange()  # fmt: skip
    lo, hi = np.array(r.GetMin()), np.array(r.GetMax())
    return prim, (lo + hi) / 2, lo


def rest_pose(centre: np.ndarray, lo: np.ndarray, xy, yaw: float, z: float) -> np.ndarray:
    """The asset frame's world pose for an episode's placement: its box centre over xy, turned by yaw, its bottom 2 mm
    over the surface at z (sb_place's convention)."""
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [xy[0], xy[1], z + 0.002 + (centre[2] - lo[2])]  # the box centre's height
    C = np.eye(4)
    C[:3, 3] = -centre
    return T @ C


def camera(stage, path: str, width: int, height: int, hfov_deg: float, near: float = 0.02):
    from pxr import Gf, UsdGeom

    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr((20.955 / 2) / math.tan(math.radians(hfov_deg / 2)))
    cam.CreateHorizontalApertureAttr(20.955)
    cam.CreateVerticalApertureAttr(20.955 * height / width)
    cam.CreateClippingRangeAttr(Gf.Vec2f(near, 100.0))
    return cam


def look_at(pos, aim) -> np.ndarray:
    """4x4 camera pose (USD and MuJoCo cameras both look along their -z with +y up), no roll."""
    f = np.asarray(aim, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, np.cross(right, f), -f, pos
    return T
