"""selfbench_20261127: each episode's first look through the G1 head camera, rendered in Isaac Sim (no physics), with the
target's visible share (the "one look" rule needs the target in view and not hidden behind furniture).

    cd $SIMPLE; CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python <this> <episodes.jsonl> <out dir> \
        --rooms livingroom=<clean.usd>,kitchen=<clean.usd> --floors <surfaces dir> --objects <simready dl dir>

Per episode, on the room's clean stage (usd_clean: scripting hooks removed; omni.kit.scripting excluded at startup):
  - the decor the episode clears (its "remove" list) hidden; for "doors open", every revolute joint whose moving body is a
    part of that furniture (its doors) turned to 90 % of its widest limit about the joint's own axis and anchor;
  - the target and its distractors referenced from their SimReady USD files, turned by their yaw, their bounding box's bottom
    centre on the surface at the episode's xy (resting pose not simulated: a visibility check, not the benchmark's scene);
  - a camera where the head camera is at the start: 1.25 m over the floor at the start xy, heading the start yaw, pitched down
    47.6 deg, 640 x 360, 110 deg across (SIMPLE's g1 head camera: episodes.py HEAD_CAM_*);
  - one RGB-D render with semantic labels (target, distractor), the target's visible pixels; then the room and the
    distractors hidden, the target's unoccluded pixels. Visible share = visible / unoccluded.
Then everything put back. One PNG per episode and one JSON line each.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("episodes")
ap.add_argument("out")
ap.add_argument("--rooms", required=True)
ap.add_argument("--floors", required=True)
ap.add_argument("--objects", required=True)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--subframes", type=int, default=4, help="path-traced frames per render, 16 samples each")
ap.add_argument("--debug", action="store_true")
a = ap.parse_args()
W, H, HFOV, CAM_H, PITCH = 1280, 720, 110.0, 1.25, -47.6  # user 2026-11-27: 1280 x 720 (targets ~12 px wide at 640 x 360)
os.makedirs(a.out, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "width": W, "height": H,
                     "extra_args": ["--/app/extensions/excluded/0=omni.kit.scripting", "--/log/outputStreamLevel=error"]})  # fmt: skip

import carb.settings  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: E402

if omni.kit.app.get_app().get_extension_manager().is_extension_enabled("omni.kit.scripting"):
    print(json.dumps(dict(error="omni.kit.scripting is enabled; stopping")), flush=True)
    app.close()
    sys.exit(2)
try:
    from isaacsim.core.utils.semantics import add_update_semantics
except ImportError:  # older layout
    from omni.isaac.core.utils.semantics import add_update_semantics
from isaacsim.core.utils.stage import is_stage_loading  # noqa: E402

rooms = dict(kv.split("=", 1) for kv in a.rooms.split(","))
floors = {r: float(np.load(Path(a.floors) / f"floor_{r}.npz")["floor_z"]) for r in rooms}
eps = [json.loads(line) for line in open(a.episodes)]
if a.limit:
    eps = eps[: a.limit]
ctx = omni.usd.get_context()
focal = (20.955 / 2) / math.tan(math.radians(HFOV / 2))


def asset_usd(asset: str) -> str:
    d = Path(a.objects) / asset / "simready_usd"
    return str(next(iter(sorted(d.glob("sm_*.usd")) or sorted(d.glob("*.usd*")))))


def world(prim) -> Gf.Matrix4d:
    return UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def set_world(prim, M: Gf.Matrix4d) -> None:
    parent = world(prim.GetParent()) if prim.GetParent().GetPath() != Sdf.Path.absoluteRootPath else Gf.Matrix4d(1)
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(M * parent.GetInverse())


def open_doors(stage, furniture: str) -> list:
    """Turn the furniture's door joints open; -> [(prim, old local matrix)] to put back."""
    saved = []
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.RevoluteJoint):
            continue
        j = UsdPhysics.RevoluteJoint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b1 or not str(b1[0]).startswith(
            furniture + "/"
        ):  # every hinged part of that furniture (fridge doors, lattice doors)
            continue
        lo, hi = j.GetLowerLimitAttr().Get() or 0.0, j.GetUpperLimitAttr().Get() or 0.0
        ang = 0.9 * (lo if abs(lo) > abs(hi) else hi)
        body0 = stage.GetPrimAtPath(b0[0]) if b0 else stage.GetPseudoRoot()
        B0 = world(body0) if b0 else Gf.Matrix4d(1)
        anchor = B0.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
        q = j.GetLocalRot0Attr().Get()
        axis_local = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[
            str(j.GetAxisAttr().Get())
        ]
        axis = B0.TransformDir(Gf.Rotation(q).TransformDir(axis_local)).GetNormalized()
        door = stage.GetPrimAtPath(b1[0])
        old = UsdGeom.Xformable(door).GetLocalTransformation()
        G = (
            Gf.Matrix4d().SetTranslate(-anchor)
            * Gf.Matrix4d().SetRotate(Gf.Rotation(axis, ang))
            * Gf.Matrix4d().SetTranslate(anchor)
        )
        set_world(door, world(door) * G)
        saved.append((door, old))
    return saved


def fix_materials(prim) -> int:
    """SimReady's shaders name their MDL as ../source_assets/OmniPBR.mdl, a folder the download left out, and RTX draws
    such a material grey. Point them at the same module by its bare name, which Kit's own MDL library (omni/mdl/core)
    resolves; the textures are in the download. The geometry is instanced, so its instances are made editable first."""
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


def place(stage, path: str, asset: str, xy, yaw: float, z: float, label: str):
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(asset_usd(asset))
    for vs in ("PhysX", "MuJoCo", "Newton"):  # pictures only: no rigid body of the asset may move (MuJoCo does that)
        if prim.GetVariantSets().HasVariantSet(vs):
            prim.GetVariantSet(vs).SetVariantSelection("Disabled")
    fix_materials(prim)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    c = (r.GetMin() + r.GetMax()) / 2
    R = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw)))
    M = (
        Gf.Matrix4d().SetTranslate(Gf.Vec3d(-c[0], -c[1], -r.GetMin()[2]))
        * R
        * Gf.Matrix4d().SetTranslate(Gf.Vec3d(xy[0], xy[1], z + 0.002))
    )
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(M)
    add_update_semantics(prim, label)
    return prim


rgb = rep.AnnotatorRegistry.get_annotator("rgb")
seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
bbox = rep.AnnotatorRegistry.get_annotator(
    "bounding_box_2d_loose"
)  # the whole box, occluded parts too, and occlusionRatio


def path_traced() -> None:
    """Path traced (the real-time mode streaks after every camera jump); set after each stage opens, as a stage's own
    render settings replace it."""
    st = carb.settings.get_settings()
    st.set("/rtx/rendermode", "PathTracing")
    st.set("/rtx/pathtracing/spp", 16)
    st.set("/rtx/pathtracing/totalSpp", 16 * a.subframes)
    st.set("/rtx/pathtracing/optixDenoiser/enabled", True)


def target_box() -> dict | None:
    d = bbox.get_data()
    labels = d["info"]["idToLabels"]
    for r in d["data"]:
        if labels.get(str(int(r["semanticId"])), {}).get("class") == "target":
            x0, y0, x1, y1 = int(r["x_min"]), int(r["y_min"]), int(r["x_max"]), int(r["y_max"])
            clipped = x0 <= 0 or y0 <= 0 or x1 >= W - 1 or y1 >= H - 1
            return dict(box=[x0, y0, x1, y1], occluded=round(float(r["occlusionRatio"]), 3), clipped=bool(clipped))
    return None


CAM = "/SBCam"  # our own camera at the stage root, outside /World (hidden for the target-only render)


def set_cam(stage, pos, aim) -> None:
    """USD camera at pos looking at aim (it looks along its -z with +y up), no roll."""
    f = Gf.Vec3d(*aim) - Gf.Vec3d(*pos)
    f.Normalize()
    right = Gf.Cross(f, Gf.Vec3d(0, 0, 1)).GetNormalized()
    up = Gf.Cross(right, f)
    M = Gf.Matrix4d(
        right[0], right[1], right[2], 0, up[0], up[1], up[2], 0, -f[0], -f[1], -f[2], 0, pos[0], pos[1], pos[2], 1
    )
    x = UsdGeom.Xformable(stage.GetPrimAtPath(CAM))
    x.ClearXformOpOrder()
    x.AddTransformOp().Set(M)


def target_px() -> int:
    d = seg.get_data()
    ids = [int(k) for k, v in d["info"]["idToLabels"].items() if v.get("class") == "target"]
    return int(np.isin(d["data"], ids).sum()) if ids else 0


current = None
for e in sorted(eps, key=lambda e: e["room"]):
    if e["room"] != current:
        ctx.open_stage(rooms[e["room"]])
        for _ in range(30):
            app.update()
        while is_stage_loading():
            app.update()
        current = e["room"]
        stage = ctx.get_stage()
        cam = UsdGeom.Camera.Define(stage, CAM)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(20.955)
        cam.CreateVerticalApertureAttr(20.955 * H / W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 100.0))
        rp = rep.create.render_product(CAM, (W, H))
        for ann in (rgb, seg, bbox):
            try:
                ann.detach()
            except Exception:  # not attached yet (the first room)
                pass
            ann.attach([rp])
        path_traced()
        for _ in range(3):  # warm-up after a stage opens: its first renders do not yet show transform edits
            rep.orchestrator.step(rt_subframes=1)
    t0 = time.time()
    hidden = []
    for pth in e["remove"]:
        p = stage.GetPrimAtPath(pth)
        if p.IsValid():
            UsdGeom.Imageable(p).MakeInvisible()
            hidden.append(p)
    doors = open_doors(stage, "/World/" + e["surface"].split("/")[1]) if e.get("needs") == "doors open" else []
    root = stage.DefinePrim("/SB", "Xform")
    tgt = place(stage, "/SB/target", e["target"]["asset"], e["target"]["xy"], e["target"]["yaw"],
                e["target"].get("z", e["surface_z"]), "target")  # fmt: skip
    dis = [
        place(stage, f"/SB/d{k}", d["asset"], d["xy"], d["yaw"], d.get("z", e["surface_z"]), "distractor")
        for k, d in enumerate(e["distractors"])
    ]
    fz = floors[e["room"]]
    sx, sy = e["start"]["xy"]
    yaw, p = e["start"]["yaw"], math.radians(PITCH)
    pos = (sx, sy, fz + CAM_H)
    aim = (sx + math.cos(yaw) * math.cos(p), sy + math.sin(yaw) * math.cos(p), fz + CAM_H + math.sin(p))
    set_cam(stage, pos, aim)
    rep.orchestrator.step(rt_subframes=1)  # warm-up: right after the edits a render can still show the previous state
    rep.orchestrator.step(rt_subframes=a.subframes)
    img = np.asarray(rgb.get_data())[..., :3]
    vis = target_px()
    if a.debug:
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        rr = cache.ComputeWorldBound(tgt).ComputeAlignedRange()
        print(
            "DEBUG target bbox",
            [round(v, 3) for v in rr.GetMin()],
            [round(v, 3) for v in rr.GetMax()],
            "labels",
            seg.get_data()["info"]["idToLabels"],
            flush=True,
        )
    Image.fromarray(img).save(os.path.join(a.out, f"{e['id']}.png"))
    box = target_box()
    stage.RemovePrim("/SB")
    for p_ in hidden:
        UsdGeom.Imageable(p_).MakeVisible()
    for door, old in doors:
        x = UsdGeom.Xformable(door)
        x.ClearXformOpOrder()
        x.AddTransformOp().Set(old)
    print(json.dumps(dict(id=e["id"], band=e["band"], room=e["room"], surface=e["surface"], target=e["target"]["asset"],
                          visible_px=vis, in_view=box is not None, box=box and box["box"], clipped=box and box["clipped"],
                          occluded=box and box["occluded"],
                          doors_opened=len(doors), render_s=round(time.time() - t0, 2))), flush=True)  # fmt: skip
app.close()
