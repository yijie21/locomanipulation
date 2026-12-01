"""targeted_20261130: a targeted-task trace (tg_trace_run.py) drawn in Isaac Sim, frame by frame: a close third-person camera on the hand and the
target, and the head camera. Isaac never simulates; it writes the trace's poses and renders (the sb_film.py pipeline, imports sb_isaac).

    cd $SIMPLE; CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python <this> <trace.npz> <out dir> \
        --room <clean livingroom.usd> --objects <simready dl dir> [--stride 2] [--size 960,540]
-> <out>/head/%05d.png, <out>/third/%05d.png, head.mp4, third.mp4, side.mp4, film.json

The room: the living room shell with EVERY furniture / decor prim of /World hidden (walls, floor, ceiling, windows, lights stay). The fixtures: the
episode's spec (boxes and cylinders, OmniPBR materials by the spec's material name); keys and buttons follow their MuJoCo bodies per frame. The
shelf's objects: their SimReady USD at the MuJoCo body pose less the box centre. The robot: SIMPLE's G1 USD (every link set from the trace) with its Dex3
hand links hidden and the Dex1 base and fingers (assets/dex1/meshes STL visual meshes) placed from the MuJoCo wrist and finger bodies.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("out")
ap.add_argument("--room", required=True)
ap.add_argument("--objects", required=True)
ap.add_argument("--size", default="960,540")
ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--frames-max", type=int, default=0)
ap.add_argument("--spp", type=int, default=16)
ap.add_argument("--subframes", type=int, default=2)
a = ap.parse_args()
W, H = map(int, a.size.split(","))
HEAD_HFOV, THIRD_HFOV = 100.0, 60.0
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = Path(HERE).parents[2]
ROBOT_USD = Path(os.environ.get("SIMPLE_ROOT", "/workspace/code/locomanipulation/third_party/SIMPLE")) / "data/robots/g1/g1_29dof_wholebody_dex3.usd"
DEX1 = REPO / "assets" / "dex1" / "meshes"
sys.path.insert(0, os.path.join(HERE, "..", "selfbench_20261127"))
import sb_isaac as SI  # noqa: E402

app = SI.boot(W, H)
import omni.kit.commands  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt  # noqa: E402

z = np.load(a.trace, allow_pickle=True)
e = json.loads(str(z["episode"]))
fixtures = json.loads(str(z["fixtures"]))
stage = SI.open_room(a.room, a.spp, a.subframes)
shell = "model_02ChineseStyleLivingRoom_01"
hidden = []
for c in stage.GetPrimAtPath("/World").GetChildren():  # every furniture / decor prim; the shell and any light stay
    if c.GetName() != shell and "Light" not in c.GetTypeName():
        UsdGeom.Imageable(c).MakeInvisible()
        hidden.append(c.GetName())

MATS = dict(  # name -> (diffuse, roughness, metallic)
    wood=((0.50, 0.33, 0.18), 0.45, 0.0), lacquer_white=((0.92, 0.92, 0.90), 0.12, 0.0), lacquer_black=((0.025, 0.025, 0.03), 0.10, 0.0),
    plastic_white=((0.9, 0.9, 0.88), 0.3, 0.0), plastic_red=((0.80, 0.08, 0.06), 0.25, 0.0), metal=((0.55, 0.56, 0.58), 0.35, 0.9),
    wall=((0.8, 0.8, 0.78), 0.8, 0.0), dark=((0.12, 0.12, 0.13), 0.35, 0.3), grey=((0.35, 0.35, 0.37), 0.4, 0.2))  # fmt: skip
MATP = {}


def material(name: str):
    if name in MATP:
        return MATP[name]
    path = f"/SBMat/{name}"
    omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url="OmniPBR.mdl", mtl_name="OmniPBR", mtl_path=path, select_new_prim=False)
    mat = UsdShade.Material(stage.GetPrimAtPath(path))
    sh = UsdShade.Shader(stage.GetPrimAtPath(path + "/Shader"))
    col, rough, met = MATS[name]
    sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*col))
    sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(rough)
    sh.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(met)
    MATP[name] = mat
    return mat


def bind(prim, name: str) -> None:
    UsdShade.MaterialBindingAPI(prim).Bind(material(name))


stage.DefinePrim("/SBMat", "Scope")
# fixtures
fix_prims = {}
for p in fixtures:
    if p["name"] == "wall":  # the room's own wall is there
        continue
    xf = stage.DefinePrim(f"/SBFix/{p['name']}", "Xform")
    if p["shape"] == "box":
        g = UsdGeom.Cube.Define(stage, f"/SBFix/{p['name']}/geom")
        g.CreateSizeAttr(1.0)
        UsdGeom.Xformable(g).AddScaleOp().Set(Gf.Vec3f(*(2 * np.asarray(p["size"], float))))  # MuJoCo half sizes along the body's x, y, z
    else:
        g = UsdGeom.Cylinder.Define(stage, f"/SBFix/{p['name']}/geom")
        g.CreateRadiusAttr(float(p["size"][0]))
        g.CreateHeightAttr(float(2 * p["size"][1]))
        g.CreateAxisAttr("Z")
    bind(g.GetPrim(), p["mat"] if p["mat"] in MATS else "grey")
    SI.label(xf, "fixture")
    T = SI.pose(p["pos"], p["quat"])
    SI.set_local(xf, SI.gf(T))
    if p["body"] is not None:
        fix_prims[p["body"]] = xf
fnames = [str(n) for n in z["fix_names"]]

# the shelf's objects
objs = []
for name, asset in zip(z["obj_names"], z["obj_assets"]):
    prim, centre, _ = SI.add_asset(stage, f"/SB/{name}", SI.asset_usd(a.objects, str(asset)), "target" if name == "target" else "distractor")
    C = np.eye(4)
    C[:3, 3] = -centre
    objs.append((prim, C))

# robot (SIMPLE's G1; its Dex3 hand links hidden)
robot = stage.DefinePrim("/SBRobot", "Xform")
robot.GetReferences().AddReference(str(ROBOT_USD))
SI.label(robot, "robot")
while True:
    inst = [q for q in Usd.PrimRange(robot) if q.IsInstance()]
    if not inst:
        break
    for q in inst:
        q.SetInstanceable(False)
links = {p.GetName(): p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
zero = {n: np.array(SI.world(p)).T for n, p in links.items()}
names = [str(n) for n in z["body_names"]]
follow = {}
for p in Usd.PrimRange(robot):
    if p.IsA(UsdPhysics.FixedJoint):
        j = UsdPhysics.Joint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if b0 and b1:
            par, ch = b0[0].name, b1[0].name
            if ch not in names and par in names and ch in links:
                follow[ch] = (par, np.linalg.inv(zero[par]) @ zero[ch])
for n, p in links.items():
    UsdGeom.Xformable(p).SetResetXformStack(True)
    if "_hand_" in n or n.endswith("hand_palm_link"):
        UsdGeom.Imageable(p).MakeInvisible()
for n in list(follow):  # the hands' camera / palm bases follow a hidden link: hide them too
    if "hand" in n:
        UsdGeom.Imageable(links[n]).MakeInvisible()


def stl_prim(path: str, f: Path, mat: str):
    m = trimesh.load(str(f), force="mesh")
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertices, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(m.faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(m.faces, np.int32).ravel()))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(m.vertex_normals, np.float32)))
    mesh.SetNormalsInterpolation("vertex")
    UsdGeom.Xformable(mesh).SetResetXformStack(True)
    bind(mesh.GetPrim(), mat)
    SI.label(mesh.GetPrim(), "robot")
    return mesh.GetPrim()


dex1 = {}
OFF = np.eye(4)
OFF[0, 3] = 0.0415
for side in ("left", "right"):
    dex1[side, "base"] = (stl_prim(f"/SBDex1/{side}_base", DEX1 / "Dex1_base_link.STL", "dark"), f"{side}_wrist_yaw_link", OFF)
    for i in (1, 2):
        dex1[side, i] = (stl_prim(f"/SBDex1/{side}_f{i}", DEX1 / f"Dex1_finger_link_{i}.STL", "grey"), f"{side}_dex1_finger_{i}_link", np.eye(4))
print(json.dumps(dict(links=len(links), following=sorted(follow), hidden=len(hidden), fixtures=len(fixtures), objects=len(objs))), flush=True)

# cameras
SI.camera(stage, "/SBHead", W, H, HEAD_HFOV)
SI.camera(stage, "/SBThird", W, H, THIRD_HFOV, near=0.05)
SI.set_local(stage.GetPrimAtPath("/SBThird"), SI.gf(z["cam3_T"]))
anns = {}
for key, path in (("head", "/SBHead"), ("third", "/SBThird")):
    rp = rep.create.render_product(path, (W, H))
    anns[key] = rep.AnnotatorRegistry.get_annotator("rgb")
    anns[key].attach([rp])
    os.makedirs(os.path.join(a.out, key), exist_ok=True)


def write(k: int) -> None:
    for (prim, C), T in zip(objs, z["obj_T"][k]):
        SI.set_local(prim, SI.gf(T @ C))
    for n, T in zip(fnames, z["fix_T"][k]):
        SI.set_local(fix_prims[n], SI.gf(T))
    P = {n: SI.pose(z["body_pos"][k][i], z["body_quat"][k][i]) for i, n in enumerate(names)}
    for n, p in links.items():
        if n in P:
            SI.set_local(p, SI.gf(P[n]))
        elif n in follow:
            par, off = follow[n]
            SI.set_local(p, SI.gf(P[par] @ off))
    for (_, _), (prim, body, off) in dex1.items():
        SI.set_local(prim, SI.gf(P[body] @ off))
    SI.set_local(stage.GetPrimAtPath("/SBHead"), SI.gf(z["head_T"][k]))


frames = list(range(0, len(z["t"]), a.stride))
if a.frames_max:
    frames = frames[: a.frames_max]
write(frames[0])
for _ in range(3):
    rep.orchestrator.step(rt_subframes=1)
t0 = time.time()
for n, k in enumerate(frames):
    write(k)
    rep.orchestrator.step(rt_subframes=a.subframes)
    for key in ("head", "third"):
        Image.fromarray(np.asarray(anns[key].get_data())[..., :3]).save(os.path.join(a.out, key, f"{n:05d}.png"))
    if n % 40 == 0:
        print(json.dumps(dict(frame=n, of=len(frames), s_per_frame=round((time.time() - t0) / (n + 1), 2))), flush=True)
fps = 25.0 / a.stride
for key in ("head", "third"):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(a.out, key, "%05d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", os.path.join(a.out, f"{key}.mp4")], check=True)  # fmt: skip
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(a.out, "third.mp4"), "-i", os.path.join(a.out, "head.mp4"), "-filter_complex",
                "[0:v]scale=960:540[a];[1:v]scale=960:540[b];[a][b]hstack", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                os.path.join(a.out, "side.mp4")], check=True)  # fmt: skip
json.dump(dict(trace=a.trace, episode=e["id"], frames=len(frames), fps=fps, size=[W, H], spp=a.spp, subframes=a.subframes,
               s_per_frame=round((time.time() - t0) / len(frames), 2)), open(os.path.join(a.out, "film.json"), "w"))
print(json.dumps(dict(done=a.out, frames=len(frames))), flush=True)
app.close()
