"""selfbench_20261127: an episode's MuJoCo trace (sb_trace.py) drawn in Isaac Sim, frame by frame: the head camera's view
and a still third-person view. Isaac never simulates; it writes the trace's poses and renders.

    cd $SIMPLE; CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python <this> <trace.npz> <out dir> \
        --rooms livingroom=<clean.usd>,kitchen=<clean.usd> --objects <simready dl dir> [--stride 2] [--frames-max N]
-> <out>/head/%05d.png, <out>/third/%05d.png, head.mp4, third.mp4, side.mp4 (25 fps / stride), film.json

The room: the episode's clean stage, its "remove" decor hidden and, for "doors open", the furniture's doors opened
(sb_isaac.open_doors; MuJoCo will carry the door poses once the rooms are converted). The objects: their SimReady USD,
each placed at its MuJoCo body pose less its box centre (the conversion's body origin). The robot: SIMPLE's own G1 with
Dex3 USD (data/robots/g1/g1_29dof_wholebody_dex3.usd, the robot SIMPLE's Isaac renders), every link prim set to the world
pose of the MuJoCo body of the same name; the USD's fixed-joint links that MuJoCo merged away (head, logo, d435, imu,
palm, hand camera bases) follow their parent link at their authored offset. Cameras: the head camera at MuJoCo's
head_camera pose (110 deg across, as SIMPLE's), the third at the trace's still pose (THIRD_HFOV across).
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
ap.add_argument("--rooms", required=True)
ap.add_argument("--objects", required=True)
ap.add_argument("--size", default="1280,720")
ap.add_argument("--stride", type=int, default=1)
ap.add_argument("--frames-max", type=int, default=0)
ap.add_argument("--spp", type=int, default=16)
ap.add_argument("--subframes", type=int, default=2, help="path-traced frames accumulated per image")
ap.add_argument("--masks", action="store_true", help="also the robot's pixels per camera (masks.npz), for sb_film_check.py")
a = ap.parse_args()
W, H = map(int, a.size.split(","))
HEAD_HFOV, THIRD_HFOV = 110.0, 70.0
ROBOT_USD = Path(os.environ.get("SIMPLE_ROOT", "/workspace/code/locomanipulation/third_party/SIMPLE")) / (
    "data/robots/g1/g1_29dof_wholebody_dex3.usd"
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sb_isaac as SI  # noqa: E402

app = SI.boot(W, H)
import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

z = np.load(a.trace, allow_pickle=True)
e = json.loads(str(z["episode"]))
rooms = dict(kv.split("=", 1) for kv in a.rooms.split(","))
stage = SI.open_room(rooms[e["room"]], a.spp, a.subframes)
hidden = SI.hide(stage, e["remove"])
doors = SI.open_doors(stage, "/World/" + e["surface"].split("/")[1]) if e.get("needs") == "doors open" else []

# objects
objs = []
for name, asset in zip(z["obj_names"], z["obj_assets"]):
    prim, centre, _ = SI.add_asset(stage, f"/SB/{name}", SI.asset_usd(a.objects, str(asset)),
                                   "target" if name == "target" else "distractor")  # fmt: skip
    C = np.eye(4)
    C[:3, 3] = -centre
    objs.append((prim, C))

# robot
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
zero = {n: np.array(SI.world(p)).T for n, p in links.items()}  # numpy column-vector poses at the authored zero pose
names = [str(n) for n in z["body_names"]]
follow = {}  # link not in MuJoCo -> (MuJoCo parent, offset)
for p in Usd.PrimRange(robot):
    if p.IsA(UsdPhysics.FixedJoint):
        j = UsdPhysics.Joint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if b0 and b1:
            par, ch = b0[0].name, b1[0].name
            if ch not in names and par in names and ch in links:
                follow[ch] = (par, np.linalg.inv(zero[par]) @ zero[ch])
missing = sorted(set(links) - set(names) - set(follow))
for n, p in links.items():
    UsdGeom.Xformable(p).SetResetXformStack(True)
print(json.dumps(dict(links=len(links), from_mujoco=len(set(links) & set(names)), following=sorted(follow),
                      unmatched=missing, mujoco_only=sorted(set(names) - set(links)))), flush=True)  # fmt: skip

# cameras
SI.camera(stage, "/SBHead", W, H, HEAD_HFOV)
SI.camera(stage, "/SBThird", W, H, THIRD_HFOV, near=0.05)
SI.set_local(stage.GetPrimAtPath("/SBThird"), SI.gf(z["cam3_T"]))
anns = {}
for key, path in (("head", "/SBHead"), ("third", "/SBThird")):
    rp = rep.create.render_product(path, (W, H))
    anns[key] = rep.AnnotatorRegistry.get_annotator("rgb")
    anns[key].attach([rp])
    if a.masks:
        anns[key + "_seg"] = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
        anns[key + "_seg"].attach([rp])
    os.makedirs(os.path.join(a.out, key), exist_ok=True)


def write(k: int) -> None:
    for (prim, C), T in zip(objs, z["obj_T"][k]):
        SI.set_local(prim, SI.gf(T @ C))
    P = {n: SI.pose(z["body_pos"][k][i], z["body_quat"][k][i]) for i, n in enumerate(names)}
    for n, p in links.items():
        if n in P:
            SI.set_local(p, SI.gf(P[n]))
        elif n in follow:
            par, off = follow[n]
            SI.set_local(p, SI.gf(P[par] @ off))
    SI.set_local(stage.GetPrimAtPath("/SBHead"), SI.gf(z["head_T"][k]))


frames = list(range(0, len(z["t"]), a.stride))
if a.frames_max:
    frames = frames[: a.frames_max]
write(frames[0])
for _ in range(3):  # warm-up after the stage opens
    rep.orchestrator.step(rt_subframes=1)
t0 = time.time()
masks: dict = {}
for n, k in enumerate(frames):
    write(k)
    rep.orchestrator.step(rt_subframes=a.subframes)
    for key in ("head", "third"):
        Image.fromarray(np.asarray(anns[key].get_data())[..., :3]).save(os.path.join(a.out, key, f"{n:05d}.png"))
        if a.masks:
            sd = anns[key + "_seg"].get_data()
            ids = [int(i) for i, v in sd["info"]["idToLabels"].items() if v.get("class") == "robot"]
            masks.setdefault(key, []).append(np.isin(sd["data"], ids))
    if n % 20 == 0:
        print(json.dumps(dict(frame=n, of=len(frames), s_per_frame=round((time.time() - t0) / (n + 1), 2))), flush=True)
SI.put_back(hidden, doors)
if a.masks:
    np.savez_compressed(os.path.join(a.out, "masks.npz"), frames=np.array(frames), **{k: np.array(v) for k, v in masks.items()})
fps = 25.0 / a.stride
for key in ("head", "third"):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(a.out, key, "%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", os.path.join(a.out, f"{key}.mp4")], check=True)  # fmt: skip
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(a.out, "third.mp4"), "-i", os.path.join(a.out, "head.mp4"),
                "-filter_complex", "[0:v]scale=960:540[a];[1:v]scale=960:540[b];[a][b]hstack", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-crf", "20", os.path.join(a.out, "side.mp4")], check=True)  # fmt: skip
json.dump(dict(trace=a.trace, episode=e["id"], frames=len(frames), fps=fps, size=[W, H], spp=a.spp, subframes=a.subframes,
               s_per_frame=round((time.time() - t0) / len(frames), 2)), open(os.path.join(a.out, "film.json"), "w"))  # fmt: skip
print(json.dumps(dict(done=a.out, frames=len(frames), s_per_frame=round((time.time() - t0) / len(frames), 2))), flush=True)
app.close()
