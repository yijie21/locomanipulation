"""selfbench_20261127: the first look the robot gets in a SelfBench episode -- the head camera's colour image and depth, drawn
by Isaac Sim from the episode's MuJoCo state at the look (sb_lookstate.py), 1280 x 720, path traced.

    cd $SIMPLE; CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python <this> <look_state dir> <out dir> \
        --rooms livingroom=<clean.usd>,kitchen=<clean.usd> --objects <simready dl dir>
-> <out>/<name>.png (colour), <name>.npz: depth (m, distance to the image plane, float32), hfov_deg, head_T (the camera's pose
   in the room's frame; it looks along its -z with +y up), z_shift (the MuJoCo scene's), truth_mask (the target's pixels
   from Isaac's semantic labels: for checking the robot's own segmentation afterwards, never given to it).
The room as sb_render_look.py draws it (decor the episode clears hidden; doors opened if the surface needs it), the objects
at their MuJoCo poses less their box centre, SIMPLE's G1 + Dex3 USD posed link by link from the MuJoCo bodies (sb_film.py).
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("states")
ap.add_argument("out")
ap.add_argument("--rooms", required=True)
ap.add_argument("--objects", required=True)
ap.add_argument("--spp", type=int, default=16)
ap.add_argument("--subframes", type=int, default=4)
ap.add_argument("--only", default="", help="names starting with this")
a = ap.parse_args()
W, H, HFOV = 1280, 720, 110.0
ROBOT_USD = Path(os.environ.get("SIMPLE_ROOT", "/workspace/code/locomanipulation/third_party/SIMPLE")) / (
    "data/robots/g1/g1_29dof_wholebody_dex3.usd"
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sb_isaac as SI  # noqa: E402

app = SI.boot(W, H)
import omni.replicator.core as rep  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

os.makedirs(a.out, exist_ok=True)
rooms = dict(kv.split("=", 1) for kv in a.rooms.split(","))
files = sorted(f for f in glob.glob(os.path.join(a.states, "*.npz")) if os.path.basename(f).startswith(a.only))
by_room: dict = {}
for f in files:
    e = json.loads(str(np.load(f, allow_pickle=True)["episode"]))
    by_room.setdefault(e["room"], []).append(f)


def add_robot(stage, names):
    robot = stage.DefinePrim("/SBRobot", "Xform")
    robot.GetReferences().AddReference(str(ROBOT_USD))
    SI.label_(robot, "robot")
    while True:
        inst = [q for q in Usd.PrimRange(robot) if q.IsInstance()]
        if not inst:
            break
        for q in inst:
            q.SetInstanceable(False)
    links = {p.GetName(): p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    zero = {n: np.array(SI.world(p)).T for n, p in links.items()}
    follow = {}
    for p in Usd.PrimRange(robot):
        if p.IsA(UsdPhysics.FixedJoint):
            j = UsdPhysics.Joint(p)
            b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            if b0 and b1 and b1[0].name not in names and b0[0].name in names and b1[0].name in links:
                follow[b1[0].name] = (b0[0].name, np.linalg.inv(zero[b0[0].name]) @ zero[b1[0].name])
    for p in links.values():
        UsdGeom.Xformable(p).SetResetXformStack(True)
    return links, follow


done = 0
for room, fs in by_room.items():
    stage = SI.open_room(rooms[room], a.spp, a.subframes)
    SI.camera(stage, "/SBHead", W, H, HFOV)
    rp = rep.create.render_product("/SBHead", (W, H))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    seg = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
    for ann in (rgb, dep, seg):
        ann.attach([rp])
    robot = None
    for f in fs:
        z = np.load(f, allow_pickle=True)
        e = json.loads(str(z["episode"]))
        name = str(z["name"])
        names = [str(n) for n in z["body_names"]]
        if robot is None:
            robot = add_robot(stage, names)
        links, follow = robot
        hidden = SI.hide(stage, e["remove"])
        doors = SI.open_doors(stage, "/World/" + e["surface"].split("/")[1]) if e.get("needs") == "doors open" else []
        objs = []
        for n, asset, T in zip(z["obj_names"], z["obj_assets"], z["obj_T"][0]):
            prim, centre, _ = SI.add_asset(stage, f"/SB/{n}", SI.asset_usd(a.objects, str(asset)),
                                           "target" if n == "target" else "distractor")  # fmt: skip
            C = np.eye(4)
            C[:3, 3] = -centre
            SI.set_local(prim, SI.gf(T @ C))
            objs.append(prim)
        P = {n: SI.pose(z["body_pos"][0][i], z["body_quat"][0][i]) for i, n in enumerate(names)}
        for n, p in links.items():
            if n in P:
                SI.set_local(p, SI.gf(P[n]))
            elif n in follow:
                par, off = follow[n]
                SI.set_local(p, SI.gf(P[par] @ off))
        SI.set_local(stage.GetPrimAtPath("/SBHead"), SI.gf(z["head_T"][0]))
        for _ in range(3):  # warm-up: the edits reach the renderer a frame late
            rep.orchestrator.step(rt_subframes=1)
        rep.orchestrator.step(rt_subframes=a.subframes)
        img = np.asarray(rgb.get_data())[..., :3]
        depth = np.asarray(dep.get_data(), np.float32).reshape(H, W)
        sd = seg.get_data()
        ids = [int(k) for k, v in sd["info"]["idToLabels"].items() if v.get("class") == "target"]
        truth = np.isin(sd["data"], ids) if ids else np.zeros((H, W), bool)
        Image.fromarray(img).save(os.path.join(a.out, f"{name}.png"))
        np.savez_compressed(os.path.join(a.out, f"{name}.npz"), depth=depth, hfov_deg=HFOV, head_T=z["head_T"][0],
                            z_shift=float(z["z_shift"]), truth_mask=truth, episode=str(z["episode"]))  # fmt: skip
        stage.RemovePrim("/SB")
        SI.put_back(hidden, doors)
        done += 1
        print(json.dumps(dict(name=name, room=room, truth_px=int(truth.sum()),
                              depth_ok=float(np.isfinite(depth).mean()))), flush=True)  # fmt: skip
print(json.dumps(dict(done=done)), flush=True)
app.close()
