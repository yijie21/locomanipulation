"""selfbench_20261127, step 1: what a downloaded room looks like in Isaac Sim (render only, no physics).

    cd $SIMPLE; CUDA_VISIBLE_DEVICES=1 OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python <this> <clean.usd> <out dir> [--mode pt|rt]

The stage is a clean copy (usd_clean: flattened, every scripting hook removed); on top, the Kit extension that runs USD
behaviour scripts (omni.kit.scripting) is excluded at startup, and the script stops if it is loaded anyway. Cameras: inside
the room's bounding box, two opposite corners 15 % in from the walls at 1.5 m over the floor and one at the G1 head's height
(1.25 m) from the middle of one long side, all aimed at the room's middle 1.0 m over the floor. A dome light is added only
when the stage has no light. One PNG per view and one JSON line each (time, mean brightness, share of black pixels).
"""

import argparse
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("usd")
ap.add_argument("out")
ap.add_argument("--mode", choices=("pt", "rt"), default="pt")
ap.add_argument("--spp", type=int, default=16)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--size", default="1280x720")
ap.add_argument("--focal", type=float, default=14.0, help="mm, on the default 20.955 mm aperture (wide)")
a = ap.parse_args()
W, H = (int(v) for v in a.size.split("x"))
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
from pxr import Gf, Usd, UsdGeom, UsdLux  # noqa: E402

mgr = omni.kit.app.get_app().get_extension_manager()
if mgr.is_extension_enabled("omni.kit.scripting"):
    print(json.dumps(dict(error="omni.kit.scripting is enabled; stopping before the stage is opened")), flush=True)
    app.close()
    sys.exit(2)

ctx = omni.usd.get_context()
ctx.open_stage(a.usd)
t0 = time.time()
for _ in range(50):
    app.update()
from isaacsim.core.utils.stage import is_stage_loading  # noqa: E402

while is_stage_loading():
    app.update()
stage = ctx.get_stage()
t_load = time.time() - t0

lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
added_dome = False
if not lights:
    dome = UsdLux.DomeLight.Define(stage, "/SelfbenchDome")
    dome.CreateIntensityAttr(1000.0)
    added_dome = True

cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
rng = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
lo, hi = np.array(rng.GetMin()), np.array(rng.GetMax())
size, mid = hi - lo, (lo + hi) / 2
floor = float(lo[2])
aim = (float(mid[0]), float(mid[1]), floor + 1.0)
long_axis = 0 if size[0] >= size[1] else 1
side = mid.copy()
side[1 - long_axis] = lo[1 - long_axis] + 0.15 * size[1 - long_axis]
views = {
    "corner_a": (float(lo[0] + 0.15 * size[0]), float(lo[1] + 0.15 * size[1]), floor + 1.5),
    "corner_b": (float(hi[0] - 0.15 * size[0]), float(hi[1] - 0.15 * size[1]), floor + 1.5),
    "robot_eye": (float(side[0]), float(side[1]), floor + 1.25),
}

st = carb.settings.get_settings()
if a.mode == "pt":
    st.set("/rtx/rendermode", "PathTracing")
    st.set("/rtx/pathtracing/spp", a.spp)
    st.set("/rtx/pathtracing/totalSpp", a.spp * a.reps)
    st.set("/rtx/pathtracing/optixDenoiser/enabled", True)
else:
    rep.settings.set_render_rtx_realtime()

cam = rep.create.camera(position=views["corner_a"], look_at=aim, focal_length=a.focal)
rp = rep.create.render_product(cam, (W, H))
ann = rep.AnnotatorRegistry.get_annotator("rgb")
ann.attach([rp])
print(json.dumps(dict(stage=a.usd, load_s=round(t_load, 1), lights=len(lights), added_dome=added_dome,
                      size_m=[round(float(v), 2) for v in size], floor=round(floor, 2), mode=a.mode)), flush=True)  # fmt: skip
for name, pos in views.items():
    with cam:
        rep.modify.pose(position=pos, look_at=aim)
    t1 = time.time()
    rep.orchestrator.step(rt_subframes=a.reps if a.mode == "pt" else 4)
    img = np.asarray(ann.get_data())[..., :3]
    Image.fromarray(img).save(os.path.join(a.out, f"{name}.png"))
    print(json.dumps(dict(view=name, pos=[round(v, 2) for v in pos], render_s=round(time.time() - t1, 1),
                          mean=round(float(img.mean()), 1), black=round(float((img.max(-1) <= 4).mean()), 3))), flush=True)  # fmt: skip
app.close()
