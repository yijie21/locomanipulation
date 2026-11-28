"""selfbench_20261127: does the Isaac film put the robot where MuJoCo has it? Per filmed frame and camera, the robot's pixels
in MuJoCo's own render of the trace (the robot model only, the same camera) against Isaac's (sb_film.py --masks).

    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 $PY -I sb_film_check.py <trace.npz> <film dir>
-> per camera: IoU of the two robot masks (Isaac's can be smaller where furniture hides the robot, which MuJoCo's
   robot-only model lacks), the centroid offset in pixels; <film dir>/check_<cam>_<frame>.png (Isaac's picture, MuJoCo's
   outline red, Isaac's green).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
import episodes as EP  # noqa: E402

THIRD_HFOV = 70.0  # sb_film.py

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("film")
a = ap.parse_args()
z = np.load(a.trace, allow_pickle=True)
mk = np.load(Path(a.film) / "masks.npz")
H, W = mk["head"].shape[1:]
spec = EP.robot_spec()
q = np.zeros(4)
mujoco.mju_mat2Quat(q, np.asarray(z["cam3_T"][:3, :3], float).ravel())
spec.worldbody.add_camera(name="third", pos=z["cam3_T"][:3, 3], quat=q,
                          fovy=math.degrees(2 * math.atan(math.tan(math.radians(THIRD_HFOV / 2)) * H / W)))  # fmt: skip
m = spec.compile()
m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 640), max(H, 480)
d = mujoco.MjData(m)
r = mujoco.Renderer(m, H, W)
r.enable_segmentation_rendering()
robot_geoms = np.array([m.geom_bodyid[g] > 0 for g in range(m.ngeom)])
out = {}
for cam, mcam in (("head", "head_camera"), ("third", "third")):
    rows = []
    for n, k in enumerate(mk["frames"]):
        d.qpos[:] = z["qpos"][k]
        mujoco.mj_forward(m, d)
        r.update_scene(d, camera=mcam)
        seg = r.render()
        gid = seg[..., 0]
        mj = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (gid >= 0) & robot_geoms[np.clip(gid, 0, m.ngeom - 1)]
        im = mk[cam][n]
        inter, union = (mj & im).sum(), (mj | im).sum()
        c_mj = np.array(ndimage.center_of_mass(mj)) if mj.any() else np.full(2, np.nan)
        c_im = np.array(ndimage.center_of_mass(im)) if im.any() else np.full(2, np.nan)
        rows.append(dict(frame=int(k), iou=round(float(inter / max(union, 1)), 3), mj_px=int(mj.sum()), isaac_px=int(im.sum()),
                         isaac_in_mj=round(float(inter / max(im.sum(), 1)), 3),
                         centroid_px=round(float(np.linalg.norm(c_mj - c_im)), 1)))  # fmt: skip
        pic = np.asarray(Image.open(Path(a.film) / cam / f"{n:05d}.png").convert("RGB")).copy()
        for msk, col in ((mj, (255, 0, 0)), (im, (0, 255, 0))):
            edge = msk & ~ndimage.binary_erosion(msk, iterations=2)
            pic[edge] = col
        Image.fromarray(pic).save(Path(a.film) / f"check_{cam}_{n:02d}.png")
    out[cam] = rows
    print(cam, json.dumps(rows))
r.close()
