"""selfbench_route_20261128 step 1 (curobo_avoid_20261120/obstacles_box.py for SelfBench): the robot's first look -> obstacle voxels.

    python sb_obstacles.py <look_isaac dir> <cloud dir> <rows jsonl (for the names)> <out dir> [--radius 0.8]

Per episode (<look_isaac>/<name>.npz: Isaac head depth 720x1280, head_T, z_shift; sb_look_seg.py's pinhole, 110 deg across the
width, the camera looking along its -z with +y up): every finite depth pixel -> a point in the MuJoCo scene's frame;
kept: within --radius (0.8 m) horizontally of the target cloud's median, z in [0.02, 1.8] (the floor goes), more than 2 cm from the
target cloud (<cloud dir>/<name>.npz pts), more than 0.35 m horizontally from the robot's pelvis at the look (its own body: the
episode's start xy); voxelized at 2 cm. -> <out>/obst_<name>.npz (vox, vox_size, cloud), one JSON line per episode on stdout.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ap = argparse.ArgumentParser()
ap.add_argument("looks")
ap.add_argument("clouds")
ap.add_argument("rows")
ap.add_argument("out")
ap.add_argument("--radius", type=float, default=0.8)
ap.add_argument("--self-r", type=float, default=0.35)
ap.add_argument("--tgt", type=float, default=0.02)
ap.add_argument("--vox", type=float, default=0.02)
a = ap.parse_args()
Path(a.out).mkdir(parents=True, exist_ok=True)
for line in open(a.rows):
    r = json.loads(line)
    name = f"SelfBench_L{r['level']}_e{r['index']}"
    if not (Path(a.clouds) / f"{name}.npz").exists():
        print(json.dumps(dict(name=name, skip="no target cloud")), flush=True)
        continue
    z = np.load(Path(a.looks) / f"{name}.npz", allow_pickle=True)
    ep = json.loads(str(z["episode"]))
    tc = np.load(Path(a.clouds) / f"{name}.npz")["pts"].astype(float)
    depth = z["depth"]
    Hh, Ww = depth.shape
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0.05) & (depth < 10))
    d = depth[v, u].astype(float)
    f_px = (Ww / 2) / np.tan(np.radians(float(z["hfov_deg"]) / 2))
    x, y = (u + 0.5 - Ww / 2) / f_px * d, -(v + 0.5 - Hh / 2) / f_px * d
    P = (np.c_[x, y, -d, np.ones(len(d))] @ np.asarray(z["head_T"], float).T)[:, :3] + [0.0, 0.0, float(z["z_shift"])]
    n_all = len(P)
    med = np.median(tc, axis=0)
    keep = (np.linalg.norm(P[:, :2] - med[:2], axis=1) < a.radius) & (P[:, 2] > 0.02) & (P[:, 2] < 1.8)
    P = P[keep]
    n_box = len(P)
    P = P[np.linalg.norm(P[:, :2] - np.asarray(ep["start"]["xy"], float), axis=1) >= a.self_r]
    n_self = len(P)
    P = P[cKDTree(tc).query(P)[0] >= a.tgt]
    V = (np.unique(np.floor(P / a.vox).astype(np.int64), axis=0) + 0.5) * a.vox
    np.savez_compressed(Path(a.out) / f"obst_{name}.npz", vox=V.astype(np.float32), vox_size=a.vox, cloud=tc)
    print(json.dumps(dict(name=name, pts_all=n_all, pts_box=n_box, pts_after_self=n_self, pts=len(P), vox=len(V))), flush=True)
