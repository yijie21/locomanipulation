"""selfbench_20261127: an episode's MuJoCo state as world poses per frame, the input of the Isaac films (sb_film.py).

    $PY -I sb_trace.py film <episodes.jsonl> <episode id> <SIMPLE film.npz> <out.npz> --objects <simready root> \
        --floors <surfaces dir>      # a recorded SIMPLE film replayed at this episode's stand (the sync test)

Every frame: the world pose of every body of SIMPLE's robot model (G1 with Dex3, episodes.py robot_spec, MuJoCo
names), the head camera's pose (MuJoCo's head_camera: it looks along its -z with +y up, as a USD camera does), and each
object body's pose (the MuJoCo conversion's body frame = the asset's bounding-box centre, sb_isaac.add_asset), plus a
still third-person camera. Isaac writes these poses as they are; it never runs physics.

`film`: until the benchmark's own episodes run in MuJoCo, a SIMPLE film (simple_bench.py --film: qpos at 25 Hz with
joint names) drives the robot: its joints copied by name, its root moved in the plane so that its last frame stands at
the episode's stand (STAND_M out from the surface's front edge, facing it) on the room's floor. The objects rest where
the episode places them. The arm does not reach the episode's target; this checks the picture, not the task.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
import episodes as EP  # noqa: E402

STAND_M = 0.45
CAM3 = ((-60.0, 2.4), (60.0, 2.4), (-35.0, 2.0), (35.0, 2.0), (-90.0, 1.8), (90.0, 1.8))  # deg from facing, m
CAM3_EL, CAM3_H_MIN = 25.0, 0.6


def model() -> mujoco.MjModel:
    return EP.robot_spec().compile()


def planar(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]])


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_z(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def qmul(a, b) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def stand_pose(e: dict) -> tuple[float, float, float]:
    f = np.asarray(e["front"], float)
    p = np.asarray(e["target"]["xy"]) + f * (e["target"]["edge_m"] + STAND_M)
    return float(p[0]), float(p[1]), math.atan2(-f[1], -f[0])


def object_poses(e: dict, root: Path) -> dict:
    """{name: (asset, 4x4 body pose)}: resting where the episode puts it (its box centre over xy, bottom 2 mm up)."""
    out = {}
    for name, o in [("target", e["target"])] + [(f"d{k}", d) for k, d in enumerate(e["distractors"])]:
        v = trimesh.load(root / "mj" / o["asset"] / "all.obj", force="mesh").vertices
        c, s = math.cos(o["yaw"]), math.sin(o["yaw"])
        T = np.eye(4)
        T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        T[:3, 3] = [o["xy"][0], o["xy"][1], o.get("z", e["surface_z"]) + 0.002 - v[:, 2].min()]
        out[name] = (o["asset"], T)
    return out


def third_camera(e: dict, stand, floor: dict, look_z: float) -> np.ndarray:
    """A still camera on the robot's side of the surface, aimed between the stand and the target, at the first of CAM3
    whose spot is free floor of the room (the floor map of sb_floor.py)."""
    sx, sy, syaw = stand
    tx, ty = e["target"]["xy"]
    aim = np.array([(sx + tx) / 2, (sy + ty) / 2, look_z])
    occ, x0, y0, g = floor["occupied"], float(floor["x0"]), float(floor["y0"]), float(floor["grid"])
    for az, dist in CAM3:
        a = syaw + math.pi + math.radians(az)  # around the aim, from behind the robot turned by az
        el = math.radians(CAM3_EL)
        pos = aim + dist * np.array([math.cos(a) * math.cos(el), math.sin(a) * math.cos(el), math.sin(el)])
        i, j = int((pos[0] - x0) / g), int((pos[1] - y0) / g)
        if 0 <= i < occ.shape[0] and 0 <= j < occ.shape[1] and not occ[max(0, i - 2) : i + 3, max(0, j - 2) : j + 3].any():
            pos[2] = max(pos[2], float(floor["floor_z"]) + CAM3_H_MIN)
            f = aim - pos
            f /= np.linalg.norm(f)
            r = np.cross(f, [0, 0, 1.0])
            r /= np.linalg.norm(r)
            T = np.eye(4)
            T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = r, np.cross(r, f), -f, pos
            return T
    raise SystemExit(f"{e['id']}: no free spot for the third-person camera")


def cmd_film(a) -> None:
    e = next(json.loads(line) for line in open(a.episodes) if json.loads(line)["id"] == a.episode)
    z = np.load(a.film, allow_pickle=True)
    floor = dict(np.load(Path(a.floors) / f"floor_{e['room']}.npz"))
    fz = float(floor["floor_z"])
    m = model()
    d = mujoco.MjData(m)
    src = {str(n): (int(ad), int(ty)) for n, ad, ty in zip(z["jnt"], z["jnt_adr"], z["jnt_type"])}
    copy = []  # (model qpos adr, film qpos adr, width)
    for j in range(m.njnt):
        n = m.joint(j).name
        if n in src:
            w = 7 if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
            copy.append((int(m.jnt_qposadr[j]), src[n][0], w))
    root = next(c for c in copy if c[2] == 7)
    Q = z["qpos"][:: a.stride]
    last = Q[-1, root[1] : root[1] + 7]
    stand = stand_pose(e)
    A = planar(*stand) @ np.linalg.inv(planar(last[0], last[1], yaw_of(last[3:])))
    dyaw = math.atan2(A[1, 0], A[0, 0])
    objs = object_poses(e, Path(a.objects))
    nb = m.nbody - 1
    F = len(Q)
    body_pos, body_quat = np.zeros((F, nb, 3)), np.zeros((F, nb, 4))
    cam = m.camera("head_camera").id
    cam_T = np.zeros((F, 4, 4))
    qpos = np.zeros((F, m.nq))
    for k, q in enumerate(Q):
        for ma, fa, w in copy:
            d.qpos[ma : ma + w] = q[fa : fa + w]
        r = q[root[1] : root[1] + 7]
        p = A @ np.r_[r[0], r[1], 1.0]
        d.qpos[root[0] : root[0] + 3] = [p[0], p[1], r[2] + fz]
        d.qpos[root[0] + 3 : root[0] + 7] = qmul(quat_z(dyaw), r[3:])
        mujoco.mj_kinematics(m, d)
        qpos[k] = d.qpos
        mujoco.mj_camlight(m, d)
        body_pos[k], body_quat[k] = d.xpos[1:], d.xquat[1:]
        cam_T[k] = np.eye(4)
        cam_T[k][:3, :3], cam_T[k][:3, 3] = d.cam_xmat[cam].reshape(3, 3), d.cam_xpos[cam]
    names = [m.body(i).name for i in range(1, m.nbody)]
    look_z = float(np.median(body_pos[:, names.index("pelvis"), 2]))
    cam3 = third_camera(e, stand, floor, 0.5 * (look_z + e["surface_z"]))
    np.savez_compressed(a.out, t=z["t"][:: a.stride] - z["t"][0], body_names=np.array(names), body_pos=body_pos,
                        body_quat=body_quat, head_T=cam_T, cam3_T=cam3, qpos=qpos,
                        obj_names=np.array(list(objs)), obj_assets=np.array([v[0] for v in objs.values()]),
                        obj_T=np.repeat(np.stack([v[1] for v in objs.values()])[None], F, axis=0),
                        episode=json.dumps(e), source=str(a.film))  # fmt: skip
    print(json.dumps(dict(out=a.out, frames=F, stand=[round(v, 3) for v in stand], fps=round(1 / (z["t"][a.stride] - z["t"][0]), 1),
                          cam3=cam3[:3, 3].round(2).tolist())))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("film",))
    ap.add_argument("episodes")
    ap.add_argument("episode")
    ap.add_argument("film")
    ap.add_argument("out")
    ap.add_argument("--objects", required=True)
    ap.add_argument("--floors", required=True)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    cmd_film(a)


if __name__ == "__main__":
    main()
