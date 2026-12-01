"""selfbench_20261127: a SelfBench episode as it actually ran (simple_bench.py --film: the scene's whole qpos at 25 Hz with
joint names) turned into sb_trace.py's per-frame world poses, in the ROOM's frame, for the Isaac film (sb_film.py).

    cd <repo>; PYTHONPATH=src SB_EPISODES=<jsonl> SB_BENCH_OUT=<bench out> $PY sb_trace_run.py <episode position> \
        <film.npz> <out.npz> --floors <surfaces dir> [--stride 2]
-> sb_trace.py's format: t, body_names, body_pos, body_quat (the robot's bodies), head_T, cam3_T (a still third-person
   camera, sb_trace.third_camera, aimed between where the robot ends and the target), obj_names, obj_assets, obj_T (every
   object's body pose per frame), episode (the benchmark's episode dict), source.

The film's qpos is set into the episode's own MuJoCo scene (sb_bench.build, the scene the run used) joint by joint, then
forward kinematics; the scene is lowered by the floor height, so z_shift is added back (as sb_lookstate.py does).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
import sb_bench as SB  # noqa: E402
import sb_trace as ST  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pos", type=int, help="the episode's position in SB_EPISODES (simple_bench --episodes)")
    ap.add_argument("film")
    ap.add_argument("out")
    ap.add_argument("--floors", required=True)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    ep = SB.episodes()[a.pos]
    info = SB.build(ep)
    M = mujoco.MjModel.from_xml_path(os.path.join(info["dir"], "scene_locomani.xml"))
    d = mujoco.MjData(M)
    z = np.load(a.film, allow_pickle=True)
    size = {0: 7, 1: 4, 2: 1, 3: 1}
    copy = []
    for n, adr, ty in zip([str(x) for x in z["jnt"]], z["jnt_adr"], z["jnt_type"]):
        j = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0:
            copy.append((int(M.jnt_qposadr[j]), int(adr), size[int(ty)]))
    assert len(copy) == len(z["jnt"]), f"{len(copy)} of {len(z['jnt'])} film joints found in the scene"
    up = -float(info["z_shift"])
    robot = M.body_rootid == M.body_rootid[M.body("pelvis").id]
    bids = [b for b in range(1, M.nbody) if robot[b]]
    objs = info["objects"]
    oids = [M.body(n).id for n in objs]
    cam = M.camera("head_camera").id
    Q = z["qpos"][:: a.stride]
    F = len(Q)
    body_pos, body_quat = np.zeros((F, len(bids), 3)), np.zeros((F, len(bids), 4))
    head_T, obj_T = np.zeros((F, 4, 4)), np.zeros((F, len(oids), 4, 4))
    for k, q in enumerate(Q):
        for ma, fa, w in copy:
            d.qpos[ma : ma + w] = q[fa : fa + w]
        mujoco.mj_kinematics(M, d)
        mujoco.mj_camlight(M, d)
        body_pos[k] = d.xpos[bids] + [0.0, 0.0, up]
        body_quat[k] = d.xquat[bids]
        head_T[k] = np.eye(4)
        head_T[k][:3, :3], head_T[k][:3, 3] = d.cam_xmat[cam].reshape(3, 3), d.cam_xpos[cam] + [0.0, 0.0, up]
        for i, b in enumerate(oids):
            w, x, y, zq = d.xquat[b]
            obj_T[k, i] = np.eye(4)
            obj_T[k, i][:3, :3] = Rotation.from_quat([x, y, zq, w]).as_matrix()
            obj_T[k, i][:3, 3] = d.xpos[b] + [0.0, 0.0, up]
    e = ep["sb"]
    names = [M.body(b).name for b in bids]
    pel = names.index("pelvis")
    stand = (float(body_pos[-1, pel, 0]), float(body_pos[-1, pel, 1]), ST.yaw_of(body_quat[-1, pel]))
    floor = dict(np.load(Path(a.floors) / f"floor_{e['room']}.npz"))
    look_z = float(np.median(body_pos[:, pel, 2]))
    cam3 = ST.third_camera(e, stand, floor, 0.5 * (look_z + e["surface_z"]))
    np.savez_compressed(a.out, t=z["t"][:: a.stride] - z["t"][0], body_names=np.array(names), body_pos=body_pos,
                        body_quat=body_quat, head_T=head_T, cam3_T=cam3, obj_names=np.array(list(objs)),
                        obj_assets=np.array([o["asset"] for o in objs.values()]), obj_T=obj_T, episode=json.dumps(e),
                        source=str(a.film))  # fmt: skip
    rise = float(obj_T[:, list(objs).index("target"), 2, 3].max() - obj_T[0, list(objs).index("target"), 2, 3])
    print(json.dumps(dict(out=a.out, frames=F, stand=[round(v, 3) for v in stand], target_rise_cm=round(100 * rise, 1),
                          cam3=cam3[:3, 3].round(2).tolist(), seconds=round(float(z["t"][-1] - z["t"][0]), 1))))  # fmt: skip


if __name__ == "__main__":
    main()
