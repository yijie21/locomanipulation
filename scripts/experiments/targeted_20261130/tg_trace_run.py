"""targeted_20261130: a Dex1 targeted-task episode as it actually ran (simple_bench --film: the scene's whole qpos at 25 Hz) turned into the per-frame
world poses tg_film.py renders in Isaac (the living room's frame, floor z 0; no scene shift).

    cd <repo>; TG_HAND=dex1 TG_SPLIT=test TG_EPFILE=<episodes jsonl> PYTHONPATH=src $PY tg_trace_run.py <task> <episode position> <film.npz> <out.npz> [--stride 1]
-> t, body_names / body_pos / body_quat (every robot body, the Dex1 fingers included), head_T, cam3_T (a still third-person camera chosen from the
   episode alone, so that every arm of an episode has the same one: 0.9 m from the target at 55 deg to the surface's normal, aimed at the target),
   obj_names / obj_assets / obj_T (the shelf's objects), fix_names / fix_T (the keys / buttons: MuJoCo bodies on joints), fixtures (the spec's
   primitives, json), episode (json), press (the press info, json).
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
import tg_bench as TB  # noqa: E402


def look_at(pos, aim) -> np.ndarray:
    f = np.asarray(aim, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    right = np.cross(f, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, np.cross(right, f), -f, pos
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("pos", type=int)
    ap.add_argument("film")
    ap.add_argument("out")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--scene-dir", default="")
    ap.add_argument("--dist", type=float, default=0.9)
    ap.add_argument("--az", type=float, default=55.0)
    a = ap.parse_args()
    ep = TB.episodes(a.task)[a.pos]
    info = TB.build(ep, Path(a.scene_dir) if a.scene_dir else None)
    M = mujoco.MjModel.from_xml_path(os.path.join(info["dir"], "scene_locomani.xml"))
    d = mujoco.MjData(M)
    z = np.load(a.film, allow_pickle=True)
    size = {0: 7, 1: 4, 2: 1, 3: 1}
    copy = []
    for n, adr, ty in zip([str(x) for x in z["jnt"]], z["jnt_adr"], z["jnt_type"]):
        j = mujoco.mj_name2id(M, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0:
            copy.append((int(M.jnt_qposadr[j]), int(adr), size[int(ty)]))
    assert len(copy) == len(z["jnt"]), f"{len(copy)} of {len(z['jnt'])} film joints found"
    robot = M.body_rootid == M.body_rootid[M.body("pelvis").id]
    bids = [b for b in range(1, M.nbody) if robot[b]]
    objs = {k: v for k, v in info["objects"].items() if info.get("press") is None}
    oids = [M.body(v["body"]).id for v in objs.values()]
    fix = [] if info.get("press") is None else [M.body(j).id for j in info["press"]["joints"]]
    cam = M.camera("head_camera").id
    Q = z["qpos"][:: a.stride]
    F = len(Q)
    bp, bq = np.zeros((F, len(bids), 3)), np.zeros((F, len(bids), 4))
    head_T, obj_T, fix_T = np.zeros((F, 4, 4)), np.zeros((F, len(oids), 4, 4)), np.zeros((F, len(fix), 4, 4))

    def T_of(b):
        w, x, y, zq = d.xquat[b]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rotation.from_quat([x, y, zq, w]).as_matrix(), d.xpos[b]
        return T

    for k, q in enumerate(Q):
        for ma, fa, w in copy:
            d.qpos[ma : ma + w] = q[fa : fa + w]
        mujoco.mj_kinematics(M, d)
        mujoco.mj_camlight(M, d)
        bp[k], bq[k] = d.xpos[bids], d.xquat[bids]
        head_T[k] = np.eye(4)
        head_T[k][:3, :3], head_T[k][:3, 3] = d.cam_xmat[cam].reshape(3, 3), d.cam_xpos[cam]
        for i, b in enumerate(oids):
            obj_T[k, i] = T_of(b)
        for i, b in enumerate(fix):
            fix_T[k, i] = T_of(b)
    e = ep["tg"]
    f = np.array(e["front"] + [0.0], float)
    tgt = np.array(info["press"]["tip_top"], float) if info.get("press") else np.array(e["rest"]["target"]["pos"], float)
    g = math.radians(a.az)
    dirn = np.array([math.cos(g) * f[0] - math.sin(g) * f[1], math.sin(g) * f[0] + math.cos(g) * f[1], 0.0])
    cam3 = look_at(tgt + a.dist * dirn + [0.0, 0.0, 0.30], tgt + 0.10 * f)
    np.savez_compressed(a.out, t=z["t"][:: a.stride] - z["t"][0], body_names=np.array([M.body(b).name for b in bids]), body_pos=bp, body_quat=bq,
                        head_T=head_T, cam3_T=cam3, obj_names=np.array(list(objs)), obj_assets=np.array([o["asset"] for o in objs.values()]), obj_T=obj_T,
                        fix_names=np.array([M.body(b).name for b in fix]), fix_T=fix_T, fixtures=json.dumps(info["specs"]), episode=json.dumps(e),
                        press=json.dumps(info.get("press")), task=a.task, source=str(a.film))  # fmt: skip
    print(json.dumps(dict(out=a.out, frames=F, seconds=round(float(z["t"][-1] - z["t"][0]), 1), cam3=cam3[:3, 3].round(2).tolist())))


if __name__ == "__main__":
    main()
