"""selfbench_route_20261128 (offline grasp-choice check), stage 2: each filter-passing candidate's right-hand collision spheres at its
front waypoint, pregrasp and grasp pose against (a) the look's obstacle voxels (route_dev/step1, less the voxels within
0.02 m + half a voxel of the target cloud: uni_block's rule) and (b) the TRUE furniture: the scene's "room" body's collision
meshes, sampled to a 0.7 cm surface point set (no mj_geomDistance: its known 0.0/sign bugs); signed distance = point distance - r
(a sphere centre inside a closed mesh reads positive: the check misses deep penetration).

    cd $SIMPLE && .venv/bin/python -I sb_cand_check.py <route_dev> -> <route_dev>/cand_check.jsonl

Poses as simple_bench.py derives them for SelfBench, in the look's frame (belief errors left out): grasp gw = (T_wo T_og)[:3,3];
pregrasp pw = gw - 0.08 * R[:,1]; front fw = pw + n (max(0, d) + 0.10), z = pw z + 0.02, n = the surface's front, d = (gw_xy +
n edge_m - pw_xy).n; the wrist-yaw pose = jaw - R (0.0415,0,0). Hand spheres: the links right_hand_* of uni_block's robot (fingers at
the front start's reading), moved rigidly with the wrist.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from curobo.types.base import TensorDeviceType
from scipy.spatial import cKDTree

REPO = Path("/workspace/code/locomanipulation-selfwm")
sys.path.insert(0, str(REPO / "scripts/experiments/selfmodel_unified_20261127"))
import uni_block as UB  # noqa: E402

RD = Path(sys.argv[1])
S = REPO / "third_party/SIMPLE"
OFF = np.array([0.0415, 0.0, 0.0])
PRE, FRONT_OUT, FRONT_UP, TGT, SPACING = 0.08, 0.10, 0.02, 0.02, 0.007
td = TensorDeviceType()


def room_points(name, center):
    m = mujoco.MjModel.from_xml_path(str(RD / "scene" / name / "scene_locomani.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rid = m.body("room").id
    rng = np.random.default_rng(0)
    out = []
    for g in np.flatnonzero(m.geom_bodyid == rid):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        me = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[me] : m.mesh_vertadr[me] + m.mesh_vertnum[me]]
        f = m.mesh_face[m.mesh_faceadr[me] : m.mesh_faceadr[me] + m.mesh_facenum[me]]
        V = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        if np.linalg.norm(V.mean(0)[:2] - center[:2]) > 8 and np.linalg.norm(V[:, :2] - center[:2], axis=1).min() > 1.3:
            continue
        T = V[f]  # (n, 3, 3)
        near = (np.linalg.norm(T[:, :, :2] - center[:2], axis=2).min(1) < 1.3) & (T[:, :, 2].min(1) < 2.0)
        T = T[near]
        if not len(T):
            continue
        area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        k = np.maximum(1, np.ceil(area / SPACING**2).astype(int))
        k = np.minimum(k, 4000)
        ti = np.repeat(np.arange(len(T)), k)
        u, w = rng.random(len(ti)), rng.random(len(ti))
        flip = u + w > 1
        u, w = np.where(flip, 1 - u, u), np.where(flip, 1 - w, w)
        out.append(T[ti, 0] + u[:, None] * (T[ti, 1] - T[ti, 0]) + w[:, None] * (T[ti, 2] - T[ti, 0]))
        out.append(T.reshape(-1, 3))
    return np.concatenate(out)


for f in sorted((RD / "cand").glob("cand_*.npz")):
    name = f.stem[5:]
    P2 = RD / "step2" / f"prep_{name}.npz"
    if not P2.exists():
        print(json.dumps(dict(name=name, skip="no prep")), flush=True)
        continue
    C, pr, ob = np.load(f), np.load(P2), np.load(RD / "step1" / f"obst_{name}.npz")
    reading = dict(zip([str(n) for n in pr["names"]], pr["q"].tolist()))
    km = UB.robot_for(S, reading, td)
    names = km.joint_names
    st = km.get_state(torch.tensor(np.array([[reading[n] for n in names]]), **td.as_torch_dict()))
    sp = st.link_spheres_tensor.cpu().numpy()[0]
    kc = km.kinematics_config
    lidx = kc.link_sphere_idx_map.cpu().numpy()
    inv = {v: k for k, v in kc.link_name_to_idx_map.items()}
    hand = np.array([sp[i, 3] > 0 and str(inv.get(int(lidx[i]), "")).startswith("right_hand_") for i in range(len(sp))])
    Wr = (sp[hand, :3] @ pr["pelvis_R"].T + pr["pelvis_p"] - pr["wrist_p"]) @ pr["wrist_R"]  # wrist frame (rows)
    rad = sp[hand, 3]
    vs = float(ob["vox_size"])
    V = np.asarray(ob["vox"], float)
    tc = np.load(RD / "cloud_truth" / f"{name}.npz")["pts"].astype(float)
    V = V[cKDTree(tc).query(V)[0] >= TGT + 0.5 * vs]
    vtree = cKDTree(V)
    pts = room_points(name, np.median(tc, axis=0))
    ptree = cKDTree(pts)

    def sd_both(R, jaw):
        W = (jaw - R @ OFF) + Wr @ R.T
        _, nn = vtree.query(W, k=8)
        sv = np.min(UB.box_sd(W[:, None, :], V[nn], 0.5 * vs), axis=1) - rad
        st_ = ptree.query(W)[0] - rad
        return round(100 * float(sv.min()), 2), round(100 * float(st_.min()), 2)

    n_ = np.r_[C["front"], 0.0]
    for rank, (idx, T_og, score) in enumerate(zip(C["idx"], C["T_og"], C["score"])):
        Tg = C["T_wo"] @ T_og
        R, gw = Tg[:3, :3], Tg[:3, 3]
        pw = gw - PRE * R[:, 1]
        d_ = float((gw[:2] + n_[:2] * float(C["edge_m"]) - pw[:2]) @ n_[:2])
        fw = pw + n_ * (max(0.0, d_) + FRONT_OUT)
        fw[2] = pw[2] + FRONT_UP
        o = dict(name=name, rank=rank, idx=int(idx), score=round(float(score), 3))
        for k, p in (("front", fw), ("pre", pw), ("grasp", gw)):
            o[k + "_vox"], o[k + "_true"] = sd_both(R, p)
        print(json.dumps(o), flush=True)
