"""selfmodel_unified_20261127: does the straight pregrasp run into the look's obstacles? The unified rule's switch.

For each episode the reference Motor.reach planned for the straight pregrasp command that R_D sends (simple_bench.py
--record-ref: the pregrasp stage's ref_q, 29 joints per reference pose, MuJoCo order) is checked against the world
plan2.py plans in, built the same way: step 1's voxels of the look (obstacles_box.py), placed where the robot believes
them (prep2's bel_*, plan2.seen), less those within --free of the start pose's spheres and those within --tgt of the
target's cloud, in the pelvis frame of the reach's start; the robot cuRobo's G1 + Dex3, the right arm's and right hand's
collision spheres only (plan2.py's). Unlike plan2, which plans the arm with the waist locked, the check follows the
reference's waist and right arm pose by pose (the right hand's joints stay at the start's reading, as plan2 locks them),
three steps between consecutive poses. Each sphere's signed distance to the nearest voxel cubes; the episode is blocked
when the least, over the reference, is under --margin (default 0: a sphere enters a voxel). Not plan2.py's 3 cm
activation distance: that is where cuRobo's collision cost starts, not a clearance its plans keep -- on the development
episodes (2026-11-27) its own routes came within 1.0-1.3 cm of the voxels, so 3 cm called every planned route blocked.
Nothing here is tuned on test episodes. The replica's true table box gives a second clearance, recorded only.

    $SIMPLE/.venv/bin/python -I uni_block.py <SIMPLE root> <step1> <step2> <rows.jsonl> --task T --cloud-dir C
    -> one JSON line per episode of the rows file on stdout: name, ep, blocked, min_vox_cm, link, pose, of, min_table_cm
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
from curobo.types.base import TensorDeviceType
from curobo.types.robot import RobotConfig
from curobo.util_file import load_yaml
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from locomani.primitives.g1_joints import MUJOCO_JOINT_NAMES  # noqa: E402

ARM = ["right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
       "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]  # fmt: skip
EE = "right_wrist_yaw_link"
SUB = 3  # steps between consecutive reference poses


def box_sd(X, c, h):  # plan2.box_sd: signed distance of points X to axis-aligned boxes (centres c, half sizes h)
    dd = np.abs(X - c) - h
    return np.linalg.norm(np.maximum(dd, 0), axis=-1) + np.minimum(dd.max(-1), 0)


def robot_for(S: Path, reading: dict, td):
    """plan2.py's robot, with the waist free besides the right arm (the right hand locked at the reading)."""
    cfg = load_yaml(str(S / "data/robots/g1/curobo/g1_29dof_with_dex3.yml"))["robot_cfg"]
    kin = cfg["kinematics"]
    kin["external_asset_path"] = str(S / "data/robots/g1")
    kin["external_robot_configs_path"] = str(S / "data/robots/g1/curobo")
    kin["ee_link"] = EE
    kin["link_names"] = [EE] + [n for n in kin["collision_link_names"] if n.startswith("right_")]
    cs = kin["cspace"]
    cspace = list(cs["joint_names"])
    lock = [n for n in cspace if n.startswith("right_hand_")]
    keep = [i for i, n in enumerate(cspace) if n in ARM or n.startswith("waist_") or n in lock]
    for k_, v_ in list(cs.items()):
        if isinstance(v_, list) and len(v_) == len(cspace):
            cs[k_] = [v_[i] for i in keep]
    kin["lock_joints"] = {n: float(reading.get(n, 0.0)) for n in lock}
    kin["collision_link_names"] = [n for n in kin["collision_link_names"] if n.startswith("right_")]
    import xml.etree.ElementTree as ET

    urdf = ET.parse(S / "data/robots/g1" / kin["urdf_path"]).getroot()
    lk = [
        x.get("link") for j in urdf.iter("joint") if j.get("name") in lock for x in (j.find("parent"), j.find("child"))
    ]
    kin["link_names"] = list(dict.fromkeys(kin["link_names"] + lk))
    return CudaRobotModel(RobotConfig.from_dict(cfg, td).kinematics)


def check(a, S, td, row) -> dict:
    name = f"{a.task}_L{row['level']}_e{row['index']}"
    ep = 10 * int(row["level"]) + int(row["index"])
    out = dict(name=name, ep=ep, task=a.task)
    pre = [s for s in row.get("stages", []) if s.get("stage") == "pregrasp"]
    if len(a.stages) > 1:  # selfbench_route_20261128: SelfBench's front waypoint and the pregrasp, one reference in turn
        pre = [s for st in a.stages for s in row.get("stages", []) if s.get("stage") == st]
        if len(pre) == len(a.stages) and all("ref_q" in s for s in pre):
            pre = [dict(pre[0], ref_q=[q for s in pre for q in s["ref_q"]], seg=[len(s["ref_q"]) for s in pre])]
        else:
            pre = []
    if not pre or "ref_q" not in pre[0]:
        return dict(out, blocked=False, why="no straight pregrasp reference (no reach or not recorded)")
    P2 = Path(a.s2) / f"prep_{name}.npz"
    if not P2.exists():
        return dict(out, blocked=False, why="no prep (no grasp)")
    pr, ob = np.load(P2), np.load(Path(a.s1) / f"obst_{name}.npz")
    reading = dict(zip([str(n) for n in pr["names"]], pr["q"].tolist()))
    km = robot_for(S, reading, td)
    names = km.joint_names
    Rp, pp = pr["pelvis_R"], pr["pelvis_p"]
    vs = float(ob["vox_size"])

    def spheres(qs):  # (n, len(names)) -> world sphere centres (n, k, 3) and radii (k,), live spheres only
        st = km.get_state(torch.tensor(qs, **td.as_torch_dict()))
        sp = st.link_spheres_tensor.cpu().numpy()
        live = sp[0, :, 3] > 0
        return sp[:, live, :3] @ Rp.T + pp, sp[0, live, 3], np.flatnonzero(live)

    # the planner's world: plan2.seen, its --free and --tgt drops (the start pose: the reading)
    q0 = np.array([[reading[n] for n in names]])
    W0, r0, _ = spheres(q0)
    W0, V = W0[0], np.asarray(ob["vox"], float)
    if "bel_pb" in pr.files:
        dy = float(pr["bel_yt"]) - float(pr["bel_yb"])
        c_, s_ = np.cos(dy), np.sin(dy)
        rot = np.array([[c_, s_], [-s_, c_]])
        seen = lambda X: np.c_[pr["bel_pt"][:2] + (np.asarray(X)[:, :2] - pr["bel_pb"][:2]) @ rot, np.asarray(X)[:, 2:]]  # noqa: E731
    else:
        seen = lambda X: np.asarray(X, float)  # noqa: E731
    V = seen(V)
    drop = np.zeros(len(V), bool)
    for i, js in enumerate(cKDTree(V).query_ball_point(W0, r0 + a.free + vs)):
        for j in js:
            if box_sd(W0[i], V[j], 0.5 * vs) - r0[i] < a.free:
                drop[j] = True
    if a.tgt > 0:
        tc = seen(np.load(Path(a.cloud_dir) / f"{name}.npz")["pts"])
        drop |= cKDTree(np.asarray(tc, float)).query(V)[0] < a.tgt + 0.5 * vs
    V = V[~drop]
    if not len(V):
        return dict(out, blocked=False, min_vox_cm=None, why="no voxels left")
    # the reference: waist and right arm pose by pose, SUB steps between poses
    ref = np.asarray(pre[0]["ref_q"], float)
    col = {n: MUJOCO_JOINT_NAMES.index(n) for n in names if n in MUJOCO_JOINT_NAMES}
    Q = np.array([[r[col[n]] if n in col else reading[n] for n in names] for r in ref])
    U = np.array(
        [Q[0]] + [Q[k - 1] + (Q[k] - Q[k - 1]) * (u / SUB) for k in range(1, len(Q)) for u in range(1, SUB + 1)]
    )
    W, r, idx = spheres(U)
    tree = cKDTree(V)
    kk = min(8, len(V))
    dist, nn = tree.query(W.reshape(-1, 3), k=kk)
    nn = nn.reshape(len(U), W.shape[1], kk)
    sd = np.min(box_sd(W[:, :, None, :], V[nn], 0.5 * vs), axis=2) - r[None, :]
    ip, isph = np.unravel_index(int(np.argmin(sd)), sd.shape)
    kc = km.kinematics_config
    lidx = kc.link_sphere_idx_map.cpu().numpy()
    inv = {v: k for k, v in getattr(kc, "link_name_to_idx_map", {}).items()}
    c_t, h_t = pr["table_pos"], 0.5 * pr["table_size"]
    sd_t = box_sd(W, c_t, h_t) - r[None, :]
    best = float(sd.min())
    seg = pre[0].get("seg")  # which stage the closest pose is in (several stages only)
    stg = {} if not seg else dict(stage=a.stages[int(np.searchsorted(np.cumsum(seg), ip // SUB, side="right"))])
    return dict(out, **stg, blocked=bool(best < a.margin), min_vox_cm=round(100 * best, 2), margin_cm=100 * a.margin,
                link=inv.get(int(lidx[idx[isph]]), int(lidx[idx[isph]])), pose=int(ip // SUB), of=len(Q),
                min_table_cm=round(100 * float(sd_t.min()), 2), vox=int(len(V)), vox_dropped=int(drop.sum()))  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("simple")
    ap.add_argument("s1")
    ap.add_argument("s2")
    ap.add_argument("rows")
    ap.add_argument("--task", required=True)
    ap.add_argument(
        "--cloud-dir", required=True, help="the target clouds the bench picked its grasp from (plan2 --cloud-dir)"
    )
    ap.add_argument("--margin", type=float, default=0.0, help="m: blocked below this signed distance (0: penetration)")
    ap.add_argument("--tgt", type=float, default=0.02, help="m, plan2.py's --tgt")
    ap.add_argument("--free", type=float, default=0.01, help="m, plan2.py's --free")
    ap.add_argument("--stages", default="pregrasp", help="the reach stages whose references are checked, in order (SelfBench: front,pregrasp)")
    a = ap.parse_args()
    a.stages = a.stages.split(",")
    td = TensorDeviceType()
    S = Path(a.simple)
    for line in open(a.rows):
        row = json.loads(line)
        print(json.dumps(check(a, S, td, row)), flush=True)


if __name__ == "__main__":
    main()
