"""selfbench_route_20261128 step 2a (curobo_avoid_20261120/prep2.py for SelfBench): each episode's state at the start of the
front-waypoint reach and the pregrasp it ends at, for the cuRobo planner (plan2.py, SIMPLE's venv).

    cd $REPO && PYTHONPATH=src $SIM_PY -I sb_prep_route.py <film dir> <rows jsonl> <scene dir> <out>

From the film (--film of the RD2r run): the first frame of phase "front" (reach() holds GR.PRE_S there before the command) set
into the scene's MuJoCo model joint by joint: the robot's hinge joints by name, the pelvis pose, the right wrist-yaw link's
pose. From the row: the pregrasp stage's wanted jaw centre (goal_mm) and rotation (rot_want), the wrist-yaw pose that puts the
jaw centre there (OFF = REACH_HAND_OFF), the believed and true pelvis at the stance (bel -> bel_*, as plan2.seen wants them).
No table (SelfBench's furniture is the world's static body): table_pos/size are a far-away dummy box, so plan2's clearance to
"the true table" is meaningless here. -> <out>/prep_<name>.npz
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

FILMS, ROWS, SCENES, OUT = (Path(x) for x in sys.argv[1:5])
OUT.mkdir(parents=True, exist_ok=True)
OFF = np.array([0.0415, 0.0, 0.0])
LINKS = ("right_wrist_yaw_link", "right_wrist_pitch_link", "right_elbow_link", "right_shoulder_yaw_link", "right_hand_palm_link", "torso_link")
size = {0: 7, 1: 4, 2: 1, 3: 1}
for line in open(ROWS):
    row = json.loads(line)
    name = f"SelfBench_L{row['level']}_e{row['index']}"
    pre = [s for s in row.get("stages", []) if s.get("stage") == "pregrasp"]
    film = FILMS / f"{name}_perception_direct.npz"
    if not pre or "goal_mm" not in pre[0] or not film.exists() or "bel" not in row:
        print(name, "no pregrasp / film / bel:", row.get("why"))
        continue
    pre = pre[0]
    z = np.load(film)
    ph = z["phase"]
    k = int(np.flatnonzero(ph == "front")[0]) if (ph == "front").any() else int(np.flatnonzero(ph == "pregrasp")[0])
    m = mujoco.MjModel.from_xml_path(str(SCENES / name / "scene_locomani.xml"))
    d = mujoco.MjData(m)
    for n, a, t in zip([str(x) for x in z["jnt"]], z["jnt_adr"], z["jnt_type"]):
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0:
            d.qpos[m.jnt_qposadr[j] : m.jnt_qposadr[j] + size[int(t)]] = z["qpos"][k][a : a + size[int(t)]]
    mujoco.mj_forward(m, d)
    root = m.body_rootid[m.body("pelvis").id]
    names, vals = [], []
    for j in range(m.njnt):
        if m.body_rootid[m.jnt_bodyid[j]] == root and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            names.append(m.joint(j).name)
            vals.append(float(d.qpos[m.jnt_qposadr[j]]))
    pel, wr = m.body("pelvis").id, m.body("right_wrist_yaw_link").id
    Rw = d.xmat[wr].reshape(3, 3)
    goal_jaw = np.asarray(pre["goal_mm"]) / 1000
    R_want = np.asarray(pre["rot_want"])
    bel = row["bel"]
    links = {n: d.xpos[m.body(n).id].copy() for n in LINKS if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0}
    np.savez_compressed(
        OUT / f"prep_{name}.npz", names=np.array(names), q=np.array(vals), pelvis_p=d.xpos[pel].copy(), pelvis_R=d.xmat[pel].reshape(3, 3).copy(),
        wrist_p=d.xpos[wr].copy(), wrist_R=Rw.copy(), jaw_p=d.xpos[wr] + Rw @ OFF, goal_jaw=goal_jaw, goal_R=R_want,
        goal_wrist=goal_jaw - R_want @ OFF, pre_err_cm=pre["err_cm"], link_names=np.array(list(links)), link_p=np.array(list(links.values())),
        table_pos=np.array([0.0, 0.0, -5.0]), table_size=np.array([0.1, 0.1, 0.1]), t_frame=float(z["t"][k]), OFF=OFF,
        bel_pb=np.array(bel["pb"]), bel_yb=bel["yb"], bel_pt=np.array(bel["pt"]), bel_yt=bel["yt"],
    )  # fmt: skip
    print(name, "frame", k, "t", round(float(z["t"][k]), 2), "joints", len(names), "wrist->goal cm",
          round(100 * float(np.linalg.norm(goal_jaw - R_want @ OFF - d.xpos[wr])), 1), "pregrasp err", pre["err_cm"])
