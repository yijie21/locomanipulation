import csv, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path("/ml-platform-auto-created-required-2111674479-cn-shanghai/yijie/datasets/LocoMan/LocoMan_full/data")
EVAL = ROOT / "eval_tasks_six_categories"
RAW = ROOT / "raw_trajectories"
timeouts = json.loads((EVAL / "eval_timeouts.json").read_text())["sonic_1_1"]
profiles = json.loads((EVAL / "task_profiles.json").read_text())

ROBOT_PREFIXES = (
    "pelvis", "imu", "torso", "head", "waist",
    "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle",
    "left_shoulder", "left_elbow", "left_wrist", "left_hand", "left_rubber",
    "right_shoulder", "right_elbow", "right_wrist", "right_hand", "right_rubber",
    "logo", "d435", "mid360"
)

def is_env_name(nm: str) -> bool:
    if not nm or nm == "world":
        return False
    low = nm.lower()
    return not any(low.startswith(p) for p in ROBOT_PREFIXES)

def fast_sample_csv_qpos(csv_path: Path):
    sz = csv_path.stat().st_size
    with csv_path.open("rb") as fb:
        hdr_line = fb.readline().decode("utf-8", errors="ignore")
        first_line = fb.readline().decode("utf-8", errors="ignore")
        lines_sample = [first_line]
        for frac in (0.20, 0.40, 0.60, 0.80):
            fb.seek(max(0, int(sz * frac)))
            fb.readline()
            ln = fb.readline().decode("utf-8", errors="ignore")
            if ln.strip():
                lines_sample.append(ln)
        fb.seek(max(0, sz - 16384))
        tail_lines = [x for x in fb.read().decode("utf-8", errors="ignore").splitlines() if x.strip()]
        if tail_lines:
            lines_sample.append(tail_lines[-1])
    hdr = next(csv.reader([hdr_line]))
    qcols = [i for i, h in enumerate(hdr) if h.startswith("qpos:")]
    qs = []
    for ln in lines_sample:
        row = next(csv.reader([ln]))
        if len(row) == len(hdr):
            qs.append(np.array([float(row[i]) for i in qcols], dtype=np.float64))
    return qs

def analyze_one(tid: str):
    xml_eval = EVAL / tid / "scene_00/scene_43dof.xml"
    m = mujoco.MjModel.from_xml_path(str(xml_eval))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    env_bodies = []
    for b in range(1, m.nbody):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
        if is_env_name(bn):
            jnum = int(m.body_jntnum[b])
            jnames = []
            for ji in range(jnum):
                jid = int(m.body_jntadr[b] + ji)
                jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid) or f"jnt_{jid}"
                jnames.append((jn, int(m.jnt_type[jid]), int(m.jnt_qposadr[jid])))
            geoms = []
            for gi in range(int(m.body_geomnum[b])):
                gid = int(m.body_geomadr[b] + gi)
                gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
                geoms.append((gn, int(m.geom_type[gid]), [round(float(x), 4) for x in m.geom_size[gid]], [round(float(x), 4) for x in d.geom_xpos[gid]]))
            env_bodies.append({
                "body": bn,
                "xpos0": [round(float(x), 4) for x in d.xpos[b]],
                "joints": jnames,
                "geoms": geoms[:10],
            })

    recs = sorted([p for p in (RAW / tid).iterdir() if p.is_dir()])[:10]
    m_r = mujoco.MjModel.from_xml_path(str(recs[0] / "model_snapshot/mujoco/model/g1/scene_43dof.xml"))
    d_r = mujoco.MjData(m_r)

    body_deltas = {}
    joint_trajs = {}
    pelvis_deltas = []
    pelvis_z_end = []
    for rec in recs:
        xml_r = rec / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
        qs = fast_sample_csv_qpos(rec / "data.csv")
        if not qs:
            continue
        if len(qs[0]) != m_r.nq:
            m_r = mujoco.MjModel.from_xml_path(str(xml_r))
            d_r = mujoco.MjData(m_r)
        d_r.qpos[:] = qs[0]; mujoco.mj_forward(m_r, d_r)
        p0 = d_r.qpos[0:3].copy()
        bpos0 = {mujoco.mj_id2name(m_r, mujoco.mjtObj.mjOBJ_BODY, b): d_r.xpos[b].copy() for b in range(1, m_r.nbody) if is_env_name(mujoco.mj_id2name(m_r, mujoco.mjtObj.mjOBJ_BODY, b) or "")}

        d_r.qpos[:] = qs[-1]; mujoco.mj_forward(m_r, d_r)
        p1 = d_r.qpos[0:3].copy()
        pelvis_deltas.append((p1 - p0).tolist())
        pelvis_z_end.append(float(p1[2]))
        for bn, x0 in bpos0.items():
            bid = mujoco.mj_name2id(m_r, mujoco.mjtObj.mjOBJ_BODY, bn)
            x1 = d_r.xpos[bid].copy()
            body_deltas.setdefault(bn, []).append({"x0": x0.tolist(), "x1": x1.tolist(), "dx": (x1 - x0).tolist()})

        for b_info in env_bodies:
            for jn, jt, qadr in b_info["joints"]:
                if jt in (2, 3):
                    jid = mujoco.mj_name2id(m_r, mujoco.mjtObj.mjOBJ_JOINT, jn)
                    if jid >= 0:
                        qa = int(m_r.jnt_qposadr[jid])
                        vals = [float(q[qa]) for q in qs]
                        joint_trajs.setdefault(jn, []).append({"v0": vals[0], "vmin": min(vals), "vmax": max(vals), "v1": vals[-1]})

    mov_summary = {}
    for bn, lst in body_deltas.items():
        dxs = np.array([x["dx"] for x in lst])
        x0s = np.array([x["x0"] for x in lst])
        x1s = np.array([x["x1"] for x in lst])
        mean_norm = float(np.linalg.norm(dxs, axis=1).mean())
        if mean_norm > 0.015:
            mov_summary[bn] = {
                "mean_disp_m": round(mean_norm, 4),
                "mean_x0": [round(float(v), 4) for v in x0s.mean(axis=0)],
                "mean_dx": [round(float(v), 4) for v in dxs.mean(axis=0)],
                "mean_x1": [round(float(v), 4) for v in x1s.mean(axis=0)],
                "min_z1": round(float(x1s[:, 2].min()), 4),
                "max_z1": round(float(x1s[:, 2].max()), 4),
            }
    jnt_summary = {}
    for jn, lst in joint_trajs.items():
        v0 = np.mean([x["v0"] for x in lst])
        vmin = np.mean([x["vmin"] for x in lst])
        vmax = np.mean([x["vmax"] for x in lst])
        v1 = np.mean([x["v1"] for x in lst])
        if max(abs(vmax - v0), abs(vmin - v0)) > 0.015:
            jnt_summary[jn] = {"v0": round(float(v0), 4), "vmin": round(float(vmin), 4), "vmax": round(float(vmax), 4), "v1": round(float(v1), 4)}

    p_arr = np.array(pelvis_deltas)
    return tid, {
        "prompt": profiles[tid]["prompt"],
        "timeout_s": timeouts[tid],
        "training_episodes": profiles[tid]["training_episodes"],
        "pelvis_mean_dx": [round(float(v), 4) for v in p_arr.mean(axis=0)],
        "pelvis_min_z1": round(float(min(pelvis_z_end)), 4),
        "env_bodies": env_bodies,
        "moving_bodies": mov_summary,
        "moving_joints": jnt_summary,
    }

def main():
    t0 = time.time()
    tids = sorted(timeouts.keys())
    report = {}
    with ProcessPoolExecutor(max_workers=18) as ex:
        for tid, res in ex.map(analyze_one, tids):
            report[tid] = res
            p_str = res["prompt"][:42]
            mb = list(res["moving_bodies"].keys())
            mj = list(res["moving_joints"].keys())
            print(f"{tid:34s} | {p_str:42s} | B={mb} | J={mj}", flush=True)

    out_p = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/code_v5_36tasks/raw_36task_physics_audit.json")
    out_p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Done all 36 tasks in {time.time()-t0:.1f}s -> {out_p}")

if __name__ == "__main__":
    main()
