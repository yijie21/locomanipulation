"""Build strict >=8mm disjoint train_raw manifest for all 36 tasks & extract exact local-frame demo distributions."""
from __future__ import annotations

import csv, json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path("/ml-platform-auto-created-required-2111674479-cn-shanghai/yijie/datasets/LocoMan/LocoMan_full/data")
RAW_ROOT = ROOT / "raw_trajectories"
EVAL_ROOT = ROOT / "eval_tasks_six_categories"
OUT_DIR = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/code_v5_36tasks")

ROBOT_PREFIXES = (
    "pelvis", "imu", "torso", "head", "waist",
    "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle",
    "left_shoulder", "left_elbow", "left_wrist", "left_hand", "left_rubber",
    "right_shoulder", "right_elbow", "right_wrist", "right_hand", "right_rubber",
    "logo", "d435", "mid360"
)

def is_env_body(nm: str) -> bool:
    if not nm or nm == "world":
        return False
    low = nm.lower()
    return not any(low.startswith(p) for p in ROBOT_PREFIXES)

def get_scene_env_bodies(m: mujoco.MjModel) -> list[str]:
    out = []
    for b in range(1, m.nbody):
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if is_env_body(bn) and not bn.endswith("_mount"):
            out.append(bn)
    if not out:
        for b in range(1, m.nbody):
            bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if is_env_body(bn):
                out.append(bn)
    return out

def scene_sig(m: mujoco.MjModel, d: mujoco.MjData, bnames: list[str]) -> np.ndarray:
    mujoco.mj_forward(m, d)
    pts = [d.qpos[0:3].copy()]  # Include robot base xyz so obstacle/door scenes with fixed props also separate!
    for bn in bnames:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)
        if bid >= 0:
            pts.append(d.xpos[bid].copy())
    return np.concatenate(pts, axis=0)

def fast_read_first_qpos(csv_path: Path, qcols_cached=None):
    with csv_path.open("rb") as fb:
        hdr_line = fb.readline().decode("utf-8", errors="ignore")
        r0_line = fb.readline().decode("utf-8", errors="ignore")
    if qcols_cached is None:
        hdr = next(csv.reader([hdr_line]))
        qcols = [i for i, h in enumerate(hdr) if h.startswith("qpos:")]
    else:
        qcols = qcols_cached
    r0 = next(csv.reader([r0_line]))
    return np.array([float(r0[i]) for i in qcols], dtype=np.float64), qcols

def fast_sample_dense_qpos(csv_path: Path, n_mid: int = 24):
    sz = csv_path.stat().st_size
    with csv_path.open("rb") as fb:
        hdr_line = fb.readline().decode("utf-8", errors="ignore")
        first_line = fb.readline().decode("utf-8", errors="ignore")
        raw_lines = [first_line]
        for k in range(1, n_mid + 1):
            fb.seek(max(0, int(sz * (k / (n_mid + 2)))))
            fb.readline()
            ln = fb.readline().decode("utf-8", errors="ignore")
            if ln.strip():
                raw_lines.append(ln)
        fb.seek(max(0, sz - 32768))
        tail = [x for x in fb.read().decode("utf-8", errors="ignore").splitlines()[1:] if x.strip()]
        if len(tail) > 12:
            raw_lines.extend(tail[-12::2])
        elif tail:
            raw_lines.extend(tail)
    hdr = next(csv.reader([hdr_line]))
    qcols = [i for i, h in enumerate(hdr) if h.startswith("qpos:")]
    out = []
    for ln in raw_lines:
        row = next(csv.reader([ln]))
        if len(row) == len(hdr):
            out.append(np.array([float(row[i]) for i in qcols], dtype=np.float64))
    return out

def process_task(tid: str):
    me0 = mujoco.MjModel.from_xml_path(str(EVAL_ROOT / tid / "scene_00/scene_43dof.xml"))
    bnames = get_scene_env_bodies(me0)

    # Note: for the 6 original tasks, check purely env bodies if env bodies move across scenes; if eval scenes only vary object/robot pose, scene_sig captures both!
    # Wait: let us check BOTH env-only sig AND env+pelvis sig!
    eval_sigs_env = []
    eval_sigs_full = []
    for s in range(20):
        me = mujoco.MjModel.from_xml_path(str(EVAL_ROOT / tid / f"scene_{s:02d}/scene_43dof.xml"))
        de = mujoco.MjData(me)
        mujoco.mj_forward(me, de)
        pts_env = [de.xpos[mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, bn)].copy() for bn in bnames if mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0]
        eval_sigs_env.append(np.concatenate(pts_env, axis=0) if pts_env else de.qpos[0:3].copy())
        eval_sigs_full.append(scene_sig(me, de, bnames))
    eval_sigs_env = np.stack(eval_sigs_env, axis=0)
    eval_sigs_full = np.stack(eval_sigs_full, axis=0)
    # Check if env bodies themselves vary across the 20 eval scenes
    env_varies = float(np.std(eval_sigs_env, axis=0).max()) > 1e-3

    recs = sorted([d for d in (RAW_ROOT / tid).iterdir() if d.is_dir()])
    m_raw = mujoco.MjModel.from_xml_path(str(recs[0] / "model_snapshot/mujoco/model/g1/scene_43dof.xml"))
    d_raw = mujoco.MjData(m_raw)

    disjoint_entries = []
    matched_count = 0
    qcols = None
    for ri, rec in enumerate(recs):
        xml_p = rec / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
        q_init, qcols = fast_read_first_qpos(rec / "data.csv", None)
        if len(q_init) != m_raw.nq:
            m_raw = mujoco.MjModel.from_xml_path(str(xml_p))
            d_raw = mujoco.MjData(m_raw)
        # Caution: some scenes encode object positions in XML body_pos rather than qpos! Reload XML when env_bodies have 0 joints!
        has_free_env = any(m_raw.body_jntnum[mujoco.mj_name2id(m_raw, mujoco.mjtObj.mjOBJ_BODY, bn)] > 0 for bn in bnames if mujoco.mj_name2id(m_raw, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0)
        if not has_free_env:
            m_raw = mujoco.MjModel.from_xml_path(str(xml_p))
            d_raw = mujoco.MjData(m_raw)
        d_raw.qpos[:] = q_init
        mujoco.mj_forward(m_raw, d_raw)
        if env_varies:
            pts_env = [d_raw.xpos[mujoco.mj_name2id(m_raw, mujoco.mjtObj.mjOBJ_BODY, bn)].copy() for bn in bnames if mujoco.mj_name2id(m_raw, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0]
            sig = np.concatenate(pts_env, axis=0)
            min_dist = float(np.linalg.norm(eval_sigs_env - sig[None, :], axis=1).min())
        else:
            sig = scene_sig(m_raw, d_raw, bnames)
            min_dist = float(np.linalg.norm(eval_sigs_full - sig[None, :], axis=1).min())

        if min_dist < 8e-3:
            matched_count += 1
            continue
        disjoint_entries.append({
            "raw_index": ri,
            "rec_name": rec.name,
            "xml_rel_to_data": str(xml_p.relative_to(ROOT)),
            "init_qpos": [round(float(x), 6) for x in q_init],
            "min_world_dist_to_eval20_m": round(min_dist, 5),
        })

    # Also sample 16 human demos densely to get exact peak & end-of-demo joint/body stats!
    demo_samples = recs[:16]
    jnt_stats = {}
    body_end_z = {}
    body_peak_z = {}
    body_disp_xy = {}
    pelvis_end_rel = []
    for rec in demo_samples:
        xml_p = rec / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
        mr = mujoco.MjModel.from_xml_path(str(xml_p))
        dr = mujoco.MjData(mr)
        qs = fast_sample_dense_qpos(rec / "data.csv", n_mid=24)
        if len(qs) < 3:
            continue
        dr.qpos[:] = qs[0]; mujoco.mj_forward(mr, dr)
        p0 = dr.qpos[0:3].copy()
        b0 = {bn: dr.xpos[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, bn)].copy() for bn in bnames if mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0}
        b_z_traj = {bn: [] for bn in b0}
        b_xy_traj = {bn: [] for bn in b0}
        j_traj = {}
        for jid in range(mr.njnt):
            jn = mujoco.mj_id2name(mr, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            if is_env_body(jn) and int(mr.jnt_type[jid]) in (2, 3):
                j_traj[jn] = (int(mr.jnt_qposadr[jid]), [])
        for q in qs:
            dr.qpos[:] = q; mujoco.mj_forward(mr, dr)
            for bn in b0:
                pos = dr.xpos[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, bn)]
                b_z_traj[bn].append(float(pos[2]))
                b_xy_traj[bn].append(float(np.linalg.norm(pos[:2] - b0[bn][:2])))
            for jn, (qa, lst) in j_traj.items():
                lst.append(float(q[qa]))
        pelvis_end_rel.append((dr.qpos[0:3] - p0).tolist())
        for bn in b0:
            body_end_z.setdefault(bn, []).append(b_z_traj[bn][-1])
            body_peak_z.setdefault(bn, []).append(max(b_z_traj[bn]) - b_z_traj[bn][0])
            body_disp_xy.setdefault(bn, []).append(b_xy_traj[bn][-1])
        for jn, (qa, lst) in j_traj.items():
            jnt_stats.setdefault(jn, []).append({"v0": lst[0], "vmin": min(lst), "vmax": max(lst), "vend": lst[-1], "vend3": float(np.mean(lst[-3:]))})

    calib = {
        "total_raw": len(recs),
        "eval_overlap_filtered": matched_count,
        "disjoint_count": len(disjoint_entries),
        "pelvis_dx_p10": [round(float(x), 4) for x in np.percentile(pelvis_end_rel, 10, axis=0)] if pelvis_end_rel else [],
        "pelvis_dx_p50": [round(float(x), 4) for x in np.percentile(pelvis_end_rel, 50, axis=0)] if pelvis_end_rel else [],
        "joints": {
            jn: {
                "v0_med": round(float(np.median([x["v0"] for x in lst])), 4),
                "vmin_p90": round(float(np.percentile([x["vmin"] for x in lst], 90)), 4),
                "vmax_p10": round(float(np.percentile([x["vmax"] for x in lst], 10)), 4),
                "vend_p10": round(float(np.percentile([x["vend3"] for x in lst], 10)), 4),
                "vend_p50": round(float(np.percentile([x["vend3"] for x in lst], 50)), 4),
                "vend_p90": round(float(np.percentile([x["vend3"] for x in lst], 90)), 4),
            }
            for jn, lst in jnt_stats.items()
        },
        "bodies": {
            bn: {
                "end_z_p10": round(float(np.percentile(body_end_z[bn], 10)), 4),
                "end_z_p50": round(float(np.percentile(body_end_z[bn], 50)), 4),
                "end_z_p90": round(float(np.percentile(body_end_z[bn], 90)), 4),
                "peak_dz_p10": round(float(np.percentile(body_peak_z[bn], 10)), 4),
                "disp_xy_p10": round(float(np.percentile(body_disp_xy[bn], 10)), 4),
                "disp_xy_p50": round(float(np.percentile(body_disp_xy[bn], 50)), 4),
            }
            for bn in body_end_z
            if float(np.percentile(body_disp_xy[bn], 50)) > 0.015 or float(np.percentile(body_peak_z[bn], 50)) > 0.015
        },
    }
    return tid, disjoint_entries, calib

def main():
    t0 = time.time()
    timeouts = json.loads((EVAL_ROOT / "eval_timeouts.json").read_text())["sonic_1_1"]
    tids = sorted(timeouts.keys())
    manifest = {}
    calibs = {}
    with ProcessPoolExecutor(max_workers=24) as ex:
        for tid, disj, cal in ex.map(process_task, tids):
            manifest[tid] = disj
            calibs[tid] = cal
            print("[Disjoint36] %-34s: raw=%3d, overlap_removed=%2d, disjoint_train=%3d" % (tid, cal["total_raw"], cal["eval_overlap_filtered"], cal["disjoint_count"]), flush=True)

    (OUT_DIR / "train_disjoint_scenes_36tasks.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT_DIR / "calib_36task_stats.json").write_text(json.dumps(calibs, indent=2) + "\n")
    tot_disj = sum(len(v) for v in manifest.values())
    print(f"Saved train_disjoint_scenes_36tasks.json ({tot_disj} strict disjoint scenes across 36 tasks) in {time.time()-t0:.1f}s!")

if __name__ == "__main__":
    main()
