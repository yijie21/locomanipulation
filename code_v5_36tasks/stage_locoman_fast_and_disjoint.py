"""Stage LocoMan meshes/XMLs to fast vePFS (33x faster scene load) & build strict >=8mm 36-task disjoint splits."""
from __future__ import annotations

import csv, json, os, shutil, time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
import mujoco

SRC_REPO = Path("/ml-platform-auto-created-required-2111674479-cn-shanghai/yijie/datasets/LocoMan/LocoMan_full")
FAST_REPO = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/LocoMan_fast")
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

def copy_tree_parallel(subdirs: list[str]) -> None:
    t0 = time.time()
    file_pairs = []
    for sub in subdirs:
        sroot = SRC_REPO / sub
        for dirpath, _, filenames in os.walk(sroot):
            rel_dir = Path(dirpath).relative_to(SRC_REPO)
            (FAST_REPO / rel_dir).mkdir(parents=True, exist_ok=True)
            for fn in filenames:
                sp = Path(dirpath) / fn
                dp = FAST_REPO / rel_dir / fn
                if not dp.exists() or dp.stat().st_size != sp.stat().st_size:
                    file_pairs.append((sp, dp))
    print("[StageFast] Copying %d asset/eval files to %s..." % (len(file_pairs), FAST_REPO), flush=True)
    def _cp(pair):
        shutil.copy2(pair[0], pair[1])
    with ThreadPoolExecutor(max_workers=24) as ex:
        list(ex.map(_cp, file_pairs))
    print("[StageFast] Copied %d files in %.1fs" % (len(file_pairs), time.time() - t0), flush=True)

def parse_xml_body_pos_quat(xml_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    tree = ET.parse(xml_path)
    out = {}
    for elem in tree.getroot().iter("body"):
        nm = elem.attrib.get("name", "")
        if nm and is_env_body(nm):
            p_str = elem.attrib.get("pos", "0 0 0")
            q_str = elem.attrib.get("quat", "1 0 0 0")
            pos = np.array([float(x) for x in p_str.split()], dtype=np.float64)
            quat = np.array([float(x) for x in q_str.split()], dtype=np.float64)
            out[nm] = (pos, quat)
    return out

def fast_read_first_qpos(csv_path: Path):
    with csv_path.open("rb") as fb:
        hdr_line = fb.readline().decode("utf-8", errors="ignore")
        r0_line = fb.readline().decode("utf-8", errors="ignore")
    hdr = next(csv.reader([hdr_line]))
    qcols = [i for i, h in enumerate(hdr) if h.startswith("qpos:")]
    r0 = next(csv.reader([r0_line]))
    return np.array([float(r0[i]) for i in qcols], dtype=np.float64)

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
        if len(tail) > 10:
            raw_lines.extend(tail[-10::2])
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

def process_one_task(tid: str):
    eval_root = FAST_REPO / "data/eval_tasks_six_categories" / tid
    raw_root_src = SRC_REPO / "data/raw_trajectories" / tid

    me0 = mujoco.MjModel.from_xml_path(str(eval_root / "scene_00/scene_43dof.xml"))
    bnames = []
    for b in range(1, me0.nbody):
        bn = mujoco.mj_id2name(me0, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if is_env_body(bn) and not bn.endswith("_mount"):
            bnames.append(bn)
    if not bnames:
        for b in range(1, me0.nbody):
            bn = mujoco.mj_id2name(me0, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if is_env_body(bn):
                bnames.append(bn)

    eval_sigs_env = []
    eval_sigs_full = []
    for s in range(20):
        me = mujoco.MjModel.from_xml_path(str(eval_root / f"scene_{s:02d}/scene_43dof.xml"))
        de = mujoco.MjData(me)
        mujoco.mj_forward(me, de)
        pts_env = [de.xpos[mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, bn)].copy() for bn in bnames if mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0]
        e_vec = np.concatenate(pts_env, axis=0) if pts_env else de.qpos[0:3].copy()
        eval_sigs_env.append(e_vec)
        eval_sigs_full.append(np.concatenate([de.qpos[0:3].copy(), e_vec], axis=0))
    eval_sigs_env = np.stack(eval_sigs_env, axis=0)
    eval_sigs_full = np.stack(eval_sigs_full, axis=0)
    env_varies = float(np.std(eval_sigs_env, axis=0).max()) > 1e-3

    recs = sorted([d for d in raw_root_src.iterdir() if d.is_dir()])
    # Stage XMLs for this task to FAST_REPO first so MjModel loads from vePFS in <0.15s!
    fast_xmls = []
    for rec in recs:
        sp_xml = rec / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
        dp_xml = FAST_REPO / "data/raw_trajectories" / tid / rec.name / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
        dp_xml.parent.mkdir(parents=True, exist_ok=True)
        if not dp_xml.exists() or dp_xml.stat().st_size != sp_xml.stat().st_size:
            shutil.copy2(sp_xml, dp_xml)
        fast_xmls.append(dp_xml)

    m_raw = mujoco.MjModel.from_xml_path(str(fast_xmls[0]))
    d_raw = mujoco.MjData(m_raw)
    orig_bpos = m_raw.body_pos.copy()
    orig_bquat = m_raw.body_quat.copy()

    disjoint_entries = []
    matched_count = 0
    for ri, (rec, fxml) in enumerate(zip(recs, fast_xmls)):
        q_init = fast_read_first_qpos(rec / "data.csv")
        if len(q_init) != m_raw.nq:
            m_raw = mujoco.MjModel.from_xml_path(str(fxml))
            d_raw = mujoco.MjData(m_raw)
            orig_bpos = m_raw.body_pos.copy()
            orig_bquat = m_raw.body_quat.copy()
        else:
            m_raw.body_pos[:] = orig_bpos
            m_raw.body_quat[:] = orig_bquat
            for nm, (pos, quat) in parse_xml_body_pos_quat(fxml).items():
                bid = mujoco.mj_name2id(m_raw, mujoco.mjtObj.mjOBJ_BODY, nm)
                if bid >= 0:
                    m_raw.body_pos[bid] = pos
                    m_raw.body_quat[bid] = quat
        d_raw.qpos[:] = q_init
        mujoco.mj_forward(m_raw, d_raw)
        pts_env = [d_raw.xpos[mujoco.mj_name2id(m_raw, mujoco.mjtObj.mjOBJ_BODY, bn)].copy() for bn in bnames if mujoco.mj_name2id(m_raw, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0]
        e_vec = np.concatenate(pts_env, axis=0) if pts_env else d_raw.qpos[0:3].copy()
        if env_varies:
            min_dist = float(np.linalg.norm(eval_sigs_env - e_vec[None, :], axis=1).min())
        else:
            f_vec = np.concatenate([d_raw.qpos[0:3].copy(), e_vec], axis=0)
            min_dist = float(np.linalg.norm(eval_sigs_full - f_vec[None, :], axis=1).min())

        if min_dist < 8e-3:
            matched_count += 1
            continue
        disjoint_entries.append({
            "raw_index": ri,
            "rec_name": rec.name,
            "xml_rel_to_data": str(fxml.relative_to(FAST_REPO / "data")),
            "init_qpos": [round(float(x), 6) for x in q_init],
            "min_world_dist_to_eval20_m": round(min_dist, 5),
        })

    # Sample 12 demos densely using FAST_REPO MjModel!
    jnt_stats = {}
    body_end_z = {}
    body_peak_z = {}
    body_disp_xy = {}
    pelvis_end_rel = []
    for rec, fxml in zip(recs[:12], fast_xmls[:12]):
        mr = mujoco.MjModel.from_xml_path(str(fxml))
        dr = mujoco.MjData(mr)
        qs = fast_sample_dense_qpos(rec / "data.csv", n_mid=24)
        if len(qs) < 3 or len(qs[0]) != mr.nq:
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
            jnt_stats.setdefault(jn, []).append({"v0": lst[0], "vmin": min(lst), "vmax": max(lst), "vend3": float(np.mean(lst[-3:]))})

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
    copy_tree_parallel(["mujoco", "sonic", "data/eval_tasks_six_categories"])
    timeouts = json.loads((FAST_REPO / "data/eval_tasks_six_categories/eval_timeouts.json").read_text())["sonic_1_1"]
    tids = sorted(timeouts.keys())
    manifest = {}
    calibs = {}
    with ProcessPoolExecutor(max_workers=24) as ex:
        for tid, disj, cal in ex.map(process_one_task, tids):
            manifest[tid] = disj
            calibs[tid] = cal
            print("[Disjoint36] %-34s: raw=%3d, overlap_removed=%2d, disjoint_train=%3d" % (
                tid, cal["total_raw"], cal["eval_overlap_filtered"], cal["disjoint_count"]
            ), flush=True)
    (OUT_DIR / "train_disjoint_scenes_36tasks.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUT_DIR / "calib_36task_stats.json").write_text(json.dumps(calibs, indent=2) + "\n")
    tot = sum(len(v) for v in manifest.values())
    print("ALL DONE in %.1fs! Total strict disjoint scenes across 36 tasks: %d" % (time.time() - t0, tot), flush=True)

if __name__ == "__main__":
    main()
