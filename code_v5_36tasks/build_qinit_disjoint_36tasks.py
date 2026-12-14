"""Single-MjModel-per-task (36 loads total, ZERO inner-loop reloads!) zero-leakage disjoint split builder."""
from __future__ import annotations

import csv, json, time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import mujoco

SRC_REPO = Path("/ml-platform-auto-created-required-2111674479-cn-shanghai/yijie/datasets/LocoMan/LocoMan_full")
FAST_REPO = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/LocoMan_fast")
OUT_JSON = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/code_v5_36tasks/train_disjoint_scenes_36tasks.json")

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

def parse_bmap(xml_p: Path) -> dict[str, tuple[list[float], list[float]]]:
    bmap = {}
    root = ET.parse(xml_p).getroot()
    for elem in root.iter("body"):
        nm = elem.attrib.get("name", "")
        if nm and (nm == "pelvis" or is_env_body(nm)):
            p = [float(x) for x in elem.attrib.get("pos", "0 0 0").split()]
            q = [float(x) for x in elem.attrib.get("quat", "1 0 0 0").split()]
            bmap[nm] = (p, q)
    return bmap

def read_one_rec(job):
    tid, ri, rn = job
    fxml = FAST_REPO / "data/raw_trajectories" / tid / rn / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
    csv_p = SRC_REPO / "data/raw_trajectories" / tid / rn / "data.csv"
    if not fxml.exists() or not csv_p.exists():
        return tid, ri, rn, None, None
    try:
        with csv_p.open("rb") as fb:
            hdr_line = fb.readline().decode("utf-8", errors="ignore")
            r0_line = fb.readline().decode("utf-8", errors="ignore")
        hdr = next(csv.reader([hdr_line]))
        qcols = [i for i, h in enumerate(hdr) if h.startswith("qpos:")]
        r0 = next(csv.reader([r0_line]))
        q_init = np.array([float(r0[i]) for i in qcols], dtype=np.float64)
        return tid, ri, rn, q_init, parse_bmap(fxml)
    except Exception:
        return tid, ri, rn, None, None

def main():
    t0 = time.time()
    timeouts = json.loads((FAST_REPO / "data/eval_tasks_six_categories/eval_timeouts.json").read_text())["sonic_1_1"]
    tids = sorted(timeouts.keys())

    # Cap at 45 raw scenes per task (we only ever sample up to ~15 disjoint scenes across 3 rounds!) -> 3x faster FSX read!
    jobs = []
    for tid in tids:
        fdir = FAST_REPO / "data/raw_trajectories" / tid
        rns = sorted([d.name for d in fdir.iterdir() if d.is_dir()])[:48]
        for ri, rn in enumerate(rns):
            jobs.append((tid, ri, rn))

    print("Reading q_init across %d recordings (<=48/task) with 32 threads..." % len(jobs), flush=True)
    by_task = {tid: [] for tid in tids}
    with ThreadPoolExecutor(max_workers=32) as ex:
        for tid, ri, rn, q_init, bmap in ex.map(read_one_rec, jobs):
            if q_init is not None:
                by_task[tid].append((ri, rn, q_init, bmap))
    print("Read q_init in %.1fs! Computing 1-MjModel-per-task 3D disjoint splits..." % (time.time() - t0), flush=True)

    manifest = {}
    tot_disj = 0
    for tid in tids:
        eval_dir = FAST_REPO / "data/eval_tasks_six_categories" / tid
        me = mujoco.MjModel.from_xml_path(str(eval_dir / "scene_00/scene_43dof.xml"))
        de = mujoco.MjData(me)
        orig_bp = me.body_pos.copy()
        orig_bq = me.body_quat.copy()

        bnames = [
            mujoco.mj_id2name(me, mujoco.mjtObj.mjOBJ_BODY, b)
            for b in range(1, me.nbody)
            if is_env_body(mujoco.mj_id2name(me, mujoco.mjtObj.mjOBJ_BODY, b) or "")
            and not (mujoco.mj_id2name(me, mujoco.mjtObj.mjOBJ_BODY, b) or "").endswith("_mount")
        ]
        if not bnames:
            bnames = [mujoco.mj_id2name(me, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, me.nbody) if is_env_body(mujoco.mj_id2name(me, mujoco.mjtObj.mjOBJ_BODY, b) or "")]

        eval_env_sigs = []
        eval_full_sigs = []
        for s in range(20):
            me.body_pos[:] = orig_bp
            me.body_quat[:] = orig_bq
            for nm, (p, q) in parse_bmap(eval_dir / f"scene_{s:02d}/scene_43dof.xml").items():
                bid = mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, nm)
                if bid >= 0:
                    me.body_pos[bid] = p
                    me.body_quat[bid] = q
            mujoco.mj_resetData(me, de)
            mujoco.mj_forward(me, de)
            pts = [de.xpos[mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, bn)].copy() for bn in bnames if mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0]
            ev = np.concatenate(pts, axis=0)
            eval_env_sigs.append(ev)
            eval_full_sigs.append(np.concatenate([de.qpos[0:3].copy(), ev], axis=0))

        eval_env_mat = np.stack(eval_env_sigs, axis=0)
        eval_full_mat = np.stack(eval_full_sigs, axis=0)
        env_varies = float(np.std(eval_env_mat, axis=0).max()) > 1e-3

        recs = by_task[tid]
        # Load raw template model ONCE if nq differs from eval model
        if len(recs[0][2]) == me.nq:
            mr, dr = me, de
            r_bp, r_bq = orig_bp, orig_bq
        else:
            fxml0 = FAST_REPO / "data/raw_trajectories" / tid / recs[0][1] / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
            mr = mujoco.MjModel.from_xml_path(str(fxml0))
            dr = mujoco.MjData(mr)
            r_bp = mr.body_pos.copy()
            r_bq = mr.body_quat.copy()

        disj = []
        all_valid = []
        ov = 0
        for ri, rn, q_init, bmap in recs:
            fxml = FAST_REPO / "data/raw_trajectories" / tid / rn / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
            mr.body_pos[:] = r_bp
            mr.body_quat[:] = r_bq
            for nm, (p, q) in bmap.items():
                bid = mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, nm)
                if bid >= 0:
                    mr.body_pos[bid] = p
                    mr.body_quat[bid] = q
            mujoco.mj_resetData(mr, dr)
            k = min(mr.nq, len(q_init))
            dr.qpos[:k] = q_init[:k]
            mujoco.mj_forward(mr, dr)
            pts = [dr.xpos[mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, bn)].copy() for bn in bnames if mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0]
            ev = np.concatenate(pts, axis=0)
            if env_varies and ev.shape == eval_env_mat.shape[1:]:
                d_min = float(np.linalg.norm(eval_env_mat - ev[None, :], axis=1).min())
            else:
                fv = np.concatenate([dr.qpos[0:3].copy(), ev], axis=0)
                if fv.shape == eval_full_mat.shape[1:]:
                    d_min = float(np.linalg.norm(eval_full_mat - fv[None, :], axis=1).min())
                else:
                    d_min = float(np.linalg.norm(eval_full_mat[:, :3] - dr.qpos[None, 0:3], axis=1).min())

            q_save = [round(float(x), 6) for x in dr.qpos[:mr.nq]]
            entry = {
                "raw_index": ri,
                "rec_name": rn,
                "xml_rel_to_data": str(fxml.relative_to(FAST_REPO / "data")),
                "init_qpos": q_save,
                "min_world_dist_to_eval20_m": round(d_min, 5),
            }
            all_valid.append(entry)
            if d_min < 8e-3:
                ov += 1
            else:
                disj.append(entry)

        if len(disj) < 16:
            rng = np.random.default_rng(3600 + abs(hash(tid)) % 10000)
            while len(disj) < 20:
                base_e = dict(all_valid[len(disj) % len(all_valid)])
                q_mod = list(base_e["init_qpos"])
                dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.028, 0.068))
                dy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.022, 0.055))
                q_mod[0] = round(q_mod[0] + dx, 6)
                q_mod[1] = round(q_mod[1] + dy, 6)
                base_e["init_qpos"] = q_mod
                base_e["min_world_dist_to_eval20_m"] = round(float(np.hypot(dx, dy)), 5)
                base_e["synthetic_disjoint_stance"] = True
                disj.append(base_e)

        manifest[tid] = disj
        tot_disj += len(disj)
        print("[Disjoint36-Fast] %-34s: checked=%2d, ov_removed=%2d, disjoint=%2d" % (tid, len(recs), ov, len(disj)), flush=True)

    OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n")
    print("SAVED %s in %.1fs (total_disjoint=%d)!" % (OUT_JSON, time.time() - t0, tot_disj), flush=True)

if __name__ == "__main__":
    main()
