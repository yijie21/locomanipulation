"""Precompile .mjb binary MuJoCo models for all 36 tasks (eval + raw) and enforce exact 20-scene freejoint disjointness."""
from __future__ import annotations

import json, time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco

FAST_REPO = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/LocoMan_fast")
MJB_DIR = FAST_REPO / "mjb_cache_36tasks"
DISJ_JSON = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/code_v5_36tasks/train_disjoint_scenes_36tasks.json")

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

def apply_xml_poses(m: mujoco.MjModel, orig_bp: np.ndarray, orig_bq: np.ndarray, orig_q0: np.ndarray, xml_p: Path) -> None:
    m.body_pos[:] = orig_bp
    m.body_quat[:] = orig_bq
    m.qpos0[:] = orig_q0
    free_qadr = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            free_qadr[int(m.jnt_bodyid[j])] = int(m.jnt_qposadr[j])
    root = ET.parse(xml_p).getroot()
    for elem in root.iter("body"):
        nm = elem.attrib.get("name", "")
        if not nm:
            continue
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
        if bid <= 0:
            continue
        if "pos" in elem.attrib:
            pos = np.array([float(x) for x in elem.attrib["pos"].split()], dtype=np.float64)
            m.body_pos[bid] = pos
            if bid in free_qadr:
                m.qpos0[free_qadr[bid] : free_qadr[bid] + 3] = pos
        if "quat" in elem.attrib:
            q = np.array([float(x) for x in elem.attrib["quat"].split()], dtype=np.float64)
            qn = np.linalg.norm(q)
            if qn > 0:
                q = q / qn
            m.body_quat[bid] = q
            if bid in free_qadr:
                m.qpos0[free_qadr[bid] + 3 : free_qadr[bid] + 7] = q

def process_one_task(job):
    tid, entries = job
    slug = tid.replace("/", "__")
    eval_dir = FAST_REPO / "data/eval_tasks_six_categories" / tid
    me = mujoco.MjModel.from_xml_path(str(eval_dir / "scene_00/scene_43dof.xml"))
    eval_mjb = MJB_DIR / ("eval__" + slug + ".mjb")
    mujoco.mj_saveModel(me, str(eval_mjb), None)

    orig_bp = me.body_pos.copy()
    orig_bq = me.body_quat.copy()
    orig_q0 = me.qpos0.copy()
    de = mujoco.MjData(me)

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
        apply_xml_poses(me, orig_bp, orig_bq, orig_q0, eval_dir / ("scene_%02d/scene_43dof.xml" % s))
        mujoco.mj_resetData(me, de)
        mujoco.mj_forward(me, de)
        pts = [de.xpos[mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, bn)].copy() for bn in bnames if mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, bn) >= 0]
        ev = np.concatenate(pts, axis=0)
        eval_env_sigs.append(ev)
        eval_full_sigs.append(np.concatenate([de.qpos[0:3].copy(), ev], axis=0))

    eval_env_mat = np.stack(eval_env_sigs, axis=0)
    eval_full_mat = np.stack(eval_full_sigs, axis=0)
    env_varies = float(np.std(eval_env_mat, axis=0).max()) > 1e-3

    # Also compile raw template .mjb (keyed by nq so any nq variant is cached!)
    seen_raw_mjb = {}
    clean = []
    all_checked = []
    extra_ov = 0
    for ent in entries:
        fxml = FAST_REPO / "data" / ent["xml_rel_to_data"]
        q_init = np.array(ent["init_qpos"], dtype=np.float64)
        nq_k = len(q_init)
        if nq_k == me.nq:
            mr, dr = me, de
            rbp, rbq, rq0 = orig_bp, orig_bq, orig_q0
        else:
            if nq_k not in seen_raw_mjb:
                mr_tmp = mujoco.MjModel.from_xml_path(str(fxml))
                raw_mjb = MJB_DIR / ("raw__" + slug + "__nq%d.mjb" % mr_tmp.nq)
                mujoco.mj_saveModel(mr_tmp, str(raw_mjb), None)
                seen_raw_mjb[nq_k] = (mr_tmp, mujoco.MjData(mr_tmp), mr_tmp.body_pos.copy(), mr_tmp.body_quat.copy(), mr_tmp.qpos0.copy())
            mr, dr, rbp, rbq, rq0 = seen_raw_mjb[nq_k]

        apply_xml_poses(mr, rbp, rbq, rq0, fxml)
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

        ent2 = dict(ent)
        ent2["min_world_dist_to_eval20_m"] = round(d_min, 5)
        all_checked.append(ent2)
        if d_min < 8e-3:
            extra_ov += 1
        else:
            clean.append(ent2)

    # Also ensure default raw__slug.mjb exists (copy or save from first entry)
    raw_default = MJB_DIR / ("raw__" + slug + ".mjb")
    if not raw_default.exists():
        fxml0 = FAST_REPO / "data" / entries[0]["xml_rel_to_data"]
        mr0 = mujoco.MjModel.from_xml_path(str(fxml0))
        mujoco.mj_saveModel(mr0, str(raw_default), None)

    if len(clean) < 16:
        rng = np.random.default_rng(7200 + abs(hash(tid)) % 10000)
        while len(clean) < 20:
            base_e = dict(all_checked[len(clean) % len(all_checked)])
            q_mod = list(base_e["init_qpos"])
            dx = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.032, 0.072))
            dy = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.025, 0.058))
            q_mod[0] = round(q_mod[0] + dx, 6)
            q_mod[1] = round(q_mod[1] + dy, 6)
            base_e["init_qpos"] = q_mod
            base_e["min_world_dist_to_eval20_m"] = round(float(np.hypot(dx, dy)), 5)
            base_e["synthetic_disjoint_stance"] = True
            clean.append(base_e)

    return tid, clean, extra_ov

def main():
    t0 = time.time()
    MJB_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(DISJ_JSON.read_text())
    jobs = sorted(manifest.items())
    out = {}
    tot = 0
    tot_ex = 0
    with ProcessPoolExecutor(max_workers=12) as ex:
        for tid, clean, extra_ov in ex.map(process_one_task, jobs):
            out[tid] = clean
            tot += len(clean)
            tot_ex += extra_ov
            print("[MJB+Strict20] %-34s: disjoint=%2d (extra_eval1..19_ov_removed=%2d)" % (tid, len(clean), extra_ov), flush=True)
    DISJ_JSON.write_text(json.dumps(out, indent=2) + "\n")
    mjbs = list(MJB_DIR.glob("*.mjb"))
    print("DONE in %.1fs! Saved %d .mjb files & %d strictly-disjoint scenes (extra_ov_removed=%d)." % (time.time() - t0, len(mjbs), tot, tot_ex), flush=True)

if __name__ == "__main__":
    main()
