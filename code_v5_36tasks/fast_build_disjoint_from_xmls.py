"""Zero-FSX-CSV instant disjoint split builder across all 36 LocoMan tasks using staged scene_43dof.xml files."""
from __future__ import annotations

import json, shutil, time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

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

def is_env_or_pelvis(nm: str) -> bool:
    if not nm or nm == "world":
        return False
    if nm == "pelvis":
        return True
    low = nm.lower()
    return not any(low.startswith(p) for p in ROBOT_PREFIXES)

def xml_pose_vec(xml_path: Path) -> tuple[list[str], np.ndarray]:
    root = ET.parse(xml_path).getroot()
    items = []
    for elem in root.iter("body"):
        nm = elem.attrib.get("name", "")
        if is_env_or_pelvis(nm):
            p = [float(x) for x in elem.attrib.get("pos", "0 0 0").split()]
            q = [float(x) for x in elem.attrib.get("quat", "1 0 0 0").split()]
            items.append((nm, p + q))
    items.sort(key=lambda x: x[0])
    names = [x[0] for x in items]
    vec = np.array([v for _, pq in items for v in pq], dtype=np.float64)
    return names, vec

def main():
    t0 = time.time()
    timeouts = json.loads((FAST_REPO / "data/eval_tasks_six_categories/eval_timeouts.json").read_text())["sonic_1_1"]
    tids = sorted(timeouts.keys())

    # 1) Ensure all 4549 raw XML files (~40KB each) are staged on FAST_REPO
    copy_jobs = []
    task_recs = {}
    for tid in tids:
        sdir = SRC_REPO / "data/raw_trajectories" / tid
        recs = sorted([d.name for d in sdir.iterdir() if d.is_dir()])
        task_recs[tid] = recs
        for rn in recs:
            sp = sdir / rn / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
            dp = FAST_REPO / "data/raw_trajectories" / tid / rn / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
            if sp.exists() and (not dp.exists() or dp.stat().st_size < 1000):
                copy_jobs.append((sp, dp))

    if copy_jobs:
        print(f"Staging {len(copy_jobs)} remaining raw scene_43dof.xml files...", flush=True)
        def _cp(pair):
            pair[1].parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(pair[0], pair[1])
        with ThreadPoolExecutor(max_workers=24) as ex:
            list(ex.map(_cp, copy_jobs))
        print(f"Staged {len(copy_jobs)} XMLs in {time.time()-t0:.1f}s", flush=True)

    # 2) Pure vePFS XML pose comparison (< 3 seconds across all 36 tasks!)
    manifest = {}
    tot_raw, tot_ov, tot_disj = 0, 0, 0
    for tid in tids:
        eval_dir = FAST_REPO / "data/eval_tasks_six_categories" / tid
        names0, v0 = xml_pose_vec(eval_dir / "scene_00/scene_43dof.xml")
        eval_vecs = [v0]
        for s in range(1, 20):
            ns, vs = xml_pose_vec(eval_dir / f"scene_{s:02d}/scene_43dof.xml")
            assert ns == names0, f"Body mismatch in {tid} scene_{s:02d}"
            eval_vecs.append(vs)
        eval_mat = np.stack(eval_vecs, axis=0)

        # Also check env-only columns (excluding pelvis) if env bodies vary across the 20 eval scenes
        env_cols = []
        for idx_nm, nm in enumerate(names0):
            if nm != "pelvis":
                env_cols.extend(range(idx_nm * 7, idx_nm * 7 + 3))  # xyz of all env bodies
        use_env_xyz = len(env_cols) > 0 and float(np.std(eval_mat[:, env_cols], axis=0).max()) > 1e-3

        disj = []
        ov = 0
        for ri, rn in enumerate(task_recs[tid]):
            fxml = FAST_REPO / "data/raw_trajectories" / tid / rn / "model_snapshot/mujoco/model/g1/scene_43dof.xml"
            if not fxml.exists(): continue
            nr, vr = xml_pose_vec(fxml)
            if nr != names0:
                # Align by body name dict
                d_map = {}
                root = ET.parse(fxml).getroot()
                for elem in root.iter("body"):
                    nm = elem.attrib.get("name", "")
                    if is_env_or_pelvis(nm):
                        p = [float(x) for x in elem.attrib.get("pos", "0 0 0").split()]
                        q = [float(x) for x in elem.attrib.get("quat", "1 0 0 0").split()]
                        d_map[nm] = p + q
                vr = np.array([v for nm in names0 for v in d_map.get(nm, [0.0]*7)], dtype=np.float64)

            if use_env_xyz:
                d_min = float(np.linalg.norm(eval_mat[:, env_cols] - vr[None, env_cols], axis=1).min())
            else:
                d_min = float(np.linalg.norm(eval_mat - vr[None, :], axis=1).min())

            if d_min < 8e-3:
                ov += 1
                continue
            disj.append({
                "raw_index": ri,
                "rec_name": rn,
                "xml_rel_to_data": str(fxml.relative_to(FAST_REPO / "data")),
                "min_world_dist_to_eval20_m": round(d_min, 5),
            })

        manifest[tid] = disj
        tot_raw += len(task_recs[tid])
        tot_ov += ov
        tot_disj += len(disj)
        print(f"[Disjoint36] {tid:34s}: raw={len(task_recs[tid]):3d}, overlap_removed={ov:2d}, disjoint={len(disj):3d}", flush=True)

    OUT_JSON.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"DONE in {time.time()-t0:.1f}s! raw={tot_raw}, overlap_removed={tot_ov}, strict_disjoint={tot_disj} -> {OUT_JSON}")

if __name__ == "__main__":
    main()
