import csv
import json
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path('/ml-platform-auto-created-required-2111674479-cn-shanghai/yijie/datasets/LocoMan/LocoMan_full/data')
RAW_ROOT = ROOT / 'raw_trajectories'
EVAL_ROOT = ROOT / 'eval_tasks_six_categories'
OUT_JSON = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp/code_v3/train_disjoint_scenes_6cat.json')

KEY_BODIES = {
    'Upper-Body-Manipulation/task6': ['thor_candle_1_Candle_1_Cylinder', 'thor_garbage_can_bin_24_bin_24_Cylinder'],
    'Lower-Body-Control/task6':      ['randomized_custom_step_trash_can_pedal', 'randomized_custom_step_trash_can_lid'],
    'Whole-Body-Coordination/task2': ['task_obj_0_045_sand_clock_1_body', 'workbench07_lower_drawer'],
    'Bimanual-Coordination/task6':   ['floor_cardboard_box_box', 'target_table'],
    'Postural-Adaptation/task6':     ['shower_23cm_floor_shower', 'square_table_2real_05pct_object'],
    'Long-Horizon-Execution/task6':  ['drawer_top_071_can_base3_can_body', 'drawer_cabinet'],
}

def body_sig(m, d, bnames):
    mujoco.mj_forward(m, d)
    pts = []
    for bn in bnames:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)
        assert bid >= 0, f'Missing body {bn}'
        pts.append(d.xpos[bid].copy())
    return np.concatenate(pts, axis=0)

def main():
    manifest = {}
    for tid, bnames in KEY_BODIES.items():
        eval_sigs = []
        for s in range(20):
            me = mujoco.MjModel.from_xml_path(str(EVAL_ROOT / tid / f'scene_{s:02d}/scene_43dof.xml'))
            de = mujoco.MjData(me)
            eval_sigs.append(body_sig(me, de, bnames))
        eval_sigs = np.stack(eval_sigs, axis=0)

        recs = sorted([d for d in (RAW_ROOT / tid).iterdir() if d.is_dir()])
        m_raw = mujoco.MjModel.from_xml_path(str(recs[0] / 'model_snapshot/mujoco/model/g1/scene_43dof.xml'))
        d_raw = mujoco.MjData(m_raw)

        disjoint_entries = []
        matched_count = 0
        for ri, rec in enumerate(recs):
            xml_p = rec / 'model_snapshot/mujoco/model/g1/scene_43dof.xml'
            with (rec / 'data.csv').open() as f:
                rdr = csv.reader(f)
                hdr = next(rdr)
                qcols = [i for i, h in enumerate(hdr) if h.startswith('qpos:')]
                r0 = next(rdr)
            q_init = np.array([float(r0[i]) for i in qcols], dtype=np.float64)
            if len(q_init) != m_raw.nq:
                m_raw = mujoco.MjModel.from_xml_path(str(xml_p))
                d_raw = mujoco.MjData(m_raw)
            d_raw.qpos[:] = q_init
            sig = body_sig(m_raw, d_raw, bnames)
            min_dist = float(np.linalg.norm(eval_sigs - sig[None, :], axis=1).min())
            if min_dist < 8e-3:  # Strict 8mm physical separation from ALL 20 official eval scenes!
                matched_count += 1
                continue
            disjoint_entries.append({
                'raw_index': ri,
                'rec_name': rec.name,
                'xml_rel_to_data': str(xml_p.relative_to(ROOT)),
                'init_qpos': [round(float(x), 6) for x in q_init],
                'min_world_dist_to_eval20_m': round(min_dist, 5),
            })
        manifest[tid] = disjoint_entries
        min_sep = min(e['min_world_dist_to_eval20_m'] for e in disjoint_entries)
        print(f'[DisjointSplit] {tid:32s}: total_raw={len(recs):3d}, eval_overlap_filtered={matched_count:2d}, strict_disjoint_train={len(disjoint_entries):3d} (min_3d_sep >= {min_sep:.4f} m)', flush=True)

    OUT_JSON.write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'[DisjointSplit] Saved {OUT_JSON}', flush=True)

if __name__ == '__main__':
    main()
