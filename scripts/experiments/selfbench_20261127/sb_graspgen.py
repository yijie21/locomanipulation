"""selfbench_20261127: GraspGen-X grasps for SIMPLE's right Dex3 on each object's cloud (sb_dex3.py clouds).

Runs in GraspGen-X's own venv, one GPU; the hand, the palm-frame conversion and the finger postures are
simple_eval_20261112/grasps_graspgen.py's (imported from there).

    G=/workspace/code/locomanipulation/third_party/GraspGenX
    CUDA_VISIBLE_DEVICES=1 PYOPENGL_PLATFORM=egl $G/.venv/bin/python sb_graspgen.py <out>/cloud \
        --assets-dir $G/ext/gripper_descriptions/gripper_descriptions/assets
-> <out>/cloud/grasp_<asset>.npz (T_op: n x 4 x 4 palm poses in the object's frame, best first; score; f_open; f_close)
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "simple_eval_20261112"))
from graspgenx import get_checkpoints_version_dir  # noqa: E402
from graspgenx.grasp_server import GraspGenXSampler  # noqa: E402
from graspgenx.samplers import run_planner_on_object  # noqa: E402
from graspgenx.utils.checkpoint_io import load_model_cfg  # noqa: E402
from grasps_graspgen import HAND, JOINTS, T_GRASP_PALM  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--assets-dir", required=True)
    ap.add_argument("--num-grasps", type=int, default=500)
    ap.add_argument("--planner", default="graspmoe")
    a = ap.parse_args()
    ckpt = str(get_checkpoints_version_dir())
    sampler = GraspGenXSampler(
        load_model_cfg(os.path.join(ckpt, "gen"), os.path.join(ckpt, "dis")), HAND, assets_dir=a.assets_dir
    )
    cfg = json.load(open(os.path.join(a.assets_dir, "x_grippers", HAND, "config.json")))
    f_open, f_close = (np.array([cfg[k][f"right_{j}_joint"] for j in JOINTS], float) for k in ("open", "close"))
    for f in sorted(glob.glob(os.path.join(a.dir, "*.npz"))):
        name = os.path.basename(f)[:-4]
        if name.startswith("grasp_") or os.path.exists(os.path.join(a.dir, f"grasp_{name}.npz")):
            continue
        z = np.load(f)
        np.random.seed(0)
        torch.manual_seed(0)
        G, conf, _, _ = run_planner_on_object(z["pts"].astype(np.float32), sampler, planner=a.planner,
                                              grasp_threshold=-1.0, num_grasps=a.num_grasps, topk_num_grasps=-1)  # fmt: skip
        o = np.argsort(-np.asarray(conf))
        T_wo = np.eye(4)
        T_wo[:3, :3], T_wo[:3, 3] = z["R_o"], z["p_o"]
        T_op = np.linalg.inv(T_wo) @ np.asarray(G, float)[o] @ T_GRASP_PALM
        conf = np.asarray(conf, np.float32)[o]
        np.savez_compressed(os.path.join(a.dir, f"grasp_{name}.npz"), T_op=T_op, score=conf, f_open=f_open,
                            f_close=f_close)  # fmt: skip
        print(name, len(z["pts"]), "points,", len(conf), "grasps, top", conf[:3].round(2), flush=True)
