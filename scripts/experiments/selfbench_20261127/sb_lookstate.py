"""selfbench_20261127: each episode's state at its first look, for the Isaac look (sb_look_isaac.py): the robot reset at the
start and held 1 s (as simple_bench.py's episode begins), then every robot body's pose, the head camera's pose and the
objects' poses -- one frame in sb_trace.py's format, in the ROOM's frame (the MuJoCo scene is lowered by the floor height
so the robot stands on z 0; the shift is added back here so Isaac draws it in the clean room stage as it is).

    cd <repo>; NUMPY_MADVISE_HUGEPAGE=0 REACH_HAND_OFF=0.0415,0,0 PYTHONPATH=src SB_EPISODES=<jsonl> SB_BENCH_OUT=<bench out> \
        $PY sb_lookstate.py [--first 0 --last 59]
-> <bench out>/look_state/SelfBench_L<band>_e<index>.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
sys.path.insert(0, str(HERE.parent / "reachwm_20261030"))
sys.path.insert(0, str(HERE.parent / "selfwm_20261029"))
import sb_bench as SB  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=-1)
    a = ap.parse_args()
    os.environ.setdefault("BFM_ROOT", "odo")
    os.environ.setdefault("REACH_CONTROLLER", "scalebfm")
    import env as E

    out = SB.OUT / "look_state"
    out.mkdir(parents=True, exist_ok=True)
    eps = SB.episodes()
    last = len(eps) - 1 if a.last < 0 else a.last
    for ep in eps[a.first : last + 1]:
        name = f"SelfBench_L{ep['level']}_e{ep['index']}"
        info = SB.build(ep)
        os.environ["REACH_SCENE_DIR"] = info["dir"]
        env = E.Env("open", controller="scalebfm", root="odo")
        m, sim = env.m, env.sim
        m.reset(info["start"]["xy"], info["start"]["yaw"])
        m.hold(1.0)
        M, d = sim.m, sim.d
        mujoco.mj_forward(M, d)
        up = -float(info["z_shift"])  # back to the room's frame
        robot = M.body_rootid == M.body_rootid[M.body("pelvis").id]
        bids = [b for b in range(1, M.nbody) if robot[b]]
        body_pos = np.array([d.xpos[b] + [0, 0, up] for b in bids])[None]
        body_quat = np.array([d.xquat[b] for b in bids])[None]
        cam = M.camera("head_camera").id
        head = np.eye(4)
        head[:3, :3], head[:3, 3] = d.cam_xmat[cam].reshape(3, 3), d.cam_xpos[cam] + [0, 0, up]
        objs = info["objects"]
        obj_T = []
        for n in objs:
            b = M.body(n).id
            T = np.eye(4)
            w, x, y, z = d.xquat[b]
            from scipy.spatial.transform import Rotation

            T[:3, :3], T[:3, 3] = Rotation.from_quat([x, y, z, w]).as_matrix(), d.xpos[b] + [0, 0, up]
            obj_T.append(T)
        np.savez_compressed(out / f"{name}.npz", t=np.zeros(1), body_names=np.array([M.body(b).name for b in bids]),
                            body_pos=body_pos, body_quat=body_quat, head_T=head[None], cam3_T=head,
                            obj_names=np.array(list(objs)), obj_assets=np.array([o["asset"] for o in objs.values()]),
                            obj_T=np.array(obj_T)[None], episode=json.dumps(ep["sb"]), name=name,
                            fovy=float(M.cam_fovy[cam]), z_shift=float(info["z_shift"]))  # fmt: skip
        print(json.dumps(dict(name=name, id=ep["sb"]["id"], fell=m.fell_at, head=head[:3, 3].round(3).tolist())), flush=True)


if __name__ == "__main__":
    main()
