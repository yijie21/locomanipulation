"""selfbench_20261127: each episode's "perfect look" for simple_bench.py's perception column (first version, 2026-11-28):
the target exactly where it rests and the grasps the Dex3 check validated, in the files pick.graspgen_grasp reads.

    $PY -I sb_prep.py [--episodes <jsonl>] [--out <bench out>] [--cloud cloud_truth]

Per episode SelfBench_L<band>_e<index> (sb_bench.py's names), in <bench out>/<cloud>/:
  <name>.npz        pts: the target's surface points (mj/<asset>/all.obj) at its settled pose, in the lowered scene's world
                    (sb_bench: floor at z 0); p_o: its position; R_o: identity -- the frame the grasps are stored in
  grasp_<name>.npz  T_op: the palm poses relative to p_o of the grasps that held in sb_dex3.py's check (firm ones first,
                    then by GraspGen-X's score), score, f_open, f_close (GraspGen-X's Dex3 postures, as grasps_graspgen.py)
The robot is told nothing else: it still walks by leg odometry and does not look again (simple_bench's perception path).
What this leaves out, for the later version: the head camera's image (Isaac), SAM 3's mask, GraspGen-X on the seen points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
O = REPO / "outputs" / "selfbench_20261127"
SR = REPO / "outputs" / "reachwm_20261030" / "simready"
BANDS = ("low", "midlow", "midhigh")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, default=O / "episodes" / "dev.jsonl")
    ap.add_argument("--out", type=Path, default=O / "bench_dev")
    ap.add_argument("--cloud", default="cloud_truth")
    a = ap.parse_args()
    dst = a.out / a.cloud
    dst.mkdir(parents=True, exist_ok=True)
    k = {b: 0 for b in BANDS}
    for line in open(a.episodes):
        e = json.loads(line)
        name = f"SelfBench_L{BANDS.index(e['band'])}_e{k[e['band']]}"
        k[e["band"]] += 1
        fz = float(np.load(O / "surfaces" / f"floor_{e['room']}.npz")["floor_z"])
        asset = e["target"]["asset"]
        r = e["rest"]["target"]
        p = np.asarray(r["pos"], float) + np.array([0.0, 0.0, -fz])
        w, x, y, z = r["quat"]
        T_wb = np.eye(4)
        T_wb[:3, :3], T_wb[:3, 3] = Rotation.from_quat([x, y, z, w]).as_matrix(), p
        mesh = trimesh.load(SR / "mj" / asset / "all.obj", force="mesh")
        pts, _ = trimesh.sample.sample_surface(mesh, 3000, seed=0)
        pts = pts @ T_wb[:3, :3].T + p
        np.savez_compressed(dst / f"{name}.npz", pts=pts.astype(np.float32), p_o=p, R_o=np.eye(3))
        g = np.load(O / "dex3" / "cloud" / f"grasp_{asset}.npz")
        v = json.load(open(O / "dex3" / "valid" / f"{asset}.json"))
        held = [t for t in v["trials"] if t["held"]]
        held.sort(key=lambda t: (not t.get("firm"), -t["score"]))
        T_wo = np.eye(4)
        T_wo[:3, 3] = p
        T_op = np.array([np.linalg.inv(T_wo) @ T_wb @ g["T_op"][t["i"]] for t in held])
        np.savez_compressed(dst / f"grasp_{name}.npz", T_op=T_op, score=np.array([t["score"] for t in held], np.float32),
                            f_open=g["f_open"], f_close=g["f_close"])  # fmt: skip
        print(json.dumps(dict(name=name, id=e["id"], asset=asset, held=len(held), firm=sum(bool(t.get("firm")) for t in held),
                              p=p.round(3).tolist())), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
