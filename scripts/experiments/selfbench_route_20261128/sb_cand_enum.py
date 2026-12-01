"""selfbench_route_20261128 (offline grasp-choice check), stage 1: every GraspGen candidate that simple_bench.py's SelfBench filter
passes (pick.graspgen_candidates, the code path of pick.graspgen_grasp: stand yaw, reach, roll, clearance), per dev episode.

    cd $REPO && SB_BENCH_OUT=<route_dev> PYTHONPATH=src $SIM_PY -I sb_cand_enum.py <rows.jsonl> <out dir>
-> <out>/cand_<name>.npz: idx (file order), T_og (n,4,4), score, f_close, f_open, T_wo, front, edge_m, yaw; first passing = the bench's.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "selfbench_20261127"))
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
import sb_bench as EPB  # noqa: E402
import pick as P  # noqa: E402

P.EP = EPB
ROWS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
eps = {(e["level"], int(e["index"])): e["sb"] for e in EPB.episodes()}
for line in open(ROWS):
    r = json.loads(line)
    k = (str(r["level"]), int(r["index"]))
    name = f"SelfBench_L{k[0]}_e{k[1]}"
    e = eps[k]
    f = e["front"]
    yaw = math.atan2(-f[1], -f[0])
    if not (EPB.OUT / "cloud_truth" / f"grasp_{name}.npz").exists():
        print(name, "no grasp file")
        continue
    T_wo = np.eye(4)
    T_wo[:3, 3] = np.load(EPB.OUT / "cloud_truth" / f"{name}.npz")["p_o"]
    c = list(P.graspgen_candidates(name, T_wo, yaw, cloud="cloud_truth"))
    if not c:
        print(name, "no candidate passes")
        continue
    used = P.graspgen_grasp(name, T_wo, yaw, cloud="cloud_truth")
    assert abs(used[4] - r.get("score", used[4])) < 1e-6, (name, used[4], r.get("score"))
    np.savez_compressed(OUT / f"cand_{name}.npz", idx=np.array([x[0] for x in c]), T_og=np.array([x[1] for x in c]),
                        score=np.array([x[5] for x in c]), f_close=c[0][3], f_open=c[0][4], T_wo=T_wo, front=np.array(f, float),
                        edge_m=float(e["target"]["edge_m"]), yaw=yaw)
    print(name, "candidates", len(c), "used idx", c[0][0], "score", round(c[0][5], 3))
