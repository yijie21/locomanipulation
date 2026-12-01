"""selfmodel_dex1data_20261201 smoke: same seeds on the Dex3 floor (SX_SCENE default) and the Dex1 floor.
  smoke_cmp.py <smoke dir> <batch-1 data3 all.npz> <batch-1 data3b all.npz>
(1) the Dex3 smoke against the original batch-1 segments of the same reset ids (the frozen copy with the switch off must
reproduce them); (2) Dex1 against Dex3: commands identical, labels (pos_f, the 13 cm point in the start's heading frame)."""
import os
import sys

import numpy as np

for k in ("REACHWM_GOAL_REF", "REACHWM_APPROACH", "REACHWM_QFIX", "REACHWM_FDVEL"):
    os.environ.setdefault(k, "1")
sys.path.insert(0, os.environ["SX_REPO"] + "/scripts/experiments/reachwm_20261030")
import data as DT  # noqa: E402

S, O3, O3B = sys.argv[1], sys.argv[2], sys.argv[3]


def key(D, i):
    return (int(D["reset"][i]), int(D["chain"][i]), int(D["side"][i]))


def index(D):
    return {key(D, i): i for i in range(len(D["reset"]))}


for part, orig in (("data3", O3), ("data3b", O3B)):
    d3, d1, o = (DT.load(p) for p in (f"{S}/simple_g1_sonic/{part}/data/w000_000.npz", f"{S}/simple_g1_dex1/{part}/data/w000_000.npz", orig))
    i3, i1, io = index(d3), index(d1), index(o)
    ks = sorted(set(i3) & set(io))
    rep = [np.abs(d3["pos_f"][i3[k]] - o["pos_f"][io[k]]).max() for k in ks]
    cmd = [np.abs(d3["u"][i3[k]] - o["u"][io[k]]).max() for k in ks]
    print(f"== {part}: Dex3 smoke vs batch-1 original, {len(ks)} common segments: max |pos_f diff| {max(rep) * 100:.4f} cm, "
          f"max |u diff| {max(cmd):.2e}")
    kk = sorted(set(i3) & set(i1))
    du = max(np.abs(d3["u"][i3[k]] - d1["u"][i1[k]]).max() for k in kk)
    dp = np.array([100 * (d1["pos_f"][i1[k]] - d3["pos_f"][i3[k]]) for k in kk])
    print(f"   Dex1 vs Dex3: {len(kk)} common segments; max |u diff| {du:.2e}; pos_f Dex1 - Dex3 median x {np.median(dp[:, 0]):+.2f}, "
          f"y {np.median(dp[:, 1]):+.2f}, z {np.median(dp[:, 2]):+.2f} cm; z higher in {int((dp[:, 2] > 0).sum())}/{len(kk)}; "
          f"|d| median {np.median(np.linalg.norm(dp, axis=1)):.2f} cm")
