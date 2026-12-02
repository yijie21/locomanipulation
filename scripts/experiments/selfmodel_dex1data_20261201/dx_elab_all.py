"""Read-only: sc_collect.check's item (2) on EVERY settled end label (the check samples 300 segments).
usage: elab_all.py <part dir> [<part dir> ...]   prints per sub-directory the distribution of the FK-vs-W hand point error (cm)."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__import__("os").environ["SX_REPO"]) / "scripts/experiments/selfmodel_simplecollect_20261126"))
import sc_collect as SC  # noqa: E402

L, SX = SC.L, SC.SX
names = SX._mj_names()
to_mj = np.array([L.SCALEBFM_ORDER.index(nm) for nm in names])
for out in map(Path, sys.argv[1:]):
    run = json.loads((out / "run.json").read_text())
    bm = mujoco.MjModel.from_xml_path(str(Path(run["body"]["REACH_SCENE_DIR"]) / "scene_locomani.xml"))
    bd = mujoco.MjData(bm)
    bq = np.array([bm.jnt_qposadr[bm.joint(nm).id] for nm in names])
    brq = int(bm.jnt_qposadr[bm.joint("floating_base_joint").id])
    bw = {s: bm.body(f"{s}_wrist_yaw_link").id for s in ("right", "left")}
    c_off = np.asarray(run["calib"]["c"], float)
    for sub in ("data", "data_both", "data_detour"):
        p = out / sub / "all.npz"
        if not p.exists():
            continue
        z = np.load(p)
        n = z["n_steps"].astype(int)
        last = np.cumsum(n) - 1
        W, S = z["W"][last].astype(float), z["S"][last].astype(float)
        Wp, Sp = z["W"][last - 1].astype(float), z["S"][last - 1].astype(float)
        ok = z["settled_end"].astype(bool) & ~z["fell"].astype(bool)
        side = z["side"]
        th, ph = np.arcsin(np.clip(S[:, 58], -1, 1)), np.arctan2(-S[:, 59], -S[:, 60])
        Rr = Rotation.from_euler("ZYX", np.c_[W[:, 3], th, ph])
        quat, Rm = Rr.as_quat()[:, [3, 0, 1, 2]], Rr.as_matrix()
        e = np.full((len(n), 2), np.nan)
        for i in np.flatnonzero(ok):
            bd.qpos[:] = 0
            bd.qpos[brq : brq + 3], bd.qpos[brq + 3 : brq + 7], bd.qpos[bq] = W[i, :3] - Rm[i] @ c_off, quat[i], S[i, :29][to_mj]
            mujoco.mj_kinematics(bm, bd)
            for j, (s, col) in enumerate((("right", slice(4, 7)), ("left", slice(7, 10)))):
                e[i, j] = 100 * np.linalg.norm(bd.xpos[bw[s]] + bd.xmat[bw[s]].reshape(3, 3) @ L.HAND_OFF - W[i, col])
        v = e[ok].max(1)  # the worse hand of the row, as the check's max does
        # per-row motion between the last two recorded rows (20 ms apart at 50 Hz): hand points, pelvis, joints
        dh = 100 * np.maximum(np.linalg.norm(W[:, 4:7] - Wp[:, 4:7], axis=1), np.linalg.norm(W[:, 7:10] - Wp[:, 7:10], axis=1))
        dp = 100 * np.linalg.norm(W[:, :3] - Wp[:, :3], axis=1)
        dq = np.degrees(np.abs(S[:, :29] - Sp[:, :29]).max(1))
        over = ok & (e.max(1) > 0.02)
        q = np.percentile(v, [50, 90, 99, 99.9])
        print(f"{out.parent.name}/{out.name}/{sub}: {int(ok.sum())} settled end labels of {len(n)} segments; FK vs W (worse hand) median {q[0]:.4f} cm, "
              f"p90 {q[1]:.4f}, p99 {q[2]:.4f}, p99.9 {q[3]:.4f}, max {v.max():.4f}; over 0.02 cm: {int(over.sum())} ({100 * over.sum() / ok.sum():.3f} %)")
        print(f"    last-row step (20 ms) on settled labels: hand point median {np.median(dh[ok]):.4f} cm, p99 {np.percentile(dh[ok], 99):.4f}; "
              f"pelvis median {np.median(dp[ok]):.4f} cm, p99 {np.percentile(dp[ok], 99):.4f}; max joint median {np.median(dq[ok]):.4f} deg, p99 {np.percentile(dq[ok], 99):.4f}")
        if "v_end_cms" in z:
            ve = z["v_end_cms"].astype(float)
            print(f"    v_end_cms on settled labels: median {np.median(ve[ok]):.3f}, p99 {np.percentile(ve[ok], 99):.3f}, max {ve[ok].max():.3f}; share under 2 cm/s {100 * (ve[ok] < 2).mean():.2f} %")
        for i in np.flatnonzero(over)[np.argsort(-e[over].max(1))][:6]:
            print(f"    over: segment {i} reset {int(z['reset'][i])} chain {int(z['chain'][i])} side {int(side[i])}: FK vs W right {e[i, 0]:.4f} / left {e[i, 1]:.4f} cm; "
                  f"last-row step hand {dh[i]:.4f} cm, pelvis {dp[i]:.4f} cm, joint {dq[i]:.4f} deg; settle_s {float(z['settle_s'][i]):.2f}; jaw_err {float(z['jaw_err_cm'][i]):.2f} cm"
                  + (f"; v_end {float(z['v_end_cms'][i]):.2f} cm/s" if "v_end_cms" in z else ""))
