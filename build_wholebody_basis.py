"""Extract 100% empirical, zero-planner 40-step SONIC whole-body postural & reach token residuals
directly from locoman_36tasks_base (left-bend, right-bend, bimanual-bend, forward-push).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sonic_latent_manifold import build_or_load_sonic_manifold, fsq_project_np, make_smooth_taper
from locoman_36tasks_env import LocoMan36TasksEnv

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
BASE_DIR = MVP / "datasets/locoman_36tasks_base"
OUT_NPZ = MVP / "rsi_70k_step2_20261214/wholebody_empirical_basis.npz"


def main() -> None:
    eps = [json.loads(x) for x in (BASE_DIR / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
    bend_l, bend_r, bend_bi, push_fwd = [], [], [], []

    for e in eps[::4]:
        eid = e["episode_index"]
        tb = pq.read_table(
            BASE_DIR / f"data/chunk-{eid // 1000:03d}/episode_{eid:06d}.parquet",
            columns=["observation.root_orientation", "observation.eef_state", "action.motion_token"],
        )
        quat = np.stack(tb["observation.root_orientation"].to_numpy())
        eef = np.stack(tb["observation.eef_state"].to_numpy())
        tok = np.stack(tb["action.motion_token"].to_numpy()).astype(np.float32)
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        pitch = np.rad2deg(np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0)))

        for t in range(8, len(tok) - 42, 12):
            dp = float(pitch[t + 35] - pitch[t])
            dlx = float(eef[t + 35, 0] - eef[t, 0])
            drx = float(eef[t + 35, 7] - eef[t, 7])
            dlz = float(eef[t + 35, 2] - eef[t, 2])
            drz = float(eef[t + 35, 9] - eef[t, 9])
            dtok = tok[t : t + 40] - tok[t - 1 : t]
            scale = max(1.0, abs(dp) / 14.0)

            if dp >= 14.0:
                if dlx > drx + 0.04 or dlz < drz - 0.04:
                    bend_l.append(dtok / scale)
                elif drx > dlx + 0.04 or drz < dlz - 0.04:
                    bend_r.append(dtok / scale)
                else:
                    bend_bi.append(dtok / scale)
            if dp >= 4.0 and max(dlx, drx) >= 0.10:
                push_fwd.append(dtok / max(1.0, max(dlx, drx) / 0.12))

    taper = make_smooth_taper(40, ramp_in=4, ramp_out=6)
    psi_bend_left = (np.mean(bend_l, axis=0) * taper).astype(np.float32)
    psi_bend_right = (np.mean(bend_r, axis=0) * taper).astype(np.float32)
    psi_bend_bi = (np.mean(bend_bi, axis=0) * taper).astype(np.float32)
    psi_push_fwd = (np.mean(push_fwd, axis=0) * taper).astype(np.float32)

    np.savez_compressed(
        OUT_NPZ,
        psi_bend_left=psi_bend_left,
        psi_bend_right=psi_bend_right,
        psi_bend_bi=psi_bend_bi,
        psi_push_fwd=psi_push_fwd,
    )
    print(f"[WholeBodyBasis] Saved {OUT_NPZ} (counts L={len(bend_l)}, R={len(bend_r)}, Bi={len(bend_bi)}, Push={len(push_fwd)})")

    manifold = build_or_load_sonic_manifold(MVP / "checkpoints/sonic_manifold_basis.npz")
    env = LocoMan36TasksEnv("Postural-Adaptation/task6", scene_idx=0, split="train_raw", render_dual=False)
    env.reset(settle_ticks=30)
    snap = env.take_snapshot()
    for name, psi in [("bend_left", psi_bend_left), ("bend_right", psi_bend_right), ("bend_bi", psi_bend_bi), ("push_fwd", psi_push_fwd)]:
        env.restore_snapshot(snap)
        lw0, rw0 = env.mjData.xpos[env._lw_id].copy(), env.mjData.xpos[env._rw_id].copy()
        q0 = env.mjData.qpos[3:7]
        p0 = float(np.rad2deg(np.arcsin(np.clip(2 * (q0[0] * q0[2] - q0[3] * q0[1]), -1, 1))))
        chunk = np.zeros((40, 66), dtype=np.float32)
        chunk[:, :64] = fsq_project_np(manifold.z_eq_np[None, :] + 0.85 * psi)
        for k in range(40):
            env.step(chunk[k], render_obs=False)
        lw1, rw1 = env.mjData.xpos[env._lw_id].copy(), env.mjData.xpos[env._rw_id].copy()
        q1 = env.mjData.qpos[3:7]
        p1 = float(np.rad2deg(np.arcsin(np.clip(2 * (q1[0] * q1[2] - q1[3] * q1[1]), -1, 1))))
        print(f"  {name:11s}: dpitch={p1 - p0:+5.1f} deg | dlw_xyz={np.round(lw1 - lw0, 3)} | drw_xyz={np.round(rw1 - rw0, 3)} | fell={env.check_fall()[0]}")
    env.close()


if __name__ == "__main__":
    main()
