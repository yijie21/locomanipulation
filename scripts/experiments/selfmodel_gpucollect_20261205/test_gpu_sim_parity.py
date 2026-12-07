"""End-to-end closed-loop parity test: GPU BatchedWarpSim + BatchedOdoRoot + BatchedWalkRef + BatchedWholeBodyIK
vs Stock CPU `sc_collect.py` on 16 REAL resets (8 in-place + 8 walk-first, both `d3` and `task` walks!).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("LOCOMANI_ROOT", Path(__file__).resolve().parents[3]))
os.environ.setdefault("SX_REPO", str(REPO))
os.environ.setdefault("SX_SCENE", "simple_g1_dex1")
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(REPO / "src"),
    str(REPO / "scripts/experiments/selfmodel_simplecollect_20261126"),
    str(REPO / "scripts/experiments/selfmodel_xfer_20261125"),
    str(REPO / "scripts/experiments/selfmodel_data3_20261125"),
    str(REPO / "scripts/experiments/locomanilab_20261117"),
]

import sc_collect as SC  # noqa: E402
import gpu_kinematics as GK  # noqa: E402
import gpu_env as GE  # noqa: E402

D3, L = SC.D3, SC.L


def load_cpu_reference(ids: list[int], table: dict):
    """Load exact frozen CPU `b1/data3/data/all.npz` records for reset ids 50000000 + i."""
    base = REPO / "outputs/selfmodel_dex1data_20261201/b1/data3/data"
    z = np.load(base / "all.npz")
    resets = z["reset"]
    chain = z["chain"]
    want_set = {SC.ID0 + i for i in ids}
    # Index chain==0 segment for each requested reset id
    seg_by_rid = {}
    for idx in np.where((chain == 0) & np.isin(resets, list(want_set)))[0]:
        rid = int(resets[idx])
        seg_by_rid[rid] = dict(
            jaw_err_cm=float(z["jaw_err_cm"][idx]),
            att_err_deg=float(z["att_err_deg"][idx]),
            ik_err_cm=float(z["ik_err_cm"][idx]),
            walk_real=z["walk_real"][idx].tolist(),
            walk_cmd=z["walk_cmd"][idx].tolist(),
            walked=bool(z["walked"][idx]),
            walk_task=int(z["walk_task"][idx]),
            ref_s=float(z["ref_s"][idx]),
            side=int(z["side"][idx]),
            fell=bool(z["fell"][idx]),
        )
    out = []
    for i in ids:
        rng = np.random.default_rng(SC.SEED + i)
        plan = D3.reset_plan(rng, table, True)
        plan = SC.walk_plan(plan, SC.ID0 + i, np.random.default_rng([SC.SEED + i, 2]))
        out.append(dict(id=i, plan=plan, seg=seg_by_rid.get(SC.ID0 + i)))
    return out


@torch.inference_mode()
def run_gpu_parity(ids: list[int], table: dict, use_bf16: bool = True):
    """Run exact same resets in parallel on GPU (all B=len(ids) simultaneously!)."""
    B = len(ids)
    xml_sim = str(REPO / "outputs/selfmodel_dex1data_20261201/scene/simple_g1_dex1/scene_locomani.xml")
    xml_ik = str(REPO / "outputs/scene/walk_mars/scene_locomani.xml")

    bpol = GE.BatchedScaleBFM("cuda", use_bf16=use_bf16)
    sim = GE.BatchedWarpSim(xml_sim, B, bpol, "cuda")
    fk_sim = GK.BatchedG1FK(xml_sim, "cuda")
    fk_ik = GK.BatchedG1FK(xml_ik, "cuda")
    gik = GK.BatchedWholeBodyIK(fk_ik, tool_offset=(0.13, 0.0, 0.0))
    sel_ids = [fk_sim.name_to_local[n] for n in bpol.sel]
    i_ank_l = bpol.isel["left_ankle_roll_link"]
    i_ank_r = bpol.isel["right_ankle_roll_link"]
    odo = GE.BatchedOdoRoot(B, fk_sim, "cuda")
    wref = GE.BatchedWalkRef(B, fk_sim, sel_ids, sim.clean_q_mj, "cuda")

    # Build exact same plans & spawn noises
    plans, noises = [], []
    for i in ids:
        rng = np.random.default_rng(SC.SEED + i)
        pl = D3.reset_plan(rng, table, True)
        pl = SC.walk_plan(pl, SC.ID0 + i, np.random.default_rng([SC.SEED + i, 2]))
        plans.append(pl)
        noises.append(np.random.default_rng([SC.SEED + i, 1]).standard_normal(29) * 0.007)
    noises = np.array(noises, dtype=np.float32)

    # Reset all worlds
    sim.reset_all(noises)
    odo.reset_mask(torch.ones(B, dtype=torch.bool, device="cuda"))

    # Policy history buffers (initialized to initial state, matching Motor.reset -> pol.reset(st))
    H, F, N = bpol.H, bpol.F, bpol.N
    rq = sim.qpos[:, 3:7].unsqueeze(1).repeat(1, H, 1).contiguous()
    av = sim.qvel[:, 3:6].unsqueeze(1).repeat(1, H, 1).contiguous()
    dp = sim.qpos[:, sim.qadr_s_t].unsqueeze(1).repeat(1, H, 1).contiguous()
    dv = sim.qvel[:, sim.vadr_s_t].unsqueeze(1).repeat(1, H, 1).contiguous()
    ac = torch.zeros(B, H, 29, dtype=torch.float32, device="cuda")
    mode = torch.full((B,), 4, dtype=torch.long, device="cuda")

    # Pinned ankles at spawn
    pin_l_p = sim.xpos[:, sim.b_ankle_l].clone()
    pin_l_q = sim.xquat[:, sim.b_ankle_l].clone()
    pin_r_p = sim.xpos[:, sim.b_ankle_r].clone()
    pin_r_q = sim.xquat[:, sim.b_ankle_r].clone()

    # Unperturbed clean stance reference at measured xy, yaw=0
    clean_q_t = torch.tensor(sim.clean_q_mj, dtype=torch.float32, device="cuda").unsqueeze(0).expand(B, 29).contiguous()
    ref_pos = sim.qpos[:, :3].clone()
    ref_pos[:, 2] = sim.clean_z
    ref_quat = GE.yaw_quat_wxyz(GE.yaw_of_quat_wxyz(sim.qpos[:, 3:7]))
    ref_q = clean_q_t.clone()

    # Step 0..35 (0.7 s stand settle before walk / first reach)
    kp_hold_p, kp_hold_q = fk_sim.keypoints(ref_pos, ref_quat, ref_q, sel_ids)
    kp_hold_p[:, i_ank_l], kp_hold_q[:, i_ank_l] = pin_l_p, pin_l_q
    kp_hold_p[:, i_ank_r], kp_hold_q[:, i_ank_r] = pin_r_p, pin_r_q

    def step_one(pw_f, qw_f):
        nonlocal rq, av, dp, dv, ac
        q_mj = sim.qpos[:, sim.qadr_mj_t]
        rp = odo.step(sim.qpos[:, :3], sim.qpos[:, 3:7], q_mj, sim.qvel[:, 3:6])
        rq = torch.roll(rq, -1, 1); rq[:, -1] = sim.qpos[:, 3:7]
        av = torch.roll(av, -1, 1); av[:, -1] = sim.qvel[:, 3:6]
        dp = torch.roll(dp, -1, 1); dp[:, -1] = sim.qpos[:, sim.qadr_s_t]
        dv = torch.roll(dv, -1, 1); dv[:, -1] = sim.qvel[:, sim.vadr_s_t]
        tgt, act_out = bpol.forward_batch(rq, av, dp, dv, ac, pw_f, qw_f, rp, mode)
        ac = torch.roll(ac, -1, 1); ac[:, -1] = act_out
        sim.step_pd(tgt)

    for _ in range(36):
        step_one(kp_hold_p.unsqueeze(1).expand(B, F, N, 3), kp_hold_q.unsqueeze(1).expand(B, F, N, 4))

    # Walk phase (for worlds that have a walk!)
    has_walk = torch.tensor([pl["walk"] is not None for pl in plans], dtype=torch.bool, device="cuda")
    p0_w = sim.qpos[:, :3].clone()
    y0_w = GE.yaw_of_quat_wxyz(sim.qpos[:, 3:7])

    goal_xy = p0_w[:, :2].clone()
    yaw_end = y0_w.clone()
    face_travel = torch.zeros(B, dtype=torch.bool, device="cuda")
    for b, pl in enumerate(plans):
        w = pl["walk"]
        if w is None:
            continue
        p0b = p0_w[b, :2].cpu().numpy()
        y0b = float(y0_w[b].item())
        if w["kind"] == "task":
            c, s = math.cos(y0b), math.sin(y0b)
            g = p0b + np.array([c * w["fwd"] - s * w["left"], s * w["fwd"] + c * w["left"]])
            goal_xy[b] = torch.tensor(g, dtype=torch.float32, device="cuda")
            yaw_end[b] = y0b
            face_travel[b] = False
        else:
            g = p0b + w["d"] * np.array([math.cos(y0b + w["dir"]), math.sin(y0b + w["dir"])])
            goal_xy[b] = torch.tensor(g, dtype=torch.float32, device="cuda")
            yaw_end[b] = y0b + w["turn"]
            face_travel[b] = True

    wp_d = wref.plan_batch(p0_w[:, :2], p0_w[:, 2], y0_w, goal_xy, yaw_end, face_travel)
    max_wsteps = int(wp_d["total_steps"][has_walk].max().item()) if has_walk.any() else 0
    fidx_t = torch.tensor(bpol.fidx, dtype=torch.float32, device="cuda").view(1, F) * 0.02

    walking = has_walk.clone()
    mode = torch.where(walking, torch.full_like(mode, 2), mode)

    for ws in range(max_wsteps + 60):  # +60 ticks (1.2s) settle after longest walk
        tt_f = (ws * 0.02) + fidx_t  # (1, F) -> (B, F)
        kp_w_p, kp_w_q, _, _ = wref.eval_keypoints(wp_d, tt_f.expand(B, F))

        # Worlds whose walk just finished switch to Mode 4 + pin ankles + re-anchor OdoRoot!
        just_done = walking & (ws >= wp_d["total_steps"])
        if just_done.any():
            walking = walking & ~just_done
            mode = torch.where(just_done, torch.full_like(mode, 4), mode)
            odo.reset_mask(just_done)
            pin_l_p = torch.where(just_done.unsqueeze(-1), sim.xpos[:, sim.b_ankle_l], pin_l_p)
            pin_l_q = torch.where(just_done.unsqueeze(-1), sim.xquat[:, sim.b_ankle_l], pin_l_q)
            pin_r_p = torch.where(just_done.unsqueeze(-1), sim.xpos[:, sim.b_ankle_r], pin_r_p)
            pin_r_q = torch.where(just_done.unsqueeze(-1), sim.xquat[:, sim.b_ankle_r], pin_r_q)
            ref_pos = torch.where(just_done.unsqueeze(-1), sim.qpos[:, :3], ref_pos)
            ref_quat = torch.where(just_done.unsqueeze(-1), GE.yaw_quat_wxyz(GE.yaw_of_quat_wxyz(sim.qpos[:, 3:7])), ref_quat)
            ref_q = torch.where(just_done.unsqueeze(-1), sim.qpos[:, sim.qadr_mj_t], ref_q)
            kp_h_p_new, kp_h_q_new = fk_sim.keypoints(ref_pos, ref_quat, ref_q, sel_ids)
            kp_h_p_new[:, i_ank_l], kp_h_q_new[:, i_ank_l] = pin_l_p, pin_l_q
            kp_h_p_new[:, i_ank_r], kp_h_q_new[:, i_ank_r] = pin_r_p, pin_r_q
            kp_hold_p = torch.where(just_done.view(B, 1, 1), kp_h_p_new, kp_hold_p)
            kp_hold_q = torch.where(just_done.view(B, 1, 1), kp_h_q_new, kp_hold_q)

        pw_f = torch.where(walking.view(B, 1, 1, 1), kp_w_p, kp_hold_p.unsqueeze(1).expand(B, F, N, 3))
        qw_f = torch.where(walking.view(B, 1, 1, 1), kp_w_q, kp_hold_q.unsqueeze(1).expand(B, F, N, 4))
        step_one(pw_f, qw_f)

    # Record walk_real right before Reach 1
    p1_w = sim.qpos[:, :3].clone()
    y1_w = GE.yaw_of_quat_wxyz(sim.qpos[:, 3:7])
    walk_real = []
    for b in range(B):
        if plans[b]["walk"] is None:
            walk_real.append(None)
        else:
            c, s = math.cos(float(y0_w[b])), math.sin(float(y0_w[b]))
            dp_xy = (p1_w[b, :2] - p0_w[b, :2]).cpu().numpy()
            walk_real.append([float(c * dp_xy[0] + s * dp_xy[1]), float(-s * dp_xy[0] + c * dp_xy[1]),
                              float(D3.wrap(float(y1_w[b]) - float(y0_w[b])))])

    # Now execute Reach 1 (exact slot 0 commands) using BatchedWholeBodyIK (10 waypoints) + min-jerk blend!
    hand_off = torch.tensor([0.13, 0.0, 0.0], dtype=torch.float32, device="cuda")
    cur_p = torch.stack([
        sim.xpos[:, sim.b_wrist_l] + torch.einsum("bij,j->bi", sim.xmat[:, sim.b_wrist_l], hand_off),
        sim.xpos[:, sim.b_wrist_r] + torch.einsum("bij,j->bi", sim.xmat[:, sim.b_wrist_r], hand_off),
    ], dim=1)  # (B, 2, 3)
    cur_r = torch.stack([sim.xmat[:, sim.b_wrist_l], sim.xmat[:, sim.b_wrist_r]], dim=1)  # (B, 2, 3, 3)

    t_pos = cur_p.clone()
    t_rot = cur_r.clone()
    hw = torch.full((B, 2), 0.3, dtype=torch.float32, device="cuda")
    pzs = torch.full((B,), -1.0, dtype=torch.float32, device="cuda")
    move_mask = torch.zeros((B, 2), dtype=torch.bool, device="cuda")
    for b, pl in enumerate(plans):
        cmd = pl["cmds"][0]
        if cmd["pelvis_z"] is not None:
            pzs[b] = float(cmd["pelvis_z"])
        pb = sim.qpos[b, :3].cpu().numpy()
        yb = float(GE.yaw_of_quat_wxyz(sim.qpos[b : b + 1, 3:7]).item())
        Rh = L.rot_z(yb)
        for s, hc in cmd["hands"].items():
            si = 0 if s == "left" else 1
            tw = np.r_[pb[:2] + (Rh @ np.r_[hc["target"][:2], 0.0])[:2], hc["target"][2]]
            rw = L.rot_z(yb + hc["dyaw"]) @ L.rot_y(hc["pitch"]) @ D3.rot_x(hc["roll"])
            t_pos[b, si] = torch.tensor(tw, dtype=torch.float32, device="cuda")
            t_rot[b, si] = torch.tensor(rw, dtype=torch.float32, device="cuda")
            hw[b, si] = 1.0
            move_mask[b, si] = True

    # Solve 10-waypoint WholeBodyIK on GPU
    K_WP = 10
    prob = gik.build_problem(sim.qpos[:, :3], sim.qpos[:, 3:7], sim.qpos[:, sim.qadr_mj_t], pelvis_z_target=pzs)
    rv_all = GK.rotvec_batch(cur_r.transpose(-1, -2) @ t_rot)
    wp_pos = torch.empty((B, K_WP + 1, 3), dtype=torch.float32, device="cuda")
    wp_quat = torch.empty((B, K_WP + 1, 4), dtype=torch.float32, device="cuda")
    wp_q = torch.empty((B, K_WP + 1, 29), dtype=torch.float32, device="cuda")
    wp_pos[:, 0], wp_quat[:, 0], wp_q[:, 0] = ref_pos, ref_quat, ref_q
    for w in range(1, K_WP + 1):
        u = w / K_WP
        tp_w = cur_p + u * (t_pos - cur_p)
        tr_w = cur_r @ GK.expmap_batch(u * rv_all)
        it = 35 if w == K_WP else (15 if w == 1 else 8)
        sol = gik.solve(prob, tp_w, tr_w, hw, iters=it, tol=1e-7)
        wp_pos[:, w], wp_quat[:, w], wp_q[:, w] = sol["pos"], sol["quat"], sol["joints"]
    ik_errs = sol["hand_err"].cpu().numpy()  # (B, 2)

    # Duration per world
    dists = torch.linalg.norm(t_pos - cur_p, dim=-1)  # (B, 2)
    max_dist = torch.where(move_mask, dists, torch.zeros_like(dists)).max(dim=1).values
    dur = torch.clamp(max_dist / 0.15, min=0.6)  # (B,)
    leg_dur = dur / K_WP

    # Re-pin ankles at reach start (exact match to sc_collect repin_at=f+1)
    pin_l_p, pin_l_q = sim.xpos[:, sim.b_ankle_l].clone(), sim.xquat[:, sim.b_ankle_l].clone()
    pin_r_p, pin_r_q = sim.xpos[:, sim.b_ankle_r].clone(), sim.xquat[:, sim.b_ankle_r].clone()

    # Run Reach 1 + 1.5s settle
    max_rsteps = int(math.ceil((float(dur.max().item()) + 1.5) / 0.02))
    b_idx = torch.arange(B, device="cuda").unsqueeze(1).expand(B, F)
    for rs in range(max_rsteps):
        tt_f = (rs * 0.02) + fidx_t.expand(B, F)  # (B, F)
        ld = leg_dur.unsqueeze(1)  # (B, 1)
        seg_i = torch.clamp((tt_f / ld).long(), 0, K_WP - 1)
        u = torch.clamp((tt_f - seg_i.float() * ld) / ld, 0.0, 1.0)
        past = tt_f >= dur.unsqueeze(1)
        u = torch.where(past, torch.ones_like(u), u)
        seg_i = torch.where(past, torch.full_like(seg_i, K_WP - 1), seg_i)

        s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
        ds = torch.where(past, torch.zeros_like(u), 30.0 * u * u * (1.0 - u) ** 2 / ld)

        pa = wp_pos[b_idx, seg_i]; pb = wp_pos[b_idx, seg_i + 1]
        qa = wp_quat[b_idx, seg_i]; qb = wp_quat[b_idx, seg_i + 1]
        dot = (qa * qb).sum(dim=-1, keepdim=True)
        qb = torch.where(dot < 0.0, -qb, qb)
        ja = wp_q[b_idx, seg_i]; jb = wp_q[b_idx, seg_i + 1]

        p_f = pa + s.unsqueeze(-1) * (pb - pa)
        q_f = (1.0 - s.unsqueeze(-1)) * qa + s.unsqueeze(-1) * qb
        q_f = q_f / torch.linalg.norm(q_f, dim=-1, keepdim=True).clamp(min=1e-12)
        j_f = ja + s.unsqueeze(-1) * (jb - ja)
        v_f = ds.unsqueeze(-1) * (jb - ja)
        j_extrap = j_f + v_f * fidx_t.unsqueeze(-1)

        kp_p, kp_q = fk_sim.keypoints(p_f, q_f, j_extrap, sel_ids)  # (B, F, N, 3/4)
        kp_p[:, :, i_ank_l] = pin_l_p.unsqueeze(1)
        kp_q[:, :, i_ank_l] = pin_l_q.unsqueeze(1)
        kp_p[:, :, i_ank_r] = pin_r_p.unsqueeze(1)
        kp_q[:, :, i_ank_r] = pin_r_q.unsqueeze(1)
        step_one(kp_p, kp_q)

    # Measure final jaw errors for Reach 1
    end_p = torch.stack([
        sim.xpos[:, sim.b_wrist_l] + torch.einsum("bij,j->bi", sim.xmat[:, sim.b_wrist_l], hand_off),
        sim.xpos[:, sim.b_wrist_r] + torch.einsum("bij,j->bi", sim.xmat[:, sim.b_wrist_r], hand_off),
    ], dim=1).cpu().numpy()
    end_r = torch.stack([sim.xmat[:, sim.b_wrist_l], sim.xmat[:, sim.b_wrist_r]], dim=1).cpu().numpy()
    tp_np = t_pos.cpu().numpy()
    tr_np = t_rot.cpu().numpy()
    res = []
    for b, pl in enumerate(plans):
        cmd = pl["cmds"][0]
        errs = {}
        for s in cmd["hands"]:
            si = 0 if s == "left" else 1
            je = 100.0 * float(np.linalg.norm(end_p[b, si] - tp_np[b, si]))
            ae = float(np.degrees(np.arccos(np.clip((np.trace(tr_np[b, si].T @ end_r[b, si]) - 1) / 2, -1, 1))))
            errs[s] = (je, ae, 100.0 * float(ik_errs[b, si]))
        res.append(dict(id=ids[b], walk_real=walk_real[b], errs=errs, pel_z=float(sim.qpos[b, 2].item())))
    return res


def main():
    table = json.loads((REPO / "scripts/experiments/selfmodel_data3_20261125/d3_reach_table.json").read_text())
    # Pick 32 in-place + 16 d3-walk + 16 task-walk reset ids
    ip_ids, d3_ids, tk_ids = [], [], []
    for i in range(500):
        pl = D3.reset_plan(np.random.default_rng(SC.SEED + i), table, True)
        if pl["cmds"][0]["mode"] == "both":
            continue
        if pl["walk"] is None:
            if len(ip_ids) < 32:
                ip_ids.append(i)
        else:
            if SC.task_walk(SC.ID0 + i):
                if len(tk_ids) < 16:
                    tk_ids.append(i)
            else:
                if len(d3_ids) < 16:
                    d3_ids.append(i)
        if len(ip_ids) == 32 and len(d3_ids) == 16 and len(tk_ids) == 16:
            break
    ids = ip_ids + d3_ids + tk_ids
    print(f"Testing {len(ids)} real resets against frozen CPU b1/data3: 32 in-place, 16 d3-walk, 16 task-walk", flush=True)

    cpu = load_cpu_reference(ids, table)
    t0 = time.perf_counter()
    gpu = run_gpu_parity(ids, table, use_bf16=True)
    print(f"GPU {len(ids)} resets (BF16) took {time.perf_counter() - t0:.2f} s", flush=True)

    print("\n=== SIDE-BY-SIDE PARITY (First 24 + Full 64 Summary) ===")
    je_c_ip, je_g_ip, je_c_wk, je_g_wk = [], [], [], []
    ae_c_ip, ae_g_ip, ae_c_wk, ae_g_wk = [], [], [], []
    ik_c_all, ik_g_all = [], []
    wk_diff_cm, wk_yaw_diff = [], []
    shown = 0
    for c, g in zip(cpu, gpu):
        s0 = c["seg"]
        if s0 is None or s0["fell"]:
            continue
        kind = "in-place" if c["plan"]["walk"] is None else ("walk-" + c["plan"]["walk"]["kind"])
        side = c["plan"]["cmds"][0]["mode"]
        c_je, c_ae, c_ik = s0["jaw_err_cm"], s0["att_err_deg"], s0["ik_err_cm"]
        g_je, g_ae, g_ik = g["errs"][side]
        ik_c_all.append(c_ik); ik_g_all.append(g_ik)
        wstr = ""
        if c["plan"]["walk"] is not None:
            cr = np.array(s0["walk_real"])
            gr = np.array(g["walk_real"])
            wd = 100.0 * float(np.linalg.norm(cr[:2] - gr[:2]))
            wy = abs(math.degrees(D3.wrap(cr[2] - gr[2])))
            wk_diff_cm.append(wd); wk_yaw_diff.append(wy)
            wstr = f" | walk diff {wd:.2f}cm / {wy:.2f}deg"
            je_c_wk.append(c_je); je_g_wk.append(g_je)
            ae_c_wk.append(c_ae); ae_g_wk.append(g_ae)
        else:
            je_c_ip.append(c_je); je_g_ip.append(g_je)
            ae_c_ip.append(c_ae); ae_g_ip.append(g_ae)
        if shown < 24:
            print(f"  id={c['id']:3d} [{kind:9s}] CPU: jaw={c_je:5.2f}cm att={c_ae:5.1f}deg ik={c_ik:4.2f}cm | GPU: jaw={g_je:5.2f}cm att={g_ae:5.1f}deg ik={g_ik:4.2f}cm (diff {g_je-c_je:+.2f}cm){wstr}")
            shown += 1

    print("\nSUMMARY (64 real resets vs frozen CPU b1/data3):")
    print(f"  In-place (n={len(je_c_ip)}): jaw_err med CPU={np.median(je_c_ip):.2f}cm GPU={np.median(je_g_ip):.2f}cm (|diff| med={np.median(np.abs(np.array(je_g_ip)-np.array(je_c_ip))):.2f}cm) | att med CPU={np.median(ae_c_ip):.1f}deg GPU={np.median(ae_g_ip):.1f}deg")
    print(f"  Walk-1st (n={len(je_c_wk)}): jaw_err med CPU={np.median(je_c_wk):.2f}cm GPU={np.median(je_g_wk):.2f}cm (|diff| med={np.median(np.abs(np.array(je_g_wk)-np.array(je_c_wk))):.2f}cm) | att med CPU={np.median(ae_c_wk):.1f}deg GPU={np.median(ae_g_wk):.1f}deg")
    print(f"  IK err   (n={len(ik_c_all)}): med CPU={np.median(ik_c_all):.3f}cm GPU={np.median(ik_g_all):.3f}cm | p90 CPU={np.percentile(ik_c_all,90):.2f}cm GPU={np.percentile(ik_g_all,90):.2f}cm")
    if wk_diff_cm:
        print(f"  Walk stop parity (n={len(wk_diff_cm)}): pos diff med={np.median(wk_diff_cm):.2f}cm (p90 {np.percentile(wk_diff_cm,90):.2f}cm), yaw diff med={np.median(wk_yaw_diff):.2f}deg")


if __name__ == "__main__":
    main()
