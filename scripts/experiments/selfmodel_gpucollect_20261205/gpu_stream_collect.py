"""Zero-Tail-Waste Streaming GPU Collector for 90,000 ScaleBFM Resets on 1× RTX 5090.

Uses per-environment auto-reset (`B = 8,192` worlds continuously busy), fused single-kernel
`WarpG1FK` (`0.14 ms` for 40,960 FKs), CUDA-graphed `mujoco_warp` physics, vectorized
`BatchedOdoRoot` + `BatchedWalkRef`, and periodic batched GPU `BatchedWholeBodyIK`!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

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

import d3_collect as D3  # noqa: E402
import sc_collect as SC  # noqa: E402
import gpu_kinematics as GK  # noqa: E402
import gpu_env as GE  # noqa: E402
import warp_fk as WFK  # noqa: E402
from gpu_collect_scalebfm import generate_all_plans, parse_parts, save_part_npz  # noqa: E402

L = D3.L
FPS, TICKS, DT = 50, 5, 0.02
K0 = 3
WALK_F = 35
FIRST_OPEN_F = 10
SETTLE_V = 0.02
SETTLE_F = 25
SETTLE_MAX_F = 150
FALL_Z = 0.45
LOST_M = 0.50
MAX_ROWS = 180  # 18.0 s at 10 Hz (covers worst 12s slow rel + 3s timeout)

ST_INIT = 0
ST_WALK = 1
ST_POST_WALK = 2
ST_REACH = 3
ST_WAIT_PLAN = 4
ST_IDLE = 5


def build_subset_waypoints(
    plan_ids_np: np.ndarray,
    active_items: list[dict | None],
    slot_idx_np: np.ndarray,
    pel_pos_np: np.ndarray,   # (M, 3)
    pel_yaw_np: np.ndarray,   # (M,)
    meas_p_np: np.ndarray,    # (M, 2, 3) [left, right]
    meas_r_np: np.ndarray,    # (M, 2, 3, 3) [left, right]
    pre_world: dict,          # (b, side) -> dict(g, R, pre)
    table: dict,
    cfg_b: dict,
    K_WP: int,
):
    """Build polyline waypoints (M, K_WP, 2, 3/3x3) for ONLY the M worlds ready to plan."""
    M = len(plan_ids_np)
    tp_wps = np.broadcast_to(meas_p_np[:, None, :, :], (M, K_WP, 2, 3)).copy().astype(np.float32)
    tr_wps = np.broadcast_to(meas_r_np[:, None, :, :, :], (M, K_WP, 2, 3, 3)).copy().astype(np.float32)
    hw = np.full((M, 2), 0.3, dtype=np.float32)
    pzs = np.full((M,), -1.0, dtype=np.float32)
    ik_from_ref = np.zeros(M, dtype=bool)
    dur = np.full(M, 0.6, dtype=np.float32)
    metas = [None] * M

    for m, b in enumerate(plan_ids_np):
        item = active_items[b]
        is_b = item["mode_b"]
        pl = item["plan"]
        sl_i = int(slot_idx_np[b])

        p = pel_pos_np[m].astype(np.float64)
        yaw = float(pel_yaw_np[m])
        Rh = L.rot_z(yaw)
        to_w = lambda th: np.r_[p[:2] + (Rh @ np.r_[th[:2], 0.0])[:2], th[2]]

        if not is_b:
            cmd = pl["cmds"][sl_i]
            kind = "d3"
            pz = cmd["pelvis_z"]
            speed = 0.15
            pair_att = 0
            hands_spec = {}
            for s, hc in cmd["hands"].items():
                tw = to_w(hc["target"])
                rw = L.rot_z(yaw + hc["dyaw"]) @ L.rot_y(hc["pitch"]) @ D3.rot_x(hc["roll"])
                hands_spec[s] = dict(
                    start=None, vias=[], target_w=tw, rot_w=rw,
                    dyaw=hc["dyaw"], pitch=hc["pitch"], roll=hc["roll"],
                    core=bool(hc["core"]), back=0.0,
                )
        else:
            it = pl["slots"][sl_i]
            kind = it["kind"]
            pz = it["pelvis_z"]
            speed = float(it["speed"])
            pair_att = int(it.get("pair_att", 0))
            if kind == "entry":
                ik_from_ref[m] = True
            hands_spec = {}
            for s, hs in it["hands"].items():
                si = 0 if s == "left" else 1
                mp, mr = meas_p_np[m, si].astype(np.float64), meas_r_np[m, si].astype(np.float64)
                hc = dict(start=None, vias=[], back=0.0, core=bool(hs.get("core", False)))
                if kind == "pre":
                    Rg = Rh @ D3.R_of(hs["att"])
                    g_w = to_w(hs["grasp"])
                    pre_w = g_w - hs["back"] * D3.palm_n(Rg, s)
                    pre_world[(b, s)] = dict(g=g_w, R=Rg, pre=pre_w)
                    hc.update(target_w=pre_w, rot_w=Rg, back=float(hs["back"]))
                elif kind == "entry":
                    Wst = pre_world[(b, s)]
                    hc.update(
                        target_w=Wst["g"], rot_w=Wst["R"], back=float(hs["back"]),
                        start=mp + cfg_b["entry_cont"] * (Wst["pre"] - mp),
                    )
                elif kind == "rel":
                    rng = np.random.default_rng(hs["seed"])
                    row = table["rows"][s][D3.pz_key(pz)]
                    hh = np.r_[(Rh.T @ np.r_[mp[:2] - p[:2], 0.0])[:2], mp[2]]
                    t_rel = None
                    for _ in range(int(cfg_b["tries"])):
                        v = rng.normal(size=3)
                        cand = hh + hs["d"] * v / np.linalg.norm(v)
                        if D3.in_table(row, cand):
                            t_rel = cand
                            break
                    if t_rel is None:
                        t_rel = D3.sample_target(rng, row, s, False)
                    Rw = Rotation.from_rotvec(hs["axis"] * hs["theta"]).as_matrix() @ mr if hs["small"] else Rh @ D3.R_of(hs["att"])
                    hc.update(target_w=to_w(t_rel), rot_w=Rw)
                else:  # detour
                    tw = to_w(hs["target"])
                    out_v = Rh @ np.array([0.0, -1.0 if s == "right" else 1.0, 0.0])
                    vias = [mp + tk * (tw - mp) + np.array([0.0, 0.0, up]) + o * out_v for tk, up, o in hs["vias"]]
                    for v in vias:
                        v[2] = min(v[2], D3.Z_RANGE[1] + 0.1)
                    hc.update(target_w=tw, rot_w=Rh @ D3.R_of(hs["att"]), vias=vias)
                dyaw, pitch, roll = D3.euler_zyx(Rh.T @ hc["rot_w"])
                hc.update(dyaw=dyaw, pitch=pitch, roll=roll)
                hands_spec[s] = hc

        if pz is not None:
            pzs[m] = float(pz)

        if len(hands_spec) == 2 and kind == "detour":
            nv = min(len(hands_spec["left"]["vias"]), len(hands_spec["right"]["vias"]))
            hands_spec["left"]["vias"] = hands_spec["left"]["vias"][:nv]
            hands_spec["right"]["vias"] = hands_spec["right"]["vias"][:nv]

        sides_act = list(hands_spec.keys())
        n_legs = 1 + len(hands_spec[sides_act[0]]["vias"])
        leg_pts = {}
        for s in sides_act:
            si = 0 if s == "left" else 1
            sp = hands_spec[s]
            p_start = meas_p_np[m, si].astype(np.float64) if sp["start"] is None else np.asarray(sp["start"], float)
            leg_pts[s] = [p_start] + [np.asarray(v, float) for v in sp["vias"]] + [np.asarray(sp["target_w"], float)]

        leg_lens = [
            max(float(np.linalg.norm(leg_pts[s][lg + 1] - leg_pts[s][lg])) for s in sides_act)
            for lg in range(n_legs)
        ]
        leg_durs = [max(0.6, ll / speed) for ll in leg_lens]
        tot_dur = float(sum(leg_durs))
        dur[m] = tot_dur
        cum_t = np.r_[0.0, np.cumsum(leg_durs)]

        for s in sides_act:
            si = 0 if s == "left" else 1
            hw[m, si] = 1.0
            mr = meas_r_np[m, si].astype(np.float64)
            gr = hands_spec[s]["rot_w"]
            rv = Rotation.from_matrix(mr.T @ gr).as_rotvec()
            pts_s = leg_pts[s]
            for k in range(K_WP):
                tk = ((k + 1) / K_WP) * tot_dur
                lg = int(np.clip(np.searchsorted(cum_t, tk, side="right") - 1, 0, n_legs - 1))
                ul = float(np.clip((tk - cum_t[lg]) / max(leg_durs[lg], 1e-9), 0.0, 1.0))
                tp_wps[m, k, si] = (pts_s[lg] + ul * (pts_s[lg + 1] - pts_s[lg])).astype(np.float32)
                frac_r = ul if lg == 0 else 1.0
                tr_wps[m, k, si] = (mr @ Rotation.from_rotvec(frac_r * rv).as_matrix()).astype(np.float32)

        if len(sides_act) == 1 and kind != "detour":
            s = sides_act[0]
            si = 0 if s == "left" else 1
            hc = hands_spec[s]
            mp = meas_p_np[m, si].astype(np.float64)
            mr = meas_r_np[m, si].astype(np.float64)
            att_chg = float(np.degrees(np.arccos(np.clip((np.trace(mr.T @ hc["rot_w"]) - 1.0) / 2.0, -1.0, 1.0))))
            metas[m] = dict(
                side=1 if s == "right" else -1,
                si=si,
                kind=kind,
                pair_att=pair_att,
                pelvis_z=-1.0 if pz is None else float(pz),
                target_w=hc["target_w"],
                rot_w=hc["rot_w"],
                dyaw=float(hc["dyaw"]),
                pitch=float(hc["pitch"]),
                roll=float(hc["roll"]),
                core=bool(hc["core"]),
                reach_s=tot_dur,
                pre_back_cm=100.0 * float(hc["back"]),
                d_start_cm=100.0 * float(np.linalg.norm(hc["target_w"] - mp)),
                att_change_deg=att_chg,
                is_b=is_b,
            )

    return tp_wps, tr_wps, hw, pzs, ik_from_ref, dur, metas


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--ik-batch-min", type=int, default=2048, help="Trigger batched IK once >= this many worlds wait")
    ap.add_argument("--ik-max-wait", type=int, default=120, help="Max 50Hz ticks between IK flushes while worlds wait")
    ap.add_argument(
        "--parts",
        default="b1:data3:30000:81000000:50000000,b1:data3b:15000:83000000:60000000,b2:data3:30000:81100000:50100000,b2:data3b:15000:83100000:60100000",
    )
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--compress", action="store_true")
    ap.add_argument("--plan-workers", type=int, default=16)
    a = ap.parse_args()

    t_wall0 = time.perf_counter()
    parts_spec = parse_parts(a.parts)
    total_resets = sum(p[2] for p in parts_spec)
    table_path = REPO / "scripts/experiments/selfmodel_data3_20261125/d3_reach_table.json"
    table = json.loads(table_path.read_text())
    cfg_b = D3.b_config(None)

    print(
        f"=== Streaming GPU ScaleBFM Collector: {total_resets:,} resets, B={a.batch_size}, "
        f"bf16={not a.fp32}, ik_min={a.ik_batch_min} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    items_d3, items_b = generate_all_plans(parts_spec, table_path, n_workers=a.plan_workers)
    # Put longer resets (data3b walk-first -> data3b in-place -> data3 walk-first -> data3 in-place) FIRST in the queue
    # so the tail at the very end of the queue consists ONLY of short in-place data3 resets (< 10s)!
    queue = (
        sorted(items_b, key=lambda x: -(x["est_w"] + x["est_slot_s"]))
        + sorted(items_d3, key=lambda x: -(x["est_w"] + x["est_slot_s"]))
    )
    plan_gen_s = time.perf_counter() - t0
    print(f"Plans generated in {plan_gen_s:.2f}s: {len(items_d3):,} data3 + {len(items_b):,} data3b = {len(queue):,} resets", flush=True)

    # Init GPU engines ONCE
    t0 = time.perf_counter()
    B = min(a.batch_size, len(queue))
    xml_sim = str(REPO / "outputs/selfmodel_dex1data_20261201/scene/simple_g1_dex1/scene_locomani.xml")
    xml_ik = str(REPO / "outputs/scene/walk_mars/scene_locomani.xml")

    bpol = GE.BatchedScaleBFM("cuda", use_bf16=not a.fp32)
    bpol.init_warp_fk(B)
    sim = GE.BatchedWarpSim(xml_sim, B, bpol, "cuda")
    fk_sim = GK.BatchedG1FK(xml_sim, "cuda", skip_fixed=True)
    fk_ik = GK.BatchedG1FK(xml_ik, "cuda", skip_fixed=False)
    gik = GK.BatchedWholeBodyIK(fk_ik, tool_offset=(0.13, 0.0, 0.0))
    sel_ids = [fk_sim.name_to_local[n] for n in bpol.sel]
    wfk_kp = WFK.WarpG1FK.from_batched_fk(fk_sim, sel_ids, max_M=B * bpol.F, device="cuda")
    odo = GE.BatchedOdoRoot(B, fk_sim, "cuda")
    wref = GE.BatchedWalkRef(B, fk_sim, sel_ids, sim.clean_q_mj, "cuda")

    dev = sim.dev
    H, F, N = bpol.H, bpol.F, bpol.N
    i_ank_l = bpol.isel["left_ankle_roll_link"]
    i_ank_r = bpol.isel["right_ankle_roll_link"]
    i_wr_l = bpol.isel["left_wrist_yaw_link"]
    i_wr_r = bpol.isel["right_wrist_yaw_link"]
    K_WP = 10

    hand_off = torch.tensor([0.13, 0.0, 0.0], dtype=torch.float32, device=dev)
    torso_off = torch.tensor([0.0, 0.0, 0.35], dtype=torch.float32, device=dev)
    g_world = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev).view(1, 3).expand(B, 3)
    fidx_t = torch.tensor(bpol.fidx, dtype=torch.float32, device=dev).view(1, F) * DT
    clean_qpos_t = torch.tensor(sim.clean_qpos, dtype=torch.float32, device=dev)
    clean_q_mj_t = torch.tensor(sim.clean_q_mj, dtype=torch.float32, device=dev)
    sole_loc_l = fk_sim.sole_local_t[0]
    sole_loc_r = fk_sim.sole_local_t[1]
    foot_corners_l = sim.foot_corners_local[sim.b_ankle_l]
    foot_corners_r = sim.foot_corners_local[sim.b_ankle_r]

    # Policy history
    rq = torch.zeros(B, H, 4, dtype=torch.float32, device=dev)
    av = torch.zeros(B, H, 3, dtype=torch.float32, device=dev)
    dp = torch.zeros(B, H, 29, dtype=torch.float32, device=dev)
    dv = torch.zeros(B, H, 29, dtype=torch.float32, device=dev)
    ac = torch.zeros(B, H, 29, dtype=torch.float32, device=dev)
    mode = torch.full((B,), 4, dtype=torch.long, device=dev)

    # Per-world state tensors
    state = torch.full((B,), ST_IDLE, dtype=torch.long, device=dev)
    has_walk = torch.zeros(B, dtype=torch.bool, device=dev)
    f_local = torch.zeros(B, dtype=torch.long, device=dev)
    open_f = torch.zeros(B, dtype=torch.long, device=dev)
    f_cmd = torch.zeros(B, dtype=torch.long, device=dev)
    f_end_rel = torch.zeros(B, dtype=torch.long, device=dev)
    w_f0 = torch.zeros(B, dtype=torch.long, device=dev)

    # Walk parameters tensor dict (allocated for all B worlds, updated when worlds enter ST_WALK)
    zero_b = torch.zeros(B, dtype=torch.float32, device=dev)
    zero_b2 = torch.zeros(B, 2, dtype=torch.float32, device=dev)
    walk_d = wref.plan_batch(zero_b2, zero_b, zero_b, zero_b2, zero_b, torch.zeros(B, dtype=torch.bool, device=dev))

    # Reach / Hold reference tensors
    pin_l_p = torch.zeros(B, 3, dtype=torch.float32, device=dev)
    pin_l_q = torch.zeros(B, 4, dtype=torch.float32, device=dev); pin_l_q[:, 0] = 1.0
    pin_r_p = torch.zeros(B, 3, dtype=torch.float32, device=dev)
    pin_r_q = torch.zeros(B, 4, dtype=torch.float32, device=dev); pin_r_q[:, 0] = 1.0
    ref_pos = torch.zeros(B, 3, dtype=torch.float32, device=dev)
    ref_quat = torch.zeros(B, 4, dtype=torch.float32, device=dev); ref_quat[:, 0] = 1.0
    ref_q = clean_q_mj_t.unsqueeze(0).repeat(B, 1)
    kp_hold_p = torch.zeros(B, N, 3, dtype=torch.float32, device=dev)
    kp_hold_q = torch.zeros(B, N, 4, dtype=torch.float32, device=dev); kp_hold_q[..., 0] = 1.0
    kp_end_p = torch.zeros(B, N, 3, dtype=torch.float32, device=dev)
    kp_end_q = torch.zeros(B, N, 4, dtype=torch.float32, device=dev); kp_end_q[..., 0] = 1.0

    wp_pos = torch.zeros(B, K_WP + 1, 3, dtype=torch.float32, device=dev)
    wp_quat = torch.zeros(B, K_WP + 1, 4, dtype=torch.float32, device=dev); wp_quat[..., 0] = 1.0
    wp_q = clean_q_mj_t.view(1, 1, 29).repeat(B, K_WP + 1, 1)
    dur_t = torch.full((B,), 0.6, dtype=torch.float32, device=dev)
    leg_dur_t = torch.full((B,), 0.6 / K_WP, dtype=torch.float32, device=dev)
    anc_pel_xy = torch.zeros(B, 2, dtype=torch.float32, device=dev)
    anc_ref_xy = torch.zeros(B, 2, dtype=torch.float32, device=dev)
    is_right_t = torch.ones(B, dtype=torch.bool, device=dev)

    # Settle & 10 Hz 4-slot pre-command ring + per-world segment buffer
    pts_ring = torch.zeros(B, TICKS + 1, 3, 3, dtype=torch.float32, device=dev)
    v_ring = torch.full((B, SETTLE_F), 1e9, dtype=torch.float32, device=dev)
    quiet_cnt = torch.zeros(B, dtype=torch.long, device=dev)
    pend_fell_h = torch.zeros(B, dtype=torch.bool, device=dev)
    pend_fell_l = torch.zeros(B, dtype=torch.bool, device=dev)

    # 4-slot 10 Hz ring (f-15, f-10, f-5, f)
    S_r10 = torch.zeros(B, 4, 65, dtype=torch.float32, device=dev)
    W_r10 = torch.zeros(B, 4, 13, dtype=torch.float32, device=dev)
    Jr_r10 = torch.zeros(B, 4, 6, dtype=torch.float32, device=dev)
    Jl_r10 = torch.zeros(B, 4, 6, dtype=torch.float32, device=dev)
    rhr_r10 = torch.zeros(B, 4, 3, dtype=torch.float32, device=dev)
    rhl_r10 = torch.zeros(B, 4, 3, dtype=torch.float32, device=dev)
    pq_r10 = torch.zeros(B, 4, 4, dtype=torch.float32, device=dev); pq_r10[..., 0] = 1.0

    # Per-world active segment recording buffer
    S_seg = torch.empty((B, MAX_ROWS, 65), dtype=torch.float32, device=dev)
    W_seg = torch.empty((B, MAX_ROWS, 13), dtype=torch.float32, device=dev)
    J_seg = torch.empty((B, MAX_ROWS, 6), dtype=torch.float32, device=dev)
    C_seg = torch.empty((B, MAX_ROWS, 4), dtype=torch.float32, device=dev)
    seg_row = torch.zeros(B, dtype=torch.long, device=dev)

    # CPU-side per-world metadata
    active_items: list[dict | None] = [None] * B
    slot_idx_np = np.zeros(B, dtype=np.int64)
    n_slots_np = np.zeros(B, dtype=np.int64)
    chain_cnt_np = np.zeros(B, dtype=np.int64)
    skip_entry_np = np.zeros(B, dtype=bool)
    walk_p0_np = np.zeros((B, 2), dtype=np.float64)
    walk_y0_np = np.zeros(B, dtype=np.float64)
    walk_cmd_np = np.zeros((B, 3), dtype=np.float32)
    walk_real_np = np.zeros((B, 3), dtype=np.float32)
    walk_task_np = np.zeros(B, dtype=np.int64)
    walked_np = np.zeros(B, dtype=bool)
    active_meta: list[dict | None] = [None] * B
    active_ik_err_np = np.zeros(B, dtype=np.float64)
    active_ref_q_np = np.zeros((B, 29), dtype=np.float32)
    active_ref_pel_np = np.zeros((B, 7), dtype=np.float32)
    active_start_np = np.zeros((B, 4), dtype=np.float32)
    pre_world: dict = {}

    part_buckets: dict[str, list[dict]] = {p[0]: [] for p in parts_spec}
    timers = dict(sim_s=0.0, fk_s=0.0, ik_s=0.0, pack_s=0.0, reset_s=0.0)
    init_s = time.perf_counter() - t0
    print(f"GPU streaming engine ready in {init_s:.2f}s (VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB)", flush=True)

    q_ptr = 0
    done_resets = 0
    tot_fell = 0
    tot_lost = 0
    ik_calls = 0
    f_global = 0
    ten_hz_k = 0
    last_ik_f = 0

    def assign_resets(env_ids_np: np.ndarray) -> None:
        nonlocal q_ptr
        if len(env_ids_np) == 0:
            return
        tr0 = time.perf_counter()
        n_assign = min(len(env_ids_np), len(queue) - q_ptr)
        assign_ids = env_ids_np[:n_assign]
        idle_ids = env_ids_np[n_assign:]

        if len(idle_ids) > 0:
            id_t = torch.tensor(idle_ids, dtype=torch.long, device=dev)
            state[id_t] = ST_IDLE
            mode[id_t] = 4
            sim.qpos[id_t] = clean_qpos_t
            sim.qvel[id_t] = 0.0
            sim.ctrl[id_t] = 0.0
            sim.qacc_ws[id_t] = 0.0
            for b in idle_ids:
                active_items[b] = None
                active_meta[b] = None

        if n_assign == 0:
            timers["reset_s"] += time.perf_counter() - tr0
            return

        noises = np.empty((n_assign, 29), dtype=np.float32)
        hw_mask = np.zeros(n_assign, dtype=bool)
        for j, b in enumerate(assign_ids):
            it = queue[q_ptr]
            q_ptr += 1
            active_items[b] = it
            active_meta[b] = None
            slot_idx_np[b] = 0
            n_slots_np[b] = 4 if it["mode_b"] else 2
            chain_cnt_np[b] = 0
            skip_entry_np[b] = False
            walk_cmd_np[b] = 0.0
            walk_real_np[b] = 0.0
            walk_task_np[b] = 0
            walked_np[b] = it["plan"]["walk"] is not None
            hw_mask[j] = walked_np[b]
            noises[j] = it["noise"]
            pre_world.pop((b, "left"), None)
            pre_world.pop((b, "right"), None)

        idx_t = torch.tensor(assign_ids, dtype=torch.long, device=dev)
        n_t = torch.tensor(noises, dtype=torch.float32, device=dev)

        # Build spawn qpos with exact 5mm foot drop via WarpG1FK (0.05 ms, ZERO mjw.forward!)
        qpos_new = clean_qpos_t.unsqueeze(0).repeat(n_assign, 1)
        qpos_new[:, sim.qadr_s_t] = torch.clamp(qpos_new[:, sim.qadr_s_t] + n_t, sim.lim_s_lo, sim.lim_s_hi)
        q_mj_new = qpos_new[:, sim.qadr_mj_t]
        p_kp, q_kp = wfk_kp.forward(q_mj_new, qpos_new[:, :3], qpos_new[:, 3:7], clone_out=True)

        # Lowest foot corner z across both ankles
        al_p, al_q = p_kp[:, i_ank_l], q_kp[:, i_ank_l]
        ar_p, ar_q = p_kp[:, i_ank_r], q_kp[:, i_ank_r]
        al_m = GK.quat_to_mat_wxyz(al_q)
        ar_m = GK.quat_to_mat_wxyz(ar_q)
        cz_l = al_p[:, 2:3] + torch.einsum("bj,mj->bm", al_m[:, 2, :], foot_corners_l)
        cz_r = ar_p[:, 2:3] + torch.einsum("bj,mj->bm", ar_m[:, 2, :], foot_corners_r)
        dz = 0.005 - torch.minimum(cz_l.min(dim=1).values, cz_r.min(dim=1).values)
        qpos_new[:, 2] += dz
        al_p[:, 2] += dz
        ar_p[:, 2] += dz

        # Write spawn state directly into MuJoCo Warp + fresh pelvis/sole xpos for tick-0 OdoRoot!
        sim.qpos[idx_t] = qpos_new
        sim.qvel[idx_t] = 0.0
        sim.ctrl[idx_t] = 0.0
        sim.qacc_ws[idx_t] = 0.0
        sim.xpos[idx_t, sim.b_pelvis] = qpos_new[:, :3]
        sole_l_w = al_p + GE.quat_apply(al_q, sole_loc_l.unsqueeze(0).expand(n_assign, 3))
        sole_r_w = ar_p + GE.quat_apply(ar_q, sole_loc_r.unsqueeze(0).expand(n_assign, 3))
        sim.geom_xpos[idx_t, sim.sole_gids_t[0]] = sole_l_w
        sim.geom_xpos[idx_t, sim.sole_gids_t[1]] = sole_r_w

        # Reset policy history buffers to initial state
        rq[idx_t] = qpos_new[:, 3:7].unsqueeze(1).expand(n_assign, H, 4)
        av[idx_t] = 0.0
        dp[idx_t] = qpos_new[:, sim.qadr_s_t].unsqueeze(1).expand(n_assign, H, 29)
        dv[idx_t] = 0.0
        ac[idx_t] = 0.0
        mode[idx_t] = 4

        # Reset OdoRoot pending flag
        pend_m = torch.zeros(B, dtype=torch.bool, device=dev)
        pend_m[idx_t] = True
        odo.reset_mask(pend_m)

        # Pin ankles & set unperturbed clean stance reference
        pin_l_p[idx_t], pin_l_q[idx_t] = al_p, al_q
        pin_r_p[idx_t], pin_r_q[idx_t] = ar_p, ar_q
        rp_new = qpos_new[:, :3].clone()
        rp_new[:, 2] = sim.clean_z
        rq_new = GE.yaw_quat_wxyz(GE.yaw_of_quat_wxyz(qpos_new[:, 3:7]))
        ref_pos[idx_t] = rp_new
        ref_quat[idx_t] = rq_new
        ref_q[idx_t] = clean_q_mj_t

        kh_p, kh_q = wfk_kp.forward(clean_q_mj_t.unsqueeze(0).expand(n_assign, 29), rp_new, rq_new, clone_out=True)
        kh_p[:, i_ank_l], kh_q[:, i_ank_l] = al_p, al_q
        kh_p[:, i_ank_r], kh_q[:, i_ank_r] = ar_p, ar_q
        kp_hold_p[idx_t] = kh_p
        kp_hold_q[idx_t] = kh_q

        # Reset settle/state counters
        state[idx_t] = ST_INIT
        has_walk[idx_t] = torch.tensor(hw_mask, dtype=torch.bool, device=dev)
        f_local[idx_t] = 0
        open_f[idx_t] = FIRST_OPEN_F
        quiet_cnt[idx_t] = 0
        v_ring[idx_t] = 1e9
        pend_fell_h[idx_t] = False
        pend_fell_l[idx_t] = False
        timers["reset_s"] += time.perf_counter() - tr0

    def flush_segments(fin_ids_np: np.ndarray, settled_arr: np.ndarray, fell_arr: np.ndarray, lost_arr: np.ndarray) -> None:
        """Transfer ONLY the finished worlds' segments to CPU and append to part_buckets."""
        if len(fin_ids_np) == 0:
            return
        tp0 = time.perf_counter()
        # Filter to worlds that actually have a one-hand non-detour segment with >= 5 rows
        keep_pos = []
        keep_env = []
        for idx_i, b in enumerate(fin_ids_np):
            if active_meta[b] is not None:
                keep_pos.append(idx_i)
                keep_env.append(b)
        if not keep_env:
            timers["pack_s"] += time.perf_counter() - tp0
            return

        ke_t = torch.tensor(keep_env, dtype=torch.long, device=dev)
        ns_t = seg_row[ke_t]
        max_r = int(ns_t.max().item())
        if max_r < K0 + 2:
            timers["pack_s"] += time.perf_counter() - tp0
            return

        S_c = S_seg[ke_t, :max_r].cpu().numpy()
        W_c = W_seg[ke_t, :max_r].cpu().numpy()
        J_c = J_seg[ke_t, :max_r].cpu().numpy()
        C_c = C_seg[ke_t, :max_r].cpu().numpy()
        ns_c = ns_t.cpu().numpy()
        fend_c = f_end_rel[ke_t].cpu().numpy()
        fcmd_c = f_cmd[ke_t].cpu().numpy()
        vend_c = (100.0 * v_ring[ke_t].max(dim=1).values).cpu().numpy()

        for m, (idx_i, b) in enumerate(zip(keep_pos, keep_env)):
            nst = int(ns_c[m])
            if nst < K0 + 2:
                continue
            meta = active_meta[b]
            item = active_items[b]
            side = meta["side"]
            st0 = active_start_np[b]
            p0 = st0[:3].astype(np.float64)
            yaw0 = float(st0[3])
            Rh = L.rot_z(yaw0)
            tw = meta["target_w"]
            rw = meta["rot_w"]
            tg_xy = (Rh.T @ np.r_[tw[:2] - p0[:2], 0.0])[:2]
            rot_h = Rh.T @ rw

            W_last = W_c[m, nst - 1]
            land = W_last[4:7].astype(np.float64) if side > 0 else W_last[7:10].astype(np.float64)
            jaw_err = 100.0 * float(np.linalg.norm(land - tw))
            j_last = J_c[m, nst - 1].astype(np.float64)
            c0, c1 = j_last[:3], j_last[3:6]
            Rw_end = np.column_stack([c0, c1, np.cross(c0, c1)])
            att_err = float(np.degrees(np.arccos(np.clip((np.trace(rw.T @ Rw_end) - 1.0) / 2.0, -1.0, 1.0))))
            step_rel_end = (nst - 1 - K0) * TICKS
            settle_s = float((step_rel_end - int(fend_c[m])) * DT) if not fell_arr[idx_i] else -1.0

            seg = dict(
                S=S_c[m, :nst].copy(),
                W=W_c[m, :nst].copy(),
                J=J_c[m, :nst].copy(),
                C=C_c[m, :nst].copy(),
                n_steps=nst,
                k0=K0,
                side=side,
                target=np.r_[tg_xy, tw[2]].astype(np.float32),
                dyaw=meta["dyaw"],
                pitch=meta["pitch"],
                roll=meta["roll"],
                rot6=np.r_[rot_h[:, 0], rot_h[:, 1]].astype(np.float32),
                pelvis_z=meta["pelvis_z"],
                start=st0.copy(),
                walked=bool(walked_np[b]),
                walk_task=int(walk_task_np[b]),
                walk_cmd=walk_cmd_np[b].copy(),
                walk_real=walk_real_np[b].copy(),
                chain=int(chain_cnt_np[b]),
                slot=int(slot_idx_np[b]),
                hands=side,
                core=meta["core"],
                homed=False,
                fell=bool(fell_arr[idx_i]),
                lost=bool(lost_arr[idx_i]),
                ok=bool(jaw_err < 2.0),
                settled_end=bool(settled_arr[idx_i]),
                jaw_err_cm=jaw_err,
                att_err_deg=att_err,
                ik_err_cm=float(active_ik_err_np[b]),
                reach_s=meta["reach_s"],
                ref_s=meta["reach_s"],
                settle_s=settle_s,
                pre_wait_s=0.5,
                v_end_cms=float(vend_c[m]),
                pert_rms_deg=item["pert_rms_deg"],
                reset=item["reset_id"],
                ref_q=active_ref_q_np[b].copy(),
                ref_pel=active_ref_pel_np[b].copy(),
                d_this=np.zeros(3, np.float32),
                d_prev=np.zeros(3, np.float32),
            )
            if meta["is_b"]:
                seg.update(
                    kind=D3.KIND[meta["kind"]],
                    pair_att=meta["pair_att"],
                    pre_back_cm=meta["pre_back_cm"],
                    d_start_cm=meta["d_start_cm"],
                    att_change_deg=meta["att_change_deg"],
                )
            part_buckets[item["part"]].append(seg)
        timers["pack_s"] += time.perf_counter() - tp0

    def run_batched_ik(plan_ids_t: torch.Tensor) -> None:
        nonlocal ik_calls, last_ik_f
        M = int(plan_ids_t.numel())
        if M == 0:
            return
        tik0 = time.perf_counter()
        ik_calls += 1
        last_ik_f = f_global

        plan_ids_np = plan_ids_t.cpu().numpy()
        pel_p = sim.qpos[plan_ids_t, :3]
        pel_q = sim.qpos[plan_ids_t, 3:7]
        pel_yaw = GE.yaw_of_quat_wxyz(pel_q)
        wl_p, wl_m = sim.xpos[plan_ids_t, sim.b_wrist_l], sim.xmat[plan_ids_t, sim.b_wrist_l]
        wr_p, wr_m = sim.xpos[plan_ids_t, sim.b_wrist_r], sim.xmat[plan_ids_t, sim.b_wrist_r]
        meas_p = torch.stack([
            wl_p + torch.einsum("bij,j->bi", wl_m, hand_off),
            wr_p + torch.einsum("bij,j->bi", wr_m, hand_off),
        ], dim=1)
        meas_r = torch.stack([wl_m, wr_m], dim=1)

        tp_wps_np, tr_wps_np, hw_np, pzs_np, ik_from_ref_np, dur_np, metas = build_subset_waypoints(
            plan_ids_np, active_items, slot_idx_np,
            pel_p.cpu().numpy(), pel_yaw.cpu().numpy(), meas_p.cpu().numpy(), meas_r.cpu().numpy(),
            pre_world, table, cfg_b, K_WP,
        )

        ik_ref_t = torch.tensor(ik_from_ref_np, dtype=torch.bool, device=dev)
        pzs_t = torch.tensor(pzs_np, dtype=torch.float32, device=dev)
        hw_t = torch.tensor(hw_np, dtype=torch.float32, device=dev)
        tp_wps_t = torch.tensor(tp_wps_np, dtype=torch.float32, device=dev)
        tr_wps_t = torch.tensor(tr_wps_np, dtype=torch.float32, device=dev)

        ik_bp = torch.where(ik_ref_t.unsqueeze(-1), ref_pos[plan_ids_t], pel_p)
        ik_bq = torch.where(ik_ref_t.unsqueeze(-1), ref_quat[plan_ids_t], pel_q)
        ik_q0 = torch.where(ik_ref_t.unsqueeze(-1), ref_q[plan_ids_t], sim.qpos[plan_ids_t][:, sim.qadr_mj_t])

        prob = gik.build_problem(ik_bp, ik_bq, ik_q0, pelvis_z_target=pzs_t, ik_from_ref=ik_ref_t)
        wp_p_sub = torch.empty((M, K_WP + 1, 3), dtype=torch.float32, device=dev)
        wp_q_sub = torch.empty((M, K_WP + 1, 4), dtype=torch.float32, device=dev)
        wp_j_sub = torch.empty((M, K_WP + 1, 29), dtype=torch.float32, device=dev)
        wp_p_sub[:, 0] = ref_pos[plan_ids_t]
        wp_q_sub[:, 0] = ref_quat[plan_ids_t]
        wp_j_sub[:, 0] = ref_q[plan_ids_t]

        for w in range(K_WP):
            it = 35 if w == K_WP - 1 else (15 if w == 0 else 8)
            sol = gik.solve(prob, tp_wps_t[:, w], tr_wps_t[:, w], hw_t, iters=it, tol=1e-7)
            wp_p_sub[:, w + 1] = sol["pos"]
            wp_q_sub[:, w + 1] = sol["quat"]
            wp_j_sub[:, w + 1] = sol["joints"]

        # Scatter waypoints & pin ankles
        wp_pos[plan_ids_t] = wp_p_sub
        wp_quat[plan_ids_t] = wp_q_sub
        wp_q[plan_ids_t] = wp_j_sub
        dur_sub = torch.tensor(dur_np, dtype=torch.float32, device=dev)
        dur_t[plan_ids_t] = dur_sub
        leg_dur_t[plan_ids_t] = dur_sub / float(K_WP)
        f_cmd[plan_ids_t] = f_global - 1
        f_end_rel[plan_ids_t] = torch.ceil(dur_sub / DT - 1e-9).to(torch.long)

        # Re-pin ankles & precompute final keypoints
        al_p = sim.xpos[plan_ids_t, sim.b_ankle_l]; al_q = sim.xquat[plan_ids_t, sim.b_ankle_l]
        ar_p = sim.xpos[plan_ids_t, sim.b_ankle_r]; ar_q = sim.xquat[plan_ids_t, sim.b_ankle_r]
        pin_l_p[plan_ids_t], pin_l_q[plan_ids_t] = al_p, al_q
        pin_r_p[plan_ids_t], pin_r_q[plan_ids_t] = ar_p, ar_q

        ke_p, ke_q = wfk_kp.forward(wp_j_sub[:, -1], wp_p_sub[:, -1], wp_q_sub[:, -1], clone_out=True)
        ke_p[:, i_ank_l], ke_q[:, i_ank_l] = al_p, al_q
        ke_p[:, i_ank_r], ke_q[:, i_ank_r] = ar_p, ar_q
        kp_end_p[plan_ids_t] = ke_p
        kp_end_q[plan_ids_t] = ke_q

        anc_pel_xy[plan_ids_t] = pel_p[:, :2]
        anc_ref_xy[plan_ids_t] = ref_pos[plan_ids_t, :2]

        # Side mask & CPU metadata
        isr = np.array([(mt is None or mt["side"] > 0) for mt in metas], dtype=bool)
        isr_t = torch.tensor(isr, dtype=torch.bool, device=dev)
        is_right_t[plan_ids_t] = isr_t

        ik_err_np = sol["hand_err"].cpu().numpy()
        rq_last_np = wp_j_sub[:, -1].cpu().numpy()
        rp_last_np = torch.cat([wp_p_sub[:, -1], wp_q_sub[:, -1]], dim=-1).cpu().numpy()

        # Copy k0=3 pre-command 10 Hz rows from 4-slot ring into S_seg/W_seg/J_seg/C_seg[0..3]!
        # Most recent 10 Hz tick was written at slot (ten_hz_k - 1) % 4 (which corresponds to f_cmd = f_global - 1!)
        for r_i, back in enumerate((3, 2, 1, 0)):
            sl = (ten_hz_k - 1 - back) % 4
            S_seg[plan_ids_t, r_i] = S_r10[plan_ids_t, sl]
            W_seg[plan_ids_t, r_i] = W_r10[plan_ids_t, sl]
            J_seg[plan_ids_t, r_i] = torch.where(isr_t.unsqueeze(-1), Jr_r10[plan_ids_t, sl], Jl_r10[plan_ids_t, sl])
            rh_w = torch.where(isr_t.unsqueeze(-1), rhr_r10[plan_ids_t, sl], rhl_r10[plan_ids_t, sl])
            C_seg[plan_ids_t, r_i, :3] = GE.quat_apply_inverse(pq_r10[plan_ids_t, sl], rh_w - W_r10[plan_ids_t, sl, :3])
            C_seg[plan_ids_t, r_i, 3] = -1.0 if back > 0 else 0.0

        st_np = W_seg[plan_ids_t, K0, :4].cpu().numpy()
        for m, b in enumerate(plan_ids_np):
            mt = metas[m]
            active_meta[b] = mt
            active_start_np[b] = st_np[m]
            active_ref_q_np[b] = rq_last_np[m]
            active_ref_pel_np[b] = rp_last_np[m]
            if mt is not None:
                active_ik_err_np[b] = 100.0 * float(ik_err_np[m, mt["si"]])

        seg_row[plan_ids_t] = K0 + 1  # next row to write is row 4
        pend_fell_h[plan_ids_t] = False
        pend_fell_l[plan_ids_t] = False
        state[plan_ids_t] = ST_REACH
        timers["ik_s"] += time.perf_counter() - tik0

    # Fill all B initial worlds!
    assign_resets(np.arange(B, dtype=np.int64))
    b_idx_f = torch.arange(B, device=dev).unsqueeze(1).expand(B, F)

    t_loop0 = time.perf_counter()
    last_log_t = t_loop0

    # ── MAIN CONTINUOUS STREAMING LOOP ──────────────────────────────────────────────────────────────────────────
    while True:
        # 1. Build 5-horizon target keypoints (pw_f, qw_f) for all B worlds
        t_fk0 = time.perf_counter()
        pw_f = kp_hold_p.unsqueeze(1).expand(B, F, N, 3).clone()
        qw_f = kp_hold_q.unsqueeze(1).expand(B, F, N, 4).clone()

        # Worlds in ST_WALK (Mode 2)
        in_walk = state == ST_WALK
        if in_walk.any():
            tt_w = (f_global - w_f0).float().unsqueeze(1) * DT + fidx_t
            kw_p, kw_q, _, _ = wref.eval_keypoints(walk_d, tt_w)
            pw_f = torch.where(in_walk.view(B, 1, 1, 1), kw_p, pw_f)
            qw_f = torch.where(in_walk.view(B, 1, 1, 1), kw_q, qw_f)

        # Worlds in ST_REACH (Mode 4): moving vs past f_end
        in_reach = state == ST_REACH
        step_rel_all = f_global - f_cmd  # 1 on first tick after f_cmd
        moving_r = in_reach & (step_rel_all <= f_end_rel + 1)
        past_r = in_reach & ~moving_r
        if past_r.any():
            pw_f = torch.where(past_r.view(B, 1, 1, 1), kp_end_p.unsqueeze(1).expand(B, F, N, 3), pw_f)
            qw_f = torch.where(past_r.view(B, 1, 1, 1), kp_end_q.unsqueeze(1).expand(B, F, N, 4), qw_f)
        if moving_r.any():
            mv_ids = torch.nonzero(moving_r, as_tuple=False).squeeze(-1)
            M_mv = int(mv_ids.numel())
            tt_f = (step_rel_all[mv_ids] - 1).float().unsqueeze(1) * DT + fidx_t.expand(M_mv, F)
            ld = leg_dur_t[mv_ids].unsqueeze(1)
            seg_i = torch.clamp((tt_f / ld).long(), 0, K_WP - 1)
            u = torch.clamp((tt_f - seg_i.float() * ld) / ld, 0.0, 1.0)
            past_h = tt_f >= dur_t[mv_ids].unsqueeze(1)
            u = torch.where(past_h, torch.ones_like(u), u)
            seg_i = torch.where(past_h, torch.full_like(seg_i, K_WP - 1), seg_i)

            s_mj = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
            ds_mj = torch.where(past_h, torch.zeros_like(u), 30.0 * u * u * (1.0 - u) ** 2 / ld)

            m_idx = mv_ids.unsqueeze(1).expand(M_mv, F)
            pa, pb = wp_pos[m_idx, seg_i], wp_pos[m_idx, seg_i + 1]
            qa, qb = wp_quat[m_idx, seg_i], wp_quat[m_idx, seg_i + 1]
            qb = torch.where((qa * qb).sum(dim=-1, keepdim=True) < 0.0, -qb, qb)
            ja, jb = wp_q[m_idx, seg_i], wp_q[m_idx, seg_i + 1]

            p_f = pa + s_mj.unsqueeze(-1) * (pb - pa)
            q_f = (1.0 - s_mj.unsqueeze(-1)) * qa + s_mj.unsqueeze(-1) * qb
            q_f = q_f / torch.linalg.norm(q_f, dim=-1, keepdim=True).clamp(min=1e-12)
            j_f = ja + s_mj.unsqueeze(-1) * (jb - ja)
            v_f = ds_mj.unsqueeze(-1) * (jb - ja)
            j_extrap = j_f + v_f * fidx_t.unsqueeze(-1)

            kp_m_p, kp_m_q = wfk_kp.forward(j_extrap, p_f, q_f, clone_out=False)
            kp_m_p[:, :, i_ank_l] = pin_l_p[mv_ids].unsqueeze(1)
            kp_m_q[:, :, i_ank_l] = pin_l_q[mv_ids].unsqueeze(1)
            kp_m_p[:, :, i_ank_r] = pin_r_p[mv_ids].unsqueeze(1)
            kp_m_q[:, :, i_ank_r] = pin_r_q[mv_ids].unsqueeze(1)
            pw_f[mv_ids] = kp_m_p
            qw_f[mv_ids] = kp_m_q
        timers["fk_s"] += time.perf_counter() - t_fk0

        # 2. OdoRoot + ScaleBFM Policy + CUDA-graphed 4-substep MuJoCo Warp step!
        ts0 = time.perf_counter()
        sole_w = sim.geom_xpos[:, sim.sole_gids_t]
        rp = odo.step(
            sim.qpos[:, :3], sim.qpos[:, 3:7], sim.qpos[:, sim.qadr_mj_t], sim.qvel[:, 3:6],
            sole_xpos_w=sole_w, pelvis_xpos_w=sim.xpos[:, sim.b_pelvis],
        )
        rq = torch.roll(rq, -1, 1); rq[:, -1] = sim.qpos[:, 3:7]
        av = torch.roll(av, -1, 1); av[:, -1] = sim.qvel[:, 3:6]
        dp = torch.roll(dp, -1, 1); dp[:, -1] = sim.qpos[:, sim.qadr_s_t]
        dv = torch.roll(dv, -1, 1); dv[:, -1] = sim.qvel[:, sim.vadr_s_t]
        tgt, act_out = bpol.forward_batch(rq, av, dp, dv, ac, pw_f, qw_f, rp, mode)
        active_m = state != ST_IDLE
        tgt = torch.where(active_m.unsqueeze(-1), tgt, bpol.w.default_dof_pos)
        ac = torch.roll(ac, -1, 1); ac[:, -1] = act_out
        sim.step_pd(tgt)

        # 3. Lightweight 50 Hz settle speed + fall/lost accumulation (ZERO CPU sync!)
        p_w = sim.qpos[:, :3]
        wr_r_p, wr_r_m = sim.xpos[:, sim.b_wrist_r], sim.xmat[:, sim.b_wrist_r]
        wr_l_p, wr_l_m = sim.xpos[:, sim.b_wrist_l], sim.xmat[:, sim.b_wrist_l]
        hr_w = wr_r_p + torch.einsum("bij,j->bi", wr_r_m, hand_off)
        hl_w = wr_l_p + torch.einsum("bij,j->bi", wr_l_m, hand_off)

        pts_now = torch.stack([p_w, hr_w, hl_w], dim=1)
        pts_ring[:, f_global % (TICKS + 1)] = pts_now
        p_old = pts_ring[:, (f_global - TICKS) % (TICKS + 1)]
        v_now = torch.where(
            f_local >= TICKS,
            torch.linalg.norm(pts_now - p_old, dim=-1).max(dim=1).values / (TICKS * DT),
            torch.full((B,), 1e9, dtype=torch.float32, device=dev),
        )
        v_ring[:, f_global % SETTLE_F] = v_now
        quiet_cnt[:] = torch.where(v_now < SETTLE_V, quiet_cnt + 1, torch.zeros_like(quiet_cnt))

        # Fall / lost checks
        fh = active_m & (p_w[:, 2] < FALL_Z)
        # Lost check during ST_REACH (and ST_POST_WALK): reference pelvis xy is pw_f[:, 0, 0, :2] (pelvis is sel index 0!)
        ref_xy_now = pw_f[:, 0, 0, :2]
        dev_xy = torch.linalg.norm((p_w[:, :2] - anc_pel_xy) - (ref_xy_now - anc_ref_xy), dim=-1)
        fl = in_reach & ~fh & ~pend_fell_h & (dev_xy > LOST_M)
        pend_fell_h |= fh
        pend_fell_l |= fl

        f_local += 1
        f_global += 1
        timers["sim_s"] += time.perf_counter() - ts0

        # 4. Every 10 Hz tick (5 steps): record rows, advance state machine, flush & auto-reset!
        if f_global % TICKS != 0:
            continue

        # Record 10 Hz row into 4-slot ring
        sl10 = ten_hz_k % 4
        q_w = sim.qpos[:, 3:7]
        yaw = GE.yaw_of_quat_wxyz(q_w)
        grav = GE.quat_apply_inverse(q_w, g_world)
        tor_w = sim.xpos[:, sim.b_torso] + torch.einsum("bij,j->bi", sim.xmat[:, sim.b_torso], torso_off)

        S_r10[:, sl10, :29] = sim.qpos[:, sim.qadr_s_t]
        S_r10[:, sl10, 29:58] = sim.qvel[:, sim.vadr_s_t]
        S_r10[:, sl10, 58:61] = grav
        S_r10[:, sl10, 61:64] = sim.qvel[:, 3:6]
        S_r10[:, sl10, 64] = p_w[:, 2]

        W_r10[:, sl10, 0:3] = p_w
        W_r10[:, sl10, 3] = yaw
        W_r10[:, sl10, 4:7] = hr_w
        W_r10[:, sl10, 7:10] = hl_w
        W_r10[:, sl10, 10:13] = tor_w

        Jr_r10[:, sl10, 0:3] = wr_r_m[:, :, 0]; Jr_r10[:, sl10, 3:6] = wr_r_m[:, :, 1]
        Jl_r10[:, sl10, 0:3] = wr_l_m[:, :, 0]; Jl_r10[:, sl10, 3:6] = wr_l_m[:, :, 1]
        rhr_r10[:, sl10] = pw_f[:, 0, i_wr_r] + GE.quat_apply(qw_f[:, 0, i_wr_r], hand_off.unsqueeze(0).expand(B, 3))
        rhl_r10[:, sl10] = pw_f[:, 0, i_wr_l] + GE.quat_apply(qw_f[:, 0, i_wr_l], hand_off.unsqueeze(0).expand(B, 3))
        pq_r10[:, sl10] = q_w
        ten_hz_k += 1

        # Append row to S_seg/W_seg/J_seg/C_seg for worlds currently in ST_REACH!
        in_reach = state == ST_REACH
        if in_reach.any():
            r_ids = torch.nonzero(in_reach, as_tuple=False).squeeze(-1)
            r_pos = torch.clamp(seg_row[r_ids], max=MAX_ROWS - 1)
            S_seg[r_ids, r_pos] = S_r10[r_ids, sl10]
            W_seg[r_ids, r_pos] = W_r10[r_ids, sl10]
            isr_r = is_right_t[r_ids].unsqueeze(-1)
            J_seg[r_ids, r_pos] = torch.where(isr_r, Jr_r10[r_ids, sl10], Jl_r10[r_ids, sl10])
            rh_w = torch.where(isr_r, rhr_r10[r_ids, sl10], rhl_r10[r_ids, sl10])
            C_seg[r_ids, r_pos, :3] = GE.quat_apply_inverse(q_w[r_ids], rh_w - p_w[r_ids])
            C_seg[r_ids, r_pos, 3] = ((f_global - 1) - f_cmd[r_ids]).float() * DT
            seg_row[r_ids] = torch.clamp(seg_row[r_ids] + 1, max=MAX_ROWS)

        to_reset_list = []

        # (A) Handle fallen / lost worlds
        dead_m = pend_fell_h | pend_fell_l
        if dead_m.any():
            dead_ids = torch.nonzero(dead_m, as_tuple=False).squeeze(-1)
            fh_d = pend_fell_h[dead_ids].cpu().numpy()
            fl_d = pend_fell_l[dead_ids].cpu().numpy()
            tot_fell += int(fh_d.sum())
            tot_lost += int(fl_d.sum())
            # Flush segments for dead worlds that were inside ST_REACH
            in_r_d = (state[dead_ids] == ST_REACH).cpu().numpy()
            dead_np = dead_ids.cpu().numpy()
            if in_r_d.any():
                flush_segments(dead_np[in_r_d], np.zeros(int(in_r_d.sum()), bool), np.ones(int(in_r_d.sum()), bool), fl_d[in_r_d])
            to_reset_list.append(dead_np)
            done_resets += len(dead_np)
            pend_fell_h[dead_ids] = False
            pend_fell_l[dead_ids] = False
            state[dead_ids] = ST_IDLE

        # (B) ST_REACH -> settled or timeout
        in_reach = state == ST_REACH
        if in_reach.any():
            step_rel_c = (f_global - 1) - f_cmd
            is_set = in_reach & (step_rel_c >= f_end_rel + SETTLE_F) & (quiet_cnt >= SETTLE_F)
            is_to = in_reach & ~is_set & ((step_rel_c >= f_end_rel + SETTLE_MAX_F) | (seg_row >= MAX_ROWS))
            fin_r = is_set | is_to
            if fin_r.any():
                fin_ids = torch.nonzero(fin_r, as_tuple=False).squeeze(-1)
                fin_np = fin_ids.cpu().numpy()
                set_np = is_set[fin_ids].cpu().numpy()
                flush_segments(fin_np, set_np, np.zeros(len(fin_np), bool), np.zeros(len(fin_np), bool))

                # Update hold reference to final waypoint of completed reach
                ref_pos[fin_ids] = wp_pos[fin_ids, -1]
                ref_quat[fin_ids] = wp_quat[fin_ids, -1]
                ref_q[fin_ids] = wp_q[fin_ids, -1]
                kp_hold_p[fin_ids] = kp_end_p[fin_ids]
                kp_hold_q[fin_ids] = kp_end_q[fin_ids]

                next_wait_plan, next_post_wait, fin_reset = [], [], []
                for idx_i, b in enumerate(fin_np):
                    chain_cnt_np[b] += 1
                    slot_idx_np[b] += 1
                    active_meta[b] = None
                    if slot_idx_np[b] >= n_slots_np[b]:
                        fin_reset.append(b)
                    elif set_np[idx_i]:
                        # Check if next slot is a skipped entry (shouldn't happen here, only on timeout)
                        next_wait_plan.append(b)
                    else:
                        # Timed out waiting to settle: skip next slot (and its paired entry if pre!)
                        it = active_items[b]
                        if it["mode_b"] and it["plan"]["slots"][slot_idx_np[b]]["kind"] == "pre":
                            slot_idx_np[b] += 2
                        else:
                            slot_idx_np[b] += 1
                        if slot_idx_np[b] >= n_slots_np[b]:
                            fin_reset.append(b)
                        else:
                            next_post_wait.append(b)

                if next_wait_plan:
                    state[torch.tensor(next_wait_plan, dtype=torch.long, device=dev)] = ST_WAIT_PLAN
                if next_post_wait:
                    pw_t = torch.tensor(next_post_wait, dtype=torch.long, device=dev)
                    state[pw_t] = ST_POST_WALK
                    open_f[pw_t] = f_global - 1
                if fin_reset:
                    fr_np = np.array(fin_reset, dtype=np.int64)
                    to_reset_list.append(fr_np)
                    done_resets += len(fr_np)
                    state[torch.tensor(fr_np, dtype=torch.long, device=dev)] = ST_IDLE

        # (C) ST_INIT -> ST_WALK (at f_local >= 35) OR ST_WAIT_PLAN (in-place settled!)
        in_init = state == ST_INIT
        if in_init.any():
            start_wk = in_init & has_walk & (f_local >= WALK_F)
            if start_wk.any():
                wk_ids = torch.nonzero(start_wk, as_tuple=False).squeeze(-1)
                wk_np = wk_ids.cpu().numpy()
                p0_s = sim.qpos[wk_ids, :3]
                y0_s = GE.yaw_of_quat_wxyz(sim.qpos[wk_ids, 3:7])
                p0_np = p0_s.cpu().numpy()
                y0_np = y0_s.cpu().numpy()
                M_w = len(wk_np)
                g_xy_np = np.empty((M_w, 2), dtype=np.float32)
                y_end_np = np.empty(M_w, dtype=np.float32)
                ft_np = np.zeros(M_w, dtype=bool)
                for m, b in enumerate(wk_np):
                    w = active_items[b]["plan"]["walk"]
                    y0b = float(y0_np[m])
                    walk_p0_np[b] = p0_np[m, :2]
                    walk_y0_np[b] = y0b
                    if w["kind"] == "task":
                        c, s = math.cos(y0b), math.sin(y0b)
                        g_xy_np[m] = p0_np[m, :2] + np.array([c * w["fwd"] - s * w["left"], s * w["fwd"] + c * w["left"]])
                        y_end_np[m] = y0b
                        ft_np[m] = False
                        walk_cmd_np[b] = [w["fwd"], w["left"], 0.0]
                        walk_task_np[b] = 1
                    else:
                        g_xy_np[m] = p0_np[m, :2] + w["d"] * np.array([math.cos(y0b + w["dir"]), math.sin(y0b + w["dir"])])
                        y_end_np[m] = y0b + w["turn"]
                        ft_np[m] = True
                        walk_cmd_np[b] = [w["d"] * math.cos(w["dir"]), w["d"] * math.sin(w["dir"]), w["turn"]]
                        walk_task_np[b] = 0
                sub_wd = wref.plan_batch(
                    p0_s[:, :2], p0_s[:, 2], y0_s,
                    torch.tensor(g_xy_np, dtype=torch.float32, device=dev),
                    torch.tensor(y_end_np, dtype=torch.float32, device=dev),
                    torch.tensor(ft_np, dtype=torch.bool, device=dev),
                )
                for k_wd, v_wd in sub_wd.items():
                    walk_d[k_wd][wk_ids] = v_wd
                w_f0[wk_ids] = f_global
                state[wk_ids] = ST_WALK
                mode[wk_ids] = 2

            ip_set = in_init & ~has_walk & (f_local >= WALK_F) & (quiet_cnt >= SETTLE_F)
            if ip_set.any():
                state[ip_set] = ST_WAIT_PLAN
            ip_to = in_init & ~has_walk & ~ip_set & (f_local >= FIRST_OPEN_F + SETTLE_MAX_F)
            if ip_to.any():
                to_ids = torch.nonzero(ip_to, as_tuple=False).squeeze(-1)
                to_np = to_ids.cpu().numpy()
                nxt_pw, to_res = [], []
                for b in to_np:
                    it = active_items[b]
                    slot_idx_np[b] += 2 if (it["mode_b"] and it["plan"]["slots"][0]["kind"] == "pre") else 1
                    if slot_idx_np[b] >= n_slots_np[b]:
                        to_res.append(b)
                    else:
                        nxt_pw.append(b)
                if nxt_pw:
                    pw_t = torch.tensor(nxt_pw, dtype=torch.long, device=dev)
                    state[pw_t] = ST_POST_WALK
                    open_f[pw_t] = f_global - 1
                if to_res:
                    tr_np = np.array(to_res, dtype=np.int64)
                    to_reset_list.append(tr_np)
                    done_resets += len(tr_np)
                    state[torch.tensor(tr_np, dtype=torch.long, device=dev)] = ST_IDLE

        # (D) ST_WALK -> ST_POST_WALK
        in_walk = state == ST_WALK
        if in_walk.any():
            wk_done = in_walk & ((f_global - w_f0) >= walk_d["total_steps"])
            if wk_done.any():
                wd_ids = torch.nonzero(wk_done, as_tuple=False).squeeze(-1)
                state[wd_ids] = ST_POST_WALK
                mode[wd_ids] = 4
                odo.reset_mask(wk_done)
                al_p = sim.xpos[wd_ids, sim.b_ankle_l]; al_q = sim.xquat[wd_ids, sim.b_ankle_l]
                ar_p = sim.xpos[wd_ids, sim.b_ankle_r]; ar_q = sim.xquat[wd_ids, sim.b_ankle_r]
                pin_l_p[wd_ids], pin_l_q[wd_ids] = al_p, al_q
                pin_r_p[wd_ids], pin_r_q[wd_ids] = ar_p, ar_q
                rp_n = sim.qpos[wd_ids, :3].clone()
                rq_n = GE.yaw_quat_wxyz(GE.yaw_of_quat_wxyz(sim.qpos[wd_ids, 3:7]))
                rj_n = sim.qpos[wd_ids][:, sim.qadr_mj_t].clone()
                ref_pos[wd_ids], ref_quat[wd_ids], ref_q[wd_ids] = rp_n, rq_n, rj_n
                kh_p, kh_q = wfk_kp.forward(rj_n, rp_n, rq_n, clone_out=True)
                kh_p[:, i_ank_l], kh_q[:, i_ank_l] = al_p, al_q
                kh_p[:, i_ank_r], kh_q[:, i_ank_r] = ar_p, ar_q
                kp_hold_p[wd_ids], kp_hold_q[wd_ids] = kh_p, kh_q
                open_f[wd_ids] = w_f0[wd_ids] + walk_d["stop_steps"][wd_ids]

        # (E) ST_POST_WALK -> ST_WAIT_PLAN or timeout skip
        in_pw = state == ST_POST_WALK
        if in_pw.any():
            pw_set = in_pw & ((f_global - 1) >= open_f + SETTLE_F) & (quiet_cnt >= SETTLE_F)
            if pw_set.any():
                ps_ids = torch.nonzero(pw_set, as_tuple=False).squeeze(-1)
                ps_np = ps_ids.cpu().numpy()
                p1_np = sim.qpos[ps_ids, :2].cpu().numpy()
                y1_np = GE.yaw_of_quat_wxyz(sim.qpos[ps_ids, 3:7]).cpu().numpy()
                for m, b in enumerate(ps_np):
                    if walked_np[b] and slot_idx_np[b] == 0:
                        c, s = math.cos(walk_y0_np[b]), math.sin(walk_y0_np[b])
                        dxy = p1_np[m] - walk_p0_np[b]
                        walk_real_np[b] = [c * dxy[0] + s * dxy[1], -s * dxy[0] + c * dxy[1], D3.wrap(float(y1_np[m]) - walk_y0_np[b])]
                state[ps_ids] = ST_WAIT_PLAN

            pw_to = in_pw & ~pw_set & ((f_global - 1) >= open_f + SETTLE_MAX_F)
            if pw_to.any():
                pt_ids = torch.nonzero(pw_to, as_tuple=False).squeeze(-1)
                pt_np = pt_ids.cpu().numpy()
                to_res, keep_pw = [], []
                for b in pt_np:
                    it = active_items[b]
                    sl_i = int(slot_idx_np[b])
                    slot_idx_np[b] += 2 if (it["mode_b"] and it["plan"]["slots"][sl_i]["kind"] == "pre") else 1
                    if slot_idx_np[b] >= n_slots_np[b]:
                        to_res.append(b)
                    else:
                        keep_pw.append(b)
                if keep_pw:
                    open_f[torch.tensor(keep_pw, dtype=torch.long, device=dev)] = f_global - 1
                if to_res:
                    tr_np = np.array(to_res, dtype=np.int64)
                    to_reset_list.append(tr_np)
                    done_resets += len(tr_np)
                    state[torch.tensor(tr_np, dtype=torch.long, device=dev)] = ST_IDLE

        # (F) Auto-reset finished/dead worlds from queue!
        if to_reset_list:
            assign_resets(np.concatenate(to_reset_list))

        # (G) Trigger Batched GPU IK when enough worlds are waiting (or max wait / draining)
        wait_m = state == ST_WAIT_PLAN
        n_wait = int(wait_m.sum().item())
        q_empty = q_ptr >= len(queue)
        n_alive = int((state != ST_IDLE).sum().item())
        if n_alive == 0 and q_empty:
            break
        need_ik = (
            (n_wait >= a.ik_batch_min)
            or (n_wait > 0 and (f_global - last_ik_f) >= a.ik_max_wait)
            or (q_empty and n_wait > 0 and n_wait == n_alive)
        )
        if need_ik:
            run_batched_ik(torch.nonzero(wait_m, as_tuple=False).squeeze(-1))

        # Progress log every ~15 s
        now = time.perf_counter()
        if now - last_log_t >= 15.0:
            last_log_t = now
            el = now - t_loop0
            n_segs = sum(len(v) for v in part_buckets.values())
            sps = (f_global * B) / max(el, 1e-6)
            print(
                f"  t={el:5.1f}s | tick={f_global:5d} ({sps:8,.0f} ctrl/s) | "
                f"resets={done_resets:6,}/{total_resets:,} (active={n_alive:4d}, wait_ik={n_wait:4d}) | "
                f"segs={n_segs:7,} | ik_calls={ik_calls:3d} ({timers['ik_s']:.1f}s) | fell={tot_fell} lost={tot_lost}",
                flush=True,
            )

    # Save 4 output parts cleanly
    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = dict(total_resets=total_resets, batch_size=B, bf16=not a.fp32, parts={})
    for part_tag, is_b, n_res, seed, id0 in parts_spec:
        segs = part_buckets[part_tag]
        p_out = a.out / part_tag / "data" / "all.npz"
        save_part_npz(segs, p_out, compress=a.compress)
        ok = [s for s in segs if not s["fell"] and s["settled_end"]]
        je_med = float(np.median([s["jaw_err_cm"] for s in ok])) if ok else float("nan")
        ae_med = float(np.median([s["att_err_deg"] for s in ok])) if ok else float("nan")
        ik_med = float(np.median([s["ik_err_cm"] for s in ok])) if ok else float("nan")
        n_rows = sum(s["n_steps"] for s in segs)
        sz_mb = p_out.stat().st_size / (1024 * 1024) if p_out.exists() else 0.0
        summary["parts"][part_tag] = dict(
            resets=n_res, segments=len(segs), kept=len(ok), rows=n_rows,
            jaw_err_med_cm=round(je_med, 3), att_err_med_deg=round(ae_med, 2), ik_err_med_cm=round(ik_med, 3),
            size_mb=round(sz_mb, 1),
        )
        print(
            f"Saved {p_out} ({sz_mb:.1f} MB): {len(segs):,} segs ({len(ok):,} kept, {n_rows:,} rows) | "
            f"jaw_err med={je_med:.2f}cm, att med={ae_med:.1f}deg, ik med={ik_med:.3f}cm",
            flush=True,
        )
    io_s = time.perf_counter() - t0
    wall_s = time.perf_counter() - t_wall0
    loop_s = time.perf_counter() - t_loop0 - io_s
    summary["timing_s"] = dict(
        total_wall_s=round(wall_s, 2),
        total_wall_min=round(wall_s / 60.0, 2),
        plan_gen_s=round(plan_gen_s, 2),
        gpu_init_s=round(init_s, 2),
        sim_s=round(timers["sim_s"], 2),
        fk_s=round(timers["fk_s"], 2),
        ik_s=round(timers["ik_s"], 2),
        pack_s=round(timers["pack_s"], 2),
        reset_s=round(timers["reset_s"], 2),
        io_s=round(io_s, 2),
        total_ticks=f_global,
        ik_calls=ik_calls,
        eff_ctrl_sps=round((f_global * B) / max(loop_s, 1e-6), 1),
        total_fell=tot_fell,
        total_lost=tot_lost,
    )
    (a.out / "gpu_collect_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\n=== DONE {total_resets:,} resets in {wall_s:.1f} s ({wall_s/60.0:.2f} min) ===\n"
        f"  ticks={f_global:,} ({(f_global*B)/max(loop_s,1e-6):,.0f} ctrl/s) | ik_calls={ik_calls}\n"
        f"  breakdown: plan={plan_gen_s:.1f}s | init={init_s:.1f}s | sim={timers['sim_s']:.1f}s | "
        f"fk={timers['fk_s']:.1f}s | ik={timers['ik_s']:.1f}s | reset={timers['reset_s']:.1f}s | pack={timers['pack_s']:.1f}s | io={io_s:.1f}s\n"
        f"  totals: fell={tot_fell} ({100*tot_fell/total_resets:.2f}%), lost={tot_lost} ({100*tot_lost/total_resets:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
