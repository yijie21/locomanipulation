"""GPU-Parallel 90,000-Reset ScaleBFM Data Collector on MuJoCo Warp (Single RTX 5090).

Reproduces `scripts/experiments/selfmodel_simplecollect_20261126/sc_collect.py` (`D2x` Dex1 recipe:
60k `data3` + 30k `data3b`, 1/3 walk-first with 50/50 `d3` turn-walk-turn & `task` straight walks,
2/3 in-place, `N(0, 0.007)` spawn noise, `OdoRoot` leg odometry, Mode 2 walk / Mode 4 pinned-ankle
reach, multi-waypoint WholeBodyIK on `walk_mars`, exact 10 Hz `k0=3` recording & 2 cm/s × 0.5 s
settle rule) inside `mujoco_warp` on 1 GPU, outputting the exact `all.npz` format expected by
`reachwm_20261030/data.py`, `sd_mid.py`, `sd_split_check.py`, and `t3b_train.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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

L = D3.L
FPS, TICKS, DT = 50, 5, 0.02
PRE_F, K0 = 15, 3
WALK_F = 35
FIRST_OPEN_F = 10
SETTLE_V = 0.02
SETTLE_F = 25
SETTLE_MAX_F = 150
FALL_Z = 0.45
LOST_M = 0.50
PERTURB_RAD = 0.007
HAND_OFF_NP = np.array([0.13, 0.0, 0.0], dtype=np.float64)
TORSO_OFF_NP = np.array([0.0, 0.0, 0.35], dtype=np.float64)


# -- Parallel CPU plan generation (exact sc_collect.py RNG streams!) -------------------------------------------
_PLAN_TABLE = None
_PLAN_CFG_B = None


def _init_plan_worker(table_path: str):
    global _PLAN_TABLE, _PLAN_CFG_B
    _PLAN_TABLE = json.loads(Path(table_path).read_text())
    _PLAN_CFG_B = D3.b_config(None)


def _gen_plan_chunk(args):
    part_tag, mode_b, seed, id0, start_i, end_i = args
    table = _PLAN_TABLE
    cfg = _PLAN_CFG_B
    out = []
    for i in range(start_i, end_i):
        rid = id0 + i
        rng = np.random.default_rng(seed + i)
        plan = D3.reset_plan_b(rng, table, True, cfg) if mode_b else D3.reset_plan(rng, table, True)
        plan = SC.walk_plan(plan, rid, np.random.default_rng([seed + i, 2]))
        noise = np.random.default_rng([seed + i, 1]).standard_normal(29).astype(np.float32) * PERTURB_RAD
        pert_rms_deg = float(np.degrees(np.sqrt(np.mean(noise.astype(np.float64) ** 2))))
        # Estimate walk duration for wave bucketing (physics-invariant sorting!)
        w = plan["walk"]
        if w is None:
            est_w = 0.0
        elif w["kind"] == "task":
            d = math.hypot(w["fwd"], w["left"])
            est_w = d / 0.25 + 0.5
        else:
            est_w = w["d"] / 0.25 + 1.5 * (abs(w["dir"]) + abs(w["turn"])) / 0.8 + 0.5
        has_detour = bool(mode_b and plan["slots"][0]["kind"] == "detour")
        # Estimate longest reach slot duration (physics-invariant sorting so slow 6-12s rel reaches group together!)
        if mode_b:
            est_slot_s = 0.6
            for sl in plan["slots"]:
                sp = float(sl["speed"])
                if sl["kind"] == "rel":
                    d_rel = max(hs["d"] for hs in sl["hands"].values())
                    est_slot_s = max(est_slot_s, d_rel / sp)
                elif sl["kind"] == "detour":
                    est_slot_s = max(est_slot_s, 3.8)
                elif sl["kind"] == "entry":
                    bk = max(hs["back"] for hs in sl["hands"].values())
                    est_slot_s = max(est_slot_s, bk / sp)
                else:
                    est_slot_s = max(est_slot_s, 2.5)
        else:
            # Estimate rough max reach distance from neutral hand (~[0.25, +-0.20, 0.85])
            est_slot_s = 0.6
            for cm in plan["cmds"]:
                for s_nm, hc in cm["hands"].items():
                    neu = np.array([0.25, -0.20 if s_nm == "right" else 0.20, 0.85])
                    est_slot_s = max(est_slot_s, float(np.linalg.norm(hc["target"] - neu)) / 0.15)
        out.append(dict(
            part=part_tag, mode_b=mode_b, reset_id=rid, plan=plan, noise=noise,
            pert_rms_deg=pert_rms_deg, est_w=est_w, est_slot_s=est_slot_s, has_detour=has_detour,
        ))
    return out


def generate_all_plans(parts_spec: list[tuple[str, bool, int, int, int]], table_path: Path, n_workers: int = 16):
    jobs = []
    chunk = 1500
    for part_tag, mode_b, n_res, seed, id0 in parts_spec:
        for s in range(0, n_res, chunk):
            jobs.append((part_tag, mode_b, seed, id0, s, min(s + chunk, n_res)))
    items_d3, items_b = [], []
    with ProcessPoolExecutor(max_workers=min(n_workers, len(jobs)), initializer=_init_plan_worker, initargs=(str(table_path),)) as ex:
        for res in ex.map(_gen_plan_chunk, jobs):
            if res and res[0]["mode_b"]:
                items_b.extend(res)
            else:
                items_d3.extend(res)
    return items_d3, items_b


def make_waves(items: list[dict], B: int, is_b: bool) -> list[list[dict]]:
    """Bucket resets into balanced waves of size <= B, sorted by duration so slow outliers group together."""
    ip = [x for x in items if x["plan"]["walk"] is None]
    wk = [x for x in items if x["plan"]["walk"] is not None]
    if is_b:
        ip.sort(key=lambda x: (x["est_slot_s"], 0 if x["has_detour"] else 1))
        wk.sort(key=lambda x: (x["est_w"] + x["est_slot_s"], 0 if x["has_detour"] else 1))
    else:
        ip.sort(key=lambda x: x["est_slot_s"])
        wk.sort(key=lambda x: x["est_w"])
    waves = []
    for group in (ip, wk):
        if not group:
            continue
        n_w = max(1, int(math.ceil(len(group) / B)))
        # Split evenly across n_w waves so there are no tiny remainder waves!
        for k in range(n_w):
            a = (k * len(group)) // n_w
            b = ((k + 1) * len(group)) // n_w
            waves.append(group[a:b])
    return waves


# -- Polyline waypoint sampling for BatchedWholeBodyIK ---------------------------------------------------------
def build_slot_waypoints_np(
    n_real: int,
    B: int,
    slot_idx: int,
    is_b: bool,
    wave: list[dict],
    alive_np: np.ndarray,
    settled_prev_np: np.ndarray,
    skip_entry_np: np.ndarray,
    pel_pos_np: np.ndarray,     # (B, 3)
    pel_yaw_np: np.ndarray,     # (B,)
    meas_p_np: np.ndarray,      # (B, 2, 3) [left, right] hand 13cm world
    meas_r_np: np.ndarray,      # (B, 2, 3, 3) [left, right] wrist rot world
    pre_world_state: dict,      # b -> {side: dict(g, R, pre)} for data3b entry pairs
    table: dict,
    cfg_b: dict,
    K_WP: int,
):
    """Build exact per-world waypoint targets (B, K_WP, 2, 3) & (B, K_WP, 2, 3, 3) for one slot."""
    tp_wps = np.broadcast_to(meas_p_np[:, None, :, :], (B, K_WP, 2, 3)).copy().astype(np.float32)
    tr_wps = np.broadcast_to(meas_r_np[:, None, :, :, :], (B, K_WP, 2, 3, 3)).copy().astype(np.float32)
    hw = np.full((B, 2), 0.3, dtype=np.float32)
    pzs = np.full((B,), -1.0, dtype=np.float32)
    ik_from_ref = np.zeros(B, dtype=bool)
    dur = np.full(B, 0.6, dtype=np.float32)
    do_cmd = np.zeros(B, dtype=bool)
    slot_meta = [None] * B

    for b in range(n_real):
        if not alive_np[b]:
            continue
        pl = wave[b]["plan"]
        if is_b:
            it = pl["slots"][slot_idx]
            kind = it["kind"]
            if not settled_prev_np[b]:
                if kind == "pre":
                    skip_entry_np[b] = True
                continue
            if kind == "entry" and skip_entry_np[b]:
                skip_entry_np[b] = False
                continue
        else:
            if not settled_prev_np[b]:
                continue
            cmd = pl["cmds"][slot_idx]
            kind = "d3"

        do_cmd[b] = True
        p = pel_pos_np[b].astype(np.float64)
        yaw = float(pel_yaw_np[b])
        Rh = L.rot_z(yaw)
        to_w = lambda th: np.r_[p[:2] + (Rh @ np.r_[th[:2], 0.0])[:2], th[2]]

        if not is_b:
            mode = cmd["mode"]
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
            mode = it["mode"]
            pz = it["pelvis_z"]
            speed = float(it["speed"])
            pair_att = int(it.get("pair_att", 0))
            if kind == "entry":
                ik_from_ref[b] = True
            hands_spec = {}
            for s, hs in it["hands"].items():
                si = 0 if s == "left" else 1
                mp, mr = meas_p_np[b, si].astype(np.float64), meas_r_np[b, si].astype(np.float64)
                hc = dict(start=None, vias=[], back=0.0, core=bool(hs.get("core", False)))
                if kind == "pre":
                    Rg = Rh @ D3.R_of(hs["att"])
                    g_w = to_w(hs["grasp"])
                    pre_w = g_w - hs["back"] * D3.palm_n(Rg, s)
                    pre_world_state[(b, s)] = dict(g=g_w, R=Rg, pre=pre_w)
                    hc.update(target_w=pre_w, rot_w=Rg, back=float(hs["back"]))
                elif kind == "entry":
                    Wst = pre_world_state[(b, s)]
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
            pzs[b] = float(pz)

        # Build polyline waypoints & duration (exact match to Motor.reach!)
        # For two-hand detours, match sc_collect line 262: min(len(vias_l), len(vias_r))
        if len(hands_spec) == 2 and kind == "detour":
            nv = min(len(hands_spec["left"]["vias"]), len(hands_spec["right"]["vias"]))
            hands_spec["left"]["vias"] = hands_spec["left"]["vias"][:nv]
            hands_spec["right"]["vias"] = hands_spec["right"]["vias"][:nv]

        # Compute total polyline duration (Motor.reach sums max(0.6, leg_len/speed) over legs!)
        sides_act = list(hands_spec.keys())
        n_legs = 1 + len(hands_spec[sides_act[0]]["vias"])
        leg_pts = {}
        for s in sides_act:
            si = 0 if s == "left" else 1
            sp = hands_spec[s]
            p_start = meas_p_np[b, si].astype(np.float64) if sp["start"] is None else np.asarray(sp["start"], float)
            leg_pts[s] = [p_start] + [np.asarray(v, float) for v in sp["vias"]] + [np.asarray(sp["target_w"], float)]

        leg_lens = [
            max(float(np.linalg.norm(leg_pts[s][lg + 1] - leg_pts[s][lg])) for s in sides_act)
            for lg in range(n_legs)
        ]
        leg_durs = [max(0.6, ll / speed) for ll in leg_lens]
        tot_dur = float(sum(leg_durs))
        dur[b] = tot_dur
        cum_t = np.r_[0.0, np.cumsum(leg_durs)]

        # Sample K_WP evenly in time along the legs (matching Motor.reach's per-leg linear pos & leg-0 rot!)
        for s in sides_act:
            si = 0 if s == "left" else 1
            hw[b, si] = 1.0
            mr = meas_r_np[b, si].astype(np.float64)
            gr = hands_spec[s]["rot_w"]
            rv = Rotation.from_matrix(mr.T @ gr).as_rotvec()
            pts_s = leg_pts[s]
            for k in range(K_WP):
                tk = ((k + 1) / K_WP) * tot_dur
                lg = int(np.clip(np.searchsorted(cum_t, tk, side="right") - 1, 0, n_legs - 1))
                ul = float(np.clip((tk - cum_t[lg]) / max(leg_durs[lg], 1e-9), 0.0, 1.0))
                tp_wps[b, k, si] = (pts_s[lg] + ul * (pts_s[lg + 1] - pts_s[lg])).astype(np.float32)
                frac_r = ul if lg == 0 else 1.0
                tr_wps[b, k, si] = (mr @ Rotation.from_rotvec(frac_r * rv).as_matrix()).astype(np.float32)

        # Save metadata for one-hand non-detour segment extraction
        if len(sides_act) == 1 and kind != "detour":
            s = sides_act[0]
            si = 0 if s == "left" else 1
            hc = hands_spec[s]
            mp = meas_p_np[b, si].astype(np.float64)
            mr = meas_r_np[b, si].astype(np.float64)
            att_chg = float(np.degrees(np.arccos(np.clip((np.trace(mr.T @ hc["rot_w"]) - 1.0) / 2.0, -1.0, 1.0))))
            slot_meta[b] = dict(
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
            )

    return tp_wps, tr_wps, hw, pzs, ik_from_ref, dur, do_cmd, slot_meta


# -- Wave Runner -----------------------------------------------------------------------------------------------
@torch.inference_mode()
def run_wave(
    wave: list[dict],
    is_b: bool,
    sim: GE.BatchedWarpSim,
    bpol: GE.BatchedScaleBFM,
    fk_sim: GK.BatchedG1FK,
    gik: GK.BatchedWholeBodyIK,
    odo: GE.BatchedOdoRoot,
    wref: GE.BatchedWalkRef,
    sel_ids: list[int],
    table: dict,
    cfg_b: dict,
    part_buckets: dict[str, list[dict]],
    timers: dict[str, float],
) -> dict[str, int]:
    B = sim.B
    n_real = len(wave)
    H, F, N = bpol.H, bpol.F, bpol.N
    i_ank_l = bpol.isel["left_ankle_roll_link"]
    i_ank_r = bpol.isel["right_ankle_roll_link"]
    i_wr_l = bpol.isel["left_wrist_yaw_link"]
    i_wr_r = bpol.isel["right_wrist_yaw_link"]
    dev = sim.dev

    hand_off = torch.tensor([0.13, 0.0, 0.0], dtype=torch.float32, device=dev)
    torso_off = torch.tensor([0.0, 0.0, 0.35], dtype=torch.float32, device=dev)
    g_world = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev).view(1, 3).expand(B, 3)
    fidx_t = torch.tensor(bpol.fidx, dtype=torch.float32, device=dev).view(1, F) * DT

    # Prepare spawn noises (pad unused slots with zeros)
    noises = np.zeros((B, 29), dtype=np.float32)
    for b in range(n_real):
        noises[b] = wave[b]["noise"]

    sim.reset_all(noises)
    odo.reset_mask(torch.ones(B, dtype=torch.bool, device=dev))
    clean_qpos_t = torch.tensor(sim.clean_qpos, dtype=torch.float32, device=dev)

    # Policy history buffers initialized to spawn state (exact Motor.reset -> pol.reset)
    rq = sim.qpos[:, 3:7].unsqueeze(1).repeat(1, H, 1).contiguous()
    av = sim.qvel[:, 3:6].unsqueeze(1).repeat(1, H, 1).contiguous()
    dp = sim.qpos[:, sim.qadr_s_t].unsqueeze(1).repeat(1, H, 1).contiguous()
    dv = sim.qvel[:, sim.vadr_s_t].unsqueeze(1).repeat(1, H, 1).contiguous()
    ac = torch.zeros(B, H, 29, dtype=torch.float32, device=dev)
    mode = torch.full((B,), 4, dtype=torch.long, device=dev)

    # Pinned ankles & unperturbed clean stance reference
    pin_l_p, pin_l_q = sim.xpos[:, sim.b_ankle_l].clone(), sim.xquat[:, sim.b_ankle_l].clone()
    pin_r_p, pin_r_q = sim.xpos[:, sim.b_ankle_r].clone(), sim.xquat[:, sim.b_ankle_r].clone()
    ref_pos = sim.qpos[:, :3].clone()
    ref_pos[:, 2] = sim.clean_z
    ref_quat = GE.yaw_quat_wxyz(GE.yaw_of_quat_wxyz(sim.qpos[:, 3:7]))
    ref_q = torch.tensor(sim.clean_q_mj, dtype=torch.float32, device=dev).unsqueeze(0).expand(B, 29).clone()

    kp_hold_p, kp_hold_q = fk_sim.keypoints(ref_pos, ref_quat, ref_q, sel_ids)
    kp_hold_p[:, i_ank_l], kp_hold_q[:, i_ank_l] = pin_l_p, pin_l_q
    kp_hold_p[:, i_ank_r], kp_hold_q[:, i_ank_r] = pin_r_p, pin_r_q

    # Live per-world state & circular 20-tick history ring for k0=3 pre-command rows & settle speed
    RING = 20
    S_ring = torch.zeros(B, RING, 65, dtype=torch.float32, device=dev)
    W_ring = torch.zeros(B, RING, 13, dtype=torch.float32, device=dev)
    Jr_ring = torch.zeros(B, RING, 6, dtype=torch.float32, device=dev)
    Jl_ring = torch.zeros(B, RING, 6, dtype=torch.float32, device=dev)
    ref_hr_ring = torch.zeros(B, RING, 3, dtype=torch.float32, device=dev)
    ref_hl_ring = torch.zeros(B, RING, 3, dtype=torch.float32, device=dev)
    pts_ring = torch.zeros(B, TICKS + 1, 3, 3, dtype=torch.float32, device=dev)
    v_ring = torch.full((B, SETTLE_F), 1e9, dtype=torch.float32, device=dev)
    quiet_cnt = torch.zeros(B, dtype=torch.long, device=dev)

    alive = torch.zeros(B, dtype=torch.bool, device=dev)
    alive[:n_real] = True
    fell_cnt = 0
    lost_cnt = 0
    total_sim_ticks = 0
    f_global = 0

    def record_tick(ref_kp_p0: torch.Tensor, ref_kp_q0: torch.Tensor):
        nonlocal f_global
        idx_r = f_global % RING
        p_w = sim.qpos[:, :3]
        q_w = sim.qpos[:, 3:7]
        yaw = GE.yaw_of_quat_wxyz(q_w)
        grav = GE.quat_apply_inverse(q_w, g_world)
        angv = sim.qvel[:, 3:6]
        qs = sim.qpos[:, sim.qadr_s_t]
        dqs = sim.qvel[:, sim.vadr_s_t]

        # S (65): q(29), dq(29), grav(3), angvel(3), pel_z(1)
        S_ring[:, idx_r, :29] = qs
        S_ring[:, idx_r, 29:58] = dqs
        S_ring[:, idx_r, 58:61] = grav
        S_ring[:, idx_r, 61:64] = angv
        S_ring[:, idx_r, 64] = p_w[:, 2]

        # Hands 13 cm & torso+0.35z
        wr_r_p, wr_r_m = sim.xpos[:, sim.b_wrist_r], sim.xmat[:, sim.b_wrist_r]
        wr_l_p, wr_l_m = sim.xpos[:, sim.b_wrist_l], sim.xmat[:, sim.b_wrist_l]
        hr_w = wr_r_p + torch.einsum("bij,j->bi", wr_r_m, hand_off)
        hl_w = wr_l_p + torch.einsum("bij,j->bi", wr_l_m, hand_off)
        tor_w = sim.xpos[:, sim.b_torso] + torch.einsum("bij,j->bi", sim.xmat[:, sim.b_torso], torso_off)

        # W (13): pel_xyz(3), pel_yaw(1), right_hand(3), left_hand(3), torso_pt(3)
        W_ring[:, idx_r, 0:3] = p_w
        W_ring[:, idx_r, 3] = yaw
        W_ring[:, idx_r, 4:7] = hr_w
        W_ring[:, idx_r, 7:10] = hl_w
        W_ring[:, idx_r, 10:13] = tor_w

        # J (6): acting wrist columns 0 & 1 (world)
        Jr_ring[:, idx_r, 0:3] = wr_r_m[:, :, 0]
        Jr_ring[:, idx_r, 3:6] = wr_r_m[:, :, 1]
        Jl_ring[:, idx_r, 0:3] = wr_l_m[:, :, 0]
        Jl_ring[:, idx_r, 3:6] = wr_l_m[:, :, 1]

        # Reference hand points (world) from current tick's reference keypoints
        ref_hr_ring[:, idx_r] = ref_kp_p0[:, i_wr_r] + GE.quat_apply(ref_kp_q0[:, i_wr_r], hand_off.unsqueeze(0).expand(B, 3))
        ref_hl_ring[:, idx_r] = ref_kp_p0[:, i_wr_l] + GE.quat_apply(ref_kp_q0[:, i_wr_l], hand_off.unsqueeze(0).expand(B, 3))

        # Settle speed over last TICKS=5 steps (0.1 s)
        pts_now = torch.stack([p_w, hr_w, hl_w], dim=1)  # (B, 3, 3)
        p_idx = f_global % (TICKS + 1)
        pts_ring[:, p_idx] = pts_now
        if f_global >= TICKS:
            p_old = pts_ring[:, (f_global - TICKS) % (TICKS + 1)]
            v_now = torch.linalg.norm(pts_now - p_old, dim=-1).max(dim=1).values / (TICKS * DT)
            v_ring[:, f_global % SETTLE_F] = v_now
            quiet_cnt[:] = torch.where(v_now < SETTLE_V, quiet_cnt + 1, torch.zeros_like(quiet_cnt))
        else:
            v_ring[:, f_global % SETTLE_F] = 1e9
            quiet_cnt.zero_()
        f_global += 1

    def step_sim(pw_f: torch.Tensor, qw_f: torch.Tensor):
        nonlocal rq, av, dp, dv, ac, total_sim_ticks
        t0 = time.perf_counter()
        sole_w = sim.geom_xpos[:, sim.sole_gids_t]
        rp = odo.step(sim.qpos[:, :3], sim.qpos[:, 3:7], sim.qpos[:, sim.qadr_mj_t], sim.qvel[:, 3:6],
                      sole_xpos_w=sole_w, pelvis_xpos_w=sim.xpos[:, sim.b_pelvis])
        rq = torch.roll(rq, -1, 1); rq[:, -1] = sim.qpos[:, 3:7]
        av = torch.roll(av, -1, 1); av[:, -1] = sim.qvel[:, 3:6]
        dp = torch.roll(dp, -1, 1); dp[:, -1] = sim.qpos[:, sim.qadr_s_t]
        dv = torch.roll(dv, -1, 1); dv[:, -1] = sim.qvel[:, sim.vadr_s_t]
        tgt, act_out = bpol.forward_batch(rq, av, dp, dv, ac, pw_f, qw_f, rp, mode)
        tgt = torch.where(alive.unsqueeze(-1), tgt, bpol.w.default_dof_pos)
        ac = torch.roll(ac, -1, 1); ac[:, -1] = act_out
        sim.step_pd(tgt)
        record_tick(pw_f[:, 0], qw_f[:, 0])
        total_sim_ticks += 1
        timers["sim_s"] += time.perf_counter() - t0

    def park_dead(newly_dead: torch.Tensor):
        """Park fallen/lost worlds upright cleanly so they never trigger contact/constraint overflows."""
        if not newly_dead.any():
            return
        idx = torch.nonzero(newly_dead, as_tuple=False).squeeze(-1)
        sim.qpos[idx] = clean_qpos_t
        sim.qvel[idx] = 0.0
        sim.qacc_ws[idx] = 0.0
        mode[idx] = 4

    # ── Phase 1: Initial 0.7 s stand (ticks 0..35) ──────────────────────────────────────────────────────────────
    has_walk_np = np.array([(b < n_real and wave[b]["plan"]["walk"] is not None) for b in range(B)], dtype=bool)
    has_walk_any = bool(has_walk_np.any())
    has_walk_t = torch.tensor(has_walk_np, dtype=torch.bool, device=dev)

    for _ in range(WALK_F + 1):  # 36 ticks (f_global becomes 36, last recorded tick is f=35)
        step_sim(kp_hold_p.unsqueeze(1).expand(B, F, N, 3), kp_hold_q.unsqueeze(1).expand(B, F, N, 4))
        fell_now = alive & (sim.qpos[:, 2] < FALL_Z)
        if fell_now.any():
            fell_cnt += int(fell_now.sum().item())
            alive = alive & ~fell_now
            park_dead(fell_now)

    # ── Phase 2: Optional Walk (for walk-first waves) OR initial settle (for in-place waves) ───────────────────
    walk_asked_np = np.zeros((B, 3), dtype=np.float32)
    walk_real_np = np.zeros((B, 3), dtype=np.float32)
    walk_task_np = np.zeros(B, dtype=np.int64)
    walked_np = has_walk_np.copy()

    if has_walk_any:
        p0_w = sim.qpos[:, :3].clone()
        y0_w = GE.yaw_of_quat_wxyz(sim.qpos[:, 3:7])
        p0_w_np = p0_w.cpu().numpy()
        y0_w_np = y0_w.cpu().numpy()

        goal_xy = p0_w[:, :2].clone()
        yaw_end = y0_w.clone()
        face_travel = torch.zeros(B, dtype=torch.bool, device=dev)
        goal_xy_np = p0_w_np[:, :2].copy()
        yaw_end_np = y0_w_np.copy()
        face_np = np.zeros(B, dtype=bool)
        for b in range(n_real):
            w = wave[b]["plan"]["walk"]
            if w is None:
                continue
            y0b = float(y0_w_np[b])
            if w["kind"] == "task":
                c, s = math.cos(y0b), math.sin(y0b)
                goal_xy_np[b] = p0_w_np[b, :2] + np.array([c * w["fwd"] - s * w["left"], s * w["fwd"] + c * w["left"]])
                yaw_end_np[b] = y0b
                face_np[b] = False
                walk_asked_np[b] = [w["fwd"], w["left"], 0.0]
                walk_task_np[b] = 1
            else:
                goal_xy_np[b] = p0_w_np[b, :2] + w["d"] * np.array([math.cos(y0b + w["dir"]), math.sin(y0b + w["dir"])])
                yaw_end_np[b] = y0b + w["turn"]
                face_np[b] = True
                walk_asked_np[b] = [w["d"] * math.cos(w["dir"]), w["d"] * math.sin(w["dir"]), w["turn"]]
                walk_task_np[b] = 0
        goal_xy = torch.tensor(goal_xy_np, dtype=torch.float32, device=dev)
        yaw_end = torch.tensor(yaw_end_np, dtype=torch.float32, device=dev)
        face_travel = torch.tensor(face_np, dtype=torch.bool, device=dev)

        wp_d = wref.plan_batch(p0_w[:, :2], p0_w[:, 2], y0_w, goal_xy, yaw_end, face_travel)
        f_walk0 = f_global
        walking = alive & has_walk_t
        mode = torch.where(walking, torch.full_like(mode, 2), mode)
        open_f = torch.where(has_walk_t, f_walk0 + wp_d["stop_steps"], torch.full((B,), FIRST_OPEN_F, dtype=torch.long, device=dev))
        settled_pre = torch.zeros(B, dtype=torch.bool, device=dev)
        done_pre = ~alive

        ws = 0
        while not done_pre.all():
            tt_f = (ws * DT) + fidx_t
            kp_w_p, kp_w_q, _, _ = wref.eval_keypoints(wp_d, tt_f.expand(B, F))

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
                kp_new_p, kp_new_q = fk_sim.keypoints(ref_pos, ref_quat, ref_q, sel_ids)
                kp_new_p[:, i_ank_l], kp_new_q[:, i_ank_l] = pin_l_p, pin_l_q
                kp_new_p[:, i_ank_r], kp_new_q[:, i_ank_r] = pin_r_p, pin_r_q
                kp_hold_p = torch.where(just_done.view(B, 1, 1), kp_new_p, kp_hold_p)
                kp_hold_q = torch.where(just_done.view(B, 1, 1), kp_new_q, kp_hold_q)

            pw_f = torch.where(walking.view(B, 1, 1, 1), kp_w_p, kp_hold_p.unsqueeze(1).expand(B, F, N, 3))
            qw_f = torch.where(walking.view(B, 1, 1, 1), kp_w_q, kp_hold_q.unsqueeze(1).expand(B, F, N, 4))
            step_sim(pw_f, qw_f)
            ws += 1

            fell_now = alive & (sim.qpos[:, 2] < FALL_Z)
            if fell_now.any():
                fell_cnt += int(fell_now.sum().item())
                alive = alive & ~fell_now
                walking = walking & ~fell_now
                done_pre = done_pre | fell_now
                park_dead(fell_now)

            # Check post-walk settle on 5-tick boundaries
            if ws % TICKS == 0:
                f_cur = f_global - 1
                can_chk = alive & ~walking & ~done_pre
                is_set = can_chk & (f_cur >= open_f + SETTLE_F) & (quiet_cnt >= SETTLE_F)
                is_to = can_chk & ~is_set & (f_cur >= open_f + SETTLE_MAX_F)
                settled_pre = settled_pre | is_set
                done_pre = done_pre | is_set | is_to
                # Stop once 99.7% of alive worlds have settled (avoid 1 lone outlier dragging wave by 100 ticks!)
                if ws > 60 and (~walking).all() and (done_pre | ~alive).float().mean().item() >= 0.997:
                    # Any remaining un-settled worlds after post-walk wait are simply marked settled if quiet else timeout
                    rem = alive & ~done_pre
                    settled_pre = settled_pre | (rem & (quiet_cnt >= SETTLE_F))
                    done_pre[:] = True

        # Measure walk_real right before Reach 0
        p1_np = sim.qpos[:, :3].cpu().numpy()
        y1_np = GE.yaw_of_quat_wxyz(sim.qpos[:, 3:7]).cpu().numpy()
        for b in range(n_real):
            if walked_np[b]:
                c, s = math.cos(float(y0_w_np[b])), math.sin(float(y0_w_np[b]))
                dp_xy = p1_np[b, :2] - p0_w_np[b, :2]
                walk_real_np[b] = [c * dp_xy[0] + s * dp_xy[1], -s * dp_xy[0] + c * dp_xy[1], D3.wrap(float(y1_np[b]) - float(y0_w_np[b]))]
    else:
        # In-place initial settle wait (open_f = 10, earliest settle = 35, max = 160)
        settled_pre = alive & (quiet_cnt >= SETTLE_F)
        done_pre = (~alive) | settled_pre
        while not done_pre.all() and (f_global - 1) < FIRST_OPEN_F + SETTLE_MAX_F:
            for _ in range(TICKS):
                step_sim(kp_hold_p.unsqueeze(1).expand(B, F, N, 3), kp_hold_q.unsqueeze(1).expand(B, F, N, 4))
                fell_now = alive & (sim.qpos[:, 2] < FALL_Z)
                if fell_now.any():
                    fell_cnt += int(fell_now.sum().item())
                    alive = alive & ~fell_now
                    done_pre = done_pre | fell_now
                    park_dead(fell_now)
            is_set = alive & ~done_pre & (quiet_cnt >= SETTLE_F)
            settled_pre = settled_pre | is_set
            done_pre = done_pre | is_set
            if (done_pre | ~alive).float().mean().item() >= 0.997:
                break

    # ── Phase 3: Reach Slots (2 for data3, 4 for data3b) ───────────────────────────────────────────────────────
    n_slots = 4 if is_b else 2
    chain_cnt = np.zeros(B, dtype=np.int64)
    skip_entry_np = np.zeros(B, dtype=bool)
    pre_world_state: dict = {}
    settled_prev_np = settled_pre.cpu().numpy()
    b_idx_f = torch.arange(B, device=dev).unsqueeze(1).expand(B, F)

    for slot_idx in range(n_slots):
        if not alive.any():
            break
        f_cmd = f_global - 1  # Last recorded tick is the command row (exact sc_collect convention!)
        K_WP = 12 if (is_b and slot_idx == 0) else 10

        # Gather live state for slot command placement
        t_ik0 = time.perf_counter()
        pel_pos_np = sim.qpos[:, :3].cpu().numpy()
        pel_yaw_np = GE.yaw_of_quat_wxyz(sim.qpos[:, 3:7]).cpu().numpy()
        wr_l_p = sim.xpos[:, sim.b_wrist_l]; wr_l_m = sim.xmat[:, sim.b_wrist_l]
        wr_r_p = sim.xpos[:, sim.b_wrist_r]; wr_r_m = sim.xmat[:, sim.b_wrist_r]
        meas_p = torch.stack([
            wr_l_p + torch.einsum("bij,j->bi", wr_l_m, hand_off),
            wr_r_p + torch.einsum("bij,j->bi", wr_r_m, hand_off),
        ], dim=1)
        meas_r = torch.stack([wr_l_m, wr_r_m], dim=1)

        tp_wps_np, tr_wps_np, hw_np, pzs_np, ik_from_ref_np, dur_np, do_cmd_np, slot_meta = build_slot_waypoints_np(
            n_real, B, slot_idx, is_b, wave, alive.cpu().numpy(), settled_prev_np, skip_entry_np,
            pel_pos_np, pel_yaw_np, meas_p.cpu().numpy(), meas_r.cpu().numpy(),
            pre_world_state, table, cfg_b, K_WP,
        )
        if not do_cmd_np.any():
            break

        # Batched GPU Multi-Waypoint WholeBodyIK!
        ik_from_ref_t = torch.tensor(ik_from_ref_np, dtype=torch.bool, device=dev)
        pzs_t = torch.tensor(pzs_np, dtype=torch.float32, device=dev)
        hw_t = torch.tensor(hw_np, dtype=torch.float32, device=dev)
        tp_wps_t = torch.tensor(tp_wps_np, dtype=torch.float32, device=dev)
        tr_wps_t = torch.tensor(tr_wps_np, dtype=torch.float32, device=dev)

        ik_bpos = torch.where(ik_from_ref_t.unsqueeze(-1), ref_pos, sim.qpos[:, :3])
        ik_bquat = torch.where(ik_from_ref_t.unsqueeze(-1), ref_quat, sim.qpos[:, 3:7])
        ik_q0 = torch.where(ik_from_ref_t.unsqueeze(-1), ref_q, sim.qpos[:, sim.qadr_mj_t])

        prob = gik.build_problem(ik_bpos, ik_bquat, ik_q0, pelvis_z_target=pzs_t, ik_from_ref=ik_from_ref_t)
        wp_pos = torch.empty((B, K_WP + 1, 3), dtype=torch.float32, device=dev)
        wp_quat = torch.empty((B, K_WP + 1, 4), dtype=torch.float32, device=dev)
        wp_q = torch.empty((B, K_WP + 1, 29), dtype=torch.float32, device=dev)
        wp_pos[:, 0], wp_quat[:, 0], wp_q[:, 0] = ref_pos, ref_quat, ref_q

        for w in range(K_WP):
            it = 35 if w == K_WP - 1 else (15 if w == 0 else 8)
            sol = gik.solve(prob, tp_wps_t[:, w], tr_wps_t[:, w], hw_t, iters=it, tol=1e-7)
            wp_pos[:, w + 1] = sol["pos"]
            wp_quat[:, w + 1] = sol["quat"]
            wp_q[:, w + 1] = sol["joints"]

        ik_errs_np = sol["hand_err"].cpu().numpy()  # (B, 2)
        ref_q_last_np = wp_q[:, -1].cpu().numpy()
        ref_pel_last_np = torch.cat([wp_pos[:, -1], wp_quat[:, -1]], dim=-1).cpu().numpy()
        torch.cuda.synchronize()
        timers["ik_s"] += time.perf_counter() - t_ik0

        # Worlds NOT commanding this slot simply hold their current ref_pos/ref_quat/ref_q!
        do_cmd_t = torch.tensor(do_cmd_np, dtype=torch.bool, device=dev)
        wp_pos = torch.where(do_cmd_t.view(B, 1, 1), wp_pos, ref_pos.unsqueeze(1).expand(B, K_WP + 1, 3))
        wp_quat = torch.where(do_cmd_t.view(B, 1, 1), wp_quat, ref_quat.unsqueeze(1).expand(B, K_WP + 1, 4))
        wp_q = torch.where(do_cmd_t.view(B, 1, 1), wp_q, ref_q.unsqueeze(1).expand(B, K_WP + 1, 29))

        # Re-pin ankles at reach start for commanding worlds (exact sc_collect repin_at=f+1)
        pin_l_p = torch.where(do_cmd_t.unsqueeze(-1), sim.xpos[:, sim.b_ankle_l], pin_l_p)
        pin_l_q = torch.where(do_cmd_t.unsqueeze(-1), sim.xquat[:, sim.b_ankle_l], pin_l_q)
        pin_r_p = torch.where(do_cmd_t.unsqueeze(-1), sim.xpos[:, sim.b_ankle_r], pin_r_p)
        pin_r_q = torch.where(do_cmd_t.unsqueeze(-1), sim.xquat[:, sim.b_ankle_r], pin_r_q)

        # Anchor for lost check
        anc_pel_xy = sim.qpos[:, :2].clone()
        anc_ref_xy = ref_pos[:, :2].clone()

        # Allocate GPU 10 Hz segment recording buffer for this slot
        dur_t = torch.tensor(dur_np, dtype=torch.float32, device=dev)
        leg_dur_t = dur_t / float(K_WP)
        f_end_rel = torch.ceil(dur_t / DT - 1e-9).to(torch.long)  # relative to f_cmd
        max_slot_steps = int(f_end_rel[do_cmd_t].max().item()) + SETTLE_MAX_F
        # Round up to multiple of TICKS
        max_slot_steps = ((max_slot_steps + TICKS - 1) // TICKS) * TICKS
        max_rows = 4 + (max_slot_steps // TICKS) + 1

        S_buf = torch.empty((B, max_rows, 65), dtype=torch.float32, device=dev)
        W_buf = torch.empty((B, max_rows, 13), dtype=torch.float32, device=dev)
        J_buf = torch.empty((B, max_rows, 6), dtype=torch.float32, device=dev)
        C_buf = torch.empty((B, max_rows, 4), dtype=torch.float32, device=dev)

        # Which side (right=True, left=False) for J and C recording (both-hand segments aren't saved, default right)
        is_right_np = np.array([(slot_meta[b] is None or slot_meta[b]["side"] > 0) for b in range(B)], dtype=bool)
        is_right_t = torch.tensor(is_right_np, dtype=torch.bool, device=dev)

        # Copy k0=3 pre-command rows (f_cmd-15, f_cmd-10, f_cmd-5, f_cmd) from circular ring!
        for r_i, back_f in enumerate((15, 10, 5, 0)):
            ri = (f_cmd - back_f) % RING
            S_buf[:, r_i] = S_ring[:, ri]
            W_buf[:, r_i] = W_ring[:, ri]
            J_buf[:, r_i] = torch.where(is_right_t.unsqueeze(-1), Jr_ring[:, ri], Jl_ring[:, ri])
            # C[:, :3] = Rp.T @ (ref_hand - p)
            pw_r = W_ring[:, ri, :3]
            # Reconstruct Rp from grav + yaw? Easier: we only need Rp.T @ (ref_hand - p); use pel_quat or stored grav!
            # Actually compute exact Rp from W_ring yaw + S_ring grav (bit-identical to data.py!)
            rh_w = torch.where(is_right_t.unsqueeze(-1), ref_hr_ring[:, ri], ref_hl_ring[:, ri])
            g_r = S_ring[:, ri, 58:61]
            g_r = g_r / torch.linalg.norm(g_r, dim=-1, keepdim=True).clamp(min=1e-12)
            th_r = torch.asin(torch.clamp(g_r[:, 0], -1.0, 1.0))
            ph_r = torch.atan2(-g_r[:, 1], -g_r[:, 2])
            yw_r = W_ring[:, ri, 3]
            cz, sz, cy, sy, cx, sx = torch.cos(yw_r), torch.sin(yw_r), torch.cos(th_r), torch.sin(th_r), torch.cos(ph_r), torch.sin(ph_r)
            dp_r = rh_w - pw_r
            c_x = (cz * cy) * dp_r[:, 0] + (sz * cy) * dp_r[:, 1] + (-sy) * dp_r[:, 2]
            c_y = (cz * sy * sx - sz * cx) * dp_r[:, 0] + (sz * sy * sx + cz * cx) * dp_r[:, 1] + (cy * sx) * dp_r[:, 2]
            c_z = (cz * sy * cx + sz * sx) * dp_r[:, 0] + (sz * sy * cx - cz * sx) * dp_r[:, 1] + (cy * cx) * dp_r[:, 2]
            C_buf[:, r_i, 0] = c_x
            C_buf[:, r_i, 1] = c_y
            C_buf[:, r_i, 2] = c_z
            C_buf[:, r_i, 3] = -1.0 if back_f > 0 else 0.0

        start_np = W_buf[:, K0, :4].cpu().numpy()  # (B, 4) [pel_x, pel_y, pel_z, pel_yaw] at f_cmd

        # Run reach + settle loop
        recording = do_cmd_t.clone()
        seg_nsteps = torch.zeros(B, dtype=torch.long, device=dev)
        seg_settled = torch.zeros(B, dtype=torch.bool, device=dev)
        seg_fell = torch.zeros(B, dtype=torch.bool, device=dev)
        seg_lost = torch.zeros(B, dtype=torch.bool, device=dev)
        seg_settle_s = torch.full((B,), -1.0, dtype=torch.float32, device=dev)
        seg_vend = torch.zeros(B, dtype=torch.float32, device=dev)

        # Precompute final constant keypoints for all B worlds ONCE (avoids fk_sim completely once reaches finish moving!)
        kp_end_p, kp_end_q = fk_sim.keypoints(wp_pos[:, -1], wp_quat[:, -1], wp_q[:, -1], sel_ids)
        kp_end_p[:, i_ank_l], kp_end_q[:, i_ank_l] = pin_l_p, pin_l_q
        kp_end_p[:, i_ank_r], kp_end_q[:, i_ank_r] = pin_r_p, pin_r_q
        kp_end_p_f = kp_end_p.unsqueeze(1).expand(B, F, N, 3)
        kp_end_q_f = kp_end_q.unsqueeze(1).expand(B, F, N, 4)
        max_move_step = int(f_end_rel[do_cmd_t].max().item()) + 1

        last_row_written = 3
        pend_fell_h = torch.zeros(B, dtype=torch.bool, device=dev)
        pend_fell_l = torch.zeros(B, dtype=torch.bool, device=dev)
        for step_rel in range(1, max_slot_steps + 1):
            t_fk0 = time.perf_counter()
            if step_rel <= max_move_step:
                # Only compute min-jerk + fk_sim while at least one world is still moving!
                tt_f = ((step_rel - 1) * DT) + fidx_t.expand(B, F)
                ld = leg_dur_t.unsqueeze(1)
                seg_i = torch.clamp((tt_f / ld).long(), 0, K_WP - 1)
                u = torch.clamp((tt_f - seg_i.float() * ld) / ld, 0.0, 1.0)
                past = tt_f >= dur_t.unsqueeze(1)
                u = torch.where(past, torch.ones_like(u), u)
                seg_i = torch.where(past, torch.full_like(seg_i, K_WP - 1), seg_i)

                s_mj = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
                ds_mj = torch.where(past, torch.zeros_like(u), 30.0 * u * u * (1.0 - u) ** 2 / ld)

                pa, pb = wp_pos[b_idx_f, seg_i], wp_pos[b_idx_f, seg_i + 1]
                qa, qb = wp_quat[b_idx_f, seg_i], wp_quat[b_idx_f, seg_i + 1]
                qb = torch.where((qa * qb).sum(dim=-1, keepdim=True) < 0.0, -qb, qb)
                ja, jb = wp_q[b_idx_f, seg_i], wp_q[b_idx_f, seg_i + 1]

                p_f = pa + s_mj.unsqueeze(-1) * (pb - pa)
                q_f = (1.0 - s_mj.unsqueeze(-1)) * qa + s_mj.unsqueeze(-1) * qb
                q_f = q_f / torch.linalg.norm(q_f, dim=-1, keepdim=True).clamp(min=1e-12)
                j_f = ja + s_mj.unsqueeze(-1) * (jb - ja)
                v_f = ds_mj.unsqueeze(-1) * (jb - ja)
                j_extrap = j_f + v_f * fidx_t.unsqueeze(-1)

                kp_p, kp_q = fk_sim.keypoints(p_f, q_f, j_extrap, sel_ids)
                kp_p[:, :, i_ank_l] = pin_l_p.unsqueeze(1)
                kp_q[:, :, i_ank_l] = pin_l_q.unsqueeze(1)
                kp_p[:, :, i_ank_r] = pin_r_p.unsqueeze(1)
                kp_q[:, :, i_ank_r] = pin_r_q.unsqueeze(1)
                ref_xy_now = p_f[:, 0, :2]
            else:
                kp_p, kp_q = kp_end_p_f, kp_end_q_f
                ref_xy_now = wp_pos[:, -1, :2]
            timers["fk_s"] += time.perf_counter() - t_fk0

            step_sim(kp_p, kp_q)

            # Accumulate fall / lost every tick without GPU->CPU sync; flush on 10Hz ticks!
            fh = alive & (sim.qpos[:, 2] < FALL_Z)
            dev_xy = torch.linalg.norm((sim.qpos[:, :2] - anc_pel_xy) - (ref_xy_now - anc_ref_xy), dim=-1)
            fl = alive & recording & ~fh & ~pend_fell_h & (dev_xy > LOST_M)
            pend_fell_h |= fh
            pend_fell_l |= fl
            if step_rel % TICKS == 0:
                newly_dead = pend_fell_h | pend_fell_l
                if newly_dead.any():
                    fell_cnt += int(pend_fell_h.sum().item())
                    lost_cnt += int(pend_fell_l.sum().item())
                    rec_dead = recording & newly_dead
                    seg_fell = seg_fell | rec_dead
                    seg_lost = seg_lost | (recording & pend_fell_l)
                    seg_nsteps = torch.where(rec_dead, torch.full_like(seg_nsteps, last_row_written + 1), seg_nsteps)
                    recording = recording & ~newly_dead
                    alive = alive & ~newly_dead
                    park_dead(newly_dead)
                    pend_fell_h.zero_()
                    pend_fell_l.zero_()

                row_idx = K0 + (step_rel // TICKS)
                last_row_written = row_idx
                ri = (f_global - 1) % RING
                S_buf[:, row_idx] = S_ring[:, ri]
                W_buf[:, row_idx] = W_ring[:, ri]
                J_buf[:, row_idx] = torch.where(is_right_t.unsqueeze(-1), Jr_ring[:, ri], Jl_ring[:, ri])
                rh_w = torch.where(is_right_t.unsqueeze(-1), ref_hr_ring[:, ri], ref_hl_ring[:, ri])
                C_buf[:, row_idx, :3] = GE.quat_apply_inverse(sim.qpos[:, 3:7], rh_w - sim.qpos[:, :3])
                C_buf[:, row_idx, 3] = float(step_rel) * DT

                is_set = recording & (step_rel >= f_end_rel + SETTLE_F) & (quiet_cnt >= SETTLE_F)
                is_to = recording & ~is_set & (step_rel >= f_end_rel + SETTLE_MAX_F)
                fin = is_set | is_to
                if fin.any():
                    seg_settled = seg_settled | is_set
                    seg_nsteps = torch.where(fin, torch.full_like(seg_nsteps, row_idx + 1), seg_nsteps)
                    seg_settle_s = torch.where(fin, (step_rel - f_end_rel).float() * DT, seg_settle_s)
                    v_max_25 = v_ring.max(dim=1).values
                    seg_vend = torch.where(fin, 100.0 * v_max_25, seg_vend)
                    recording = recording & ~fin
                if not recording.any():
                    break

        # Update reference pose to final waypoint for next slot!
        ref_pos = wp_pos[:, -1].clone()
        ref_quat = wp_quat[:, -1].clone()
        ref_q = wp_q[:, -1].clone()

        # Transfer only the used rows to CPU and pack one-hand non-detour segments!
        t_pk0 = time.perf_counter()
        n_rows_used = last_row_written + 1
        S_cpu = S_buf[:, :n_rows_used].cpu().numpy()
        W_cpu = W_buf[:, :n_rows_used].cpu().numpy()
        J_cpu = J_buf[:, :n_rows_used].cpu().numpy()
        C_cpu = C_buf[:, :n_rows_used].cpu().numpy()
        ns_cpu = seg_nsteps.cpu().numpy()
        set_cpu = seg_settled.cpu().numpy()
        fell_cpu = seg_fell.cpu().numpy()
        lost_cpu = seg_lost.cpu().numpy()
        sets_cpu = seg_settle_s.cpu().numpy()
        vend_cpu = seg_vend.cpu().numpy()

        # Next slot's settled_prev: worlds that commanded and settled cleanly, OR worlds that were skipped and stayed quiet
        next_settled = set_cpu.copy()
        for b in range(n_real):
            if not do_cmd_np[b]:
                next_settled[b] = bool(alive[b].item() and (quiet_cnt[b].item() >= SETTLE_F))
            else:
                ch = int(chain_cnt[b])
                chain_cnt[b] += 1
                meta = slot_meta[b]
                if meta is None:
                    continue
                nst = int(ns_cpu[b])
                if nst < K0 + 2:
                    continue
                side = meta["side"]
                p0 = start_np[b, :3].astype(np.float64)
                yaw0 = float(start_np[b, 3])
                Rh = L.rot_z(yaw0)
                tw = meta["target_w"]
                rw = meta["rot_w"]
                tg_xy = (Rh.T @ np.r_[tw[:2] - p0[:2], 0.0])[:2]
                rot_h = Rh.T @ rw

                # Delivered jaw pos & attitude at last row
                W_last = W_cpu[b, nst - 1]
                land = W_last[4:7].astype(np.float64) if side > 0 else W_last[7:10].astype(np.float64)
                jaw_err = 100.0 * float(np.linalg.norm(land - tw))
                j_last = J_cpu[b, nst - 1].astype(np.float64)
                c0, c1 = j_last[:3], j_last[3:6]
                Rw_end = np.column_stack([c0, c1, np.cross(c0, c1)])
                att_err = float(np.degrees(np.arccos(np.clip((np.trace(rw.T @ Rw_end) - 1.0) / 2.0, -1.0, 1.0))))

                seg = dict(
                    S=S_cpu[b, :nst],
                    W=W_cpu[b, :nst],
                    J=J_cpu[b, :nst],
                    C=C_cpu[b, :nst],
                    n_steps=nst,
                    k0=K0,
                    side=side,
                    target=np.r_[tg_xy, tw[2]].astype(np.float32),
                    dyaw=meta["dyaw"],
                    pitch=meta["pitch"],
                    roll=meta["roll"],
                    rot6=np.r_[rot_h[:, 0], rot_h[:, 1]].astype(np.float32),
                    pelvis_z=meta["pelvis_z"],
                    start=start_np[b].astype(np.float32),
                    walked=bool(walked_np[b]),
                    walk_task=int(walk_task_np[b]),
                    walk_cmd=walk_asked_np[b].copy(),
                    walk_real=walk_real_np[b].copy(),
                    chain=ch,
                    slot=slot_idx,
                    hands=side,
                    core=meta["core"],
                    homed=False,
                    fell=bool(fell_cpu[b]),
                    lost=bool(lost_cpu[b]),
                    ok=bool(jaw_err < 2.0),
                    settled_end=bool(set_cpu[b]),
                    jaw_err_cm=jaw_err,
                    att_err_deg=att_err,
                    ik_err_cm=100.0 * float(ik_errs_np[b, meta["si"]]),
                    reach_s=meta["reach_s"],
                    ref_s=meta["reach_s"],
                    settle_s=float(sets_cpu[b]),
                    pre_wait_s=0.5,
                    v_end_cms=float(vend_cpu[b]),
                    pert_rms_deg=wave[b]["pert_rms_deg"],
                    reset=wave[b]["reset_id"],
                    ref_q=ref_q_last_np[b].astype(np.float32),
                    ref_pel=ref_pel_last_np[b].astype(np.float32),
                    d_this=np.zeros(3, np.float32),
                    d_prev=np.zeros(3, np.float32),
                )
                if is_b:
                    seg.update(
                        kind=D3.KIND[meta["kind"]],
                        pair_att=meta["pair_att"],
                        pre_back_cm=meta["pre_back_cm"],
                        d_start_cm=meta["d_start_cm"],
                        att_change_deg=meta["att_change_deg"],
                    )
                part_buckets[wave[b]["part"]].append(seg)
        settled_prev_np = next_settled
        timers["pack_s"] += time.perf_counter() - t_pk0

    return dict(ticks=total_sim_ticks, fell=fell_cnt, lost=lost_cnt)


def save_part_npz(segs: list[dict], out_path: Path, compress: bool = False) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not segs:
        return
    step_keys = ("S", "W", "J", "C")
    arr = {}
    for k in step_keys:
        arr[k] = np.concatenate([s[k] for s in segs], axis=0)
    other_keys = [k for k in segs[0].keys() if k not in step_keys]
    for k in other_keys:
        v0 = segs[0][k]
        if isinstance(v0, np.ndarray):
            arr[k] = np.stack([s[k] for s in segs], axis=0)
        elif isinstance(v0, bool):
            arr[k] = np.array([s[k] for s in segs], dtype=bool)
        elif isinstance(v0, (int, np.integer)):
            arr[k] = np.array([s[k] for s in segs], dtype=np.int64)
        else:
            arr[k] = np.array([s[k] for s in segs], dtype=np.float64)
    tmp = out_path.with_name(f".{out_path.stem}.tmp.npz")
    if compress:
        np.savez_compressed(tmp, **arr)
    else:
        np.savez(tmp, **arr)
    os.replace(tmp, out_path)


def parse_parts(spec: str) -> list[tuple[str, bool, int, int, int]]:
    out = []
    for item in spec.split(","):
        b, m, n, s, i0 = item.split(":")
        out.append((f"{b}/{m}", m == "data3b", int(n), int(s), int(i0)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=10000)
    ap.add_argument(
        "--parts",
        default="b1:data3:30000:81000000:50000000,b1:data3b:15000:83000000:60000000,b2:data3:30000:81100000:50100000,b2:data3b:15000:83100000:60100000",
    )
    ap.add_argument("--fp32", action="store_true", help="Disable BF16 autocast on ScaleBFM policy")
    ap.add_argument("--compress", action="store_true", help="Use savez_compressed (slower IO)")
    ap.add_argument("--plan-workers", type=int, default=16)
    a = ap.parse_args()

    t_wall0 = time.perf_counter()
    parts_spec = parse_parts(a.parts)
    total_resets = sum(p[2] for p in parts_spec)
    table_path = REPO / "scripts/experiments/selfmodel_data3_20261125/d3_reach_table.json"
    table = json.loads(table_path.read_text())
    cfg_b = D3.b_config(None)

    print(f"=== GPU ScaleBFM Collector: {total_resets} resets, B={a.batch_size}, bf16={not a.fp32} ===", flush=True)
    t0 = time.perf_counter()
    items_d3, items_b = generate_all_plans(parts_spec, table_path, n_workers=a.plan_workers)
    plan_gen_s = time.perf_counter() - t0
    waves_d3 = make_waves(items_d3, a.batch_size, is_b=False)
    waves_b = make_waves(items_b, a.batch_size, is_b=True)
    print(f"Plans generated in {plan_gen_s:.2f}s: {len(items_d3)} data3 ({len(waves_d3)} waves), {len(items_b)} data3b ({len(waves_b)} waves)", flush=True)

    # Initialize GPU sim, policy, FK, IK, Odo, WalkRef ONCE!
    t0 = time.perf_counter()
    xml_sim = str(REPO / "outputs/selfmodel_dex1data_20261201/scene/simple_g1_dex1/scene_locomani.xml")
    xml_ik = str(REPO / "outputs/scene/walk_mars/scene_locomani.xml")
    bpol = GE.BatchedScaleBFM("cuda", use_bf16=not a.fp32)
    sim = GE.BatchedWarpSim(xml_sim, a.batch_size, bpol, "cuda")
    fk_sim = GK.BatchedG1FK(xml_sim, "cuda", skip_fixed=True)
    fk_ik = GK.BatchedG1FK(xml_ik, "cuda", skip_fixed=False)
    gik = GK.BatchedWholeBodyIK(fk_ik, tool_offset=(0.13, 0.0, 0.0))
    sel_ids = [fk_sim.name_to_local[n] for n in bpol.sel]
    odo = GE.BatchedOdoRoot(a.batch_size, fk_sim, "cuda")
    wref = GE.BatchedWalkRef(a.batch_size, fk_sim, sel_ids, sim.clean_q_mj, "cuda")
    init_s = time.perf_counter() - t0
    print(f"GPU engine ready in {init_s:.2f}s (VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB)", flush=True)

    part_buckets: dict[str, list[dict]] = {p[0]: [] for p in parts_spec}
    timers = dict(sim_s=0.0, fk_s=0.0, ik_s=0.0, pack_s=0.0)
    all_waves = [("data3", False, w) for w in waves_d3] + [("data3b", True, w) for w in waves_b]
    tot_ticks = tot_fell = tot_lost = 0

    for wi, (tag, is_b, w) in enumerate(all_waves):
        wt0 = time.perf_counter()
        n_wk = sum(1 for x in w if x["plan"]["walk"] is not None)
        st = run_wave(w, is_b, sim, bpol, fk_sim, gik, odo, wref, sel_ids, table, cfg_b, part_buckets, timers)
        wdt = time.perf_counter() - wt0
        tot_ticks += st["ticks"]; tot_fell += st["fell"]; tot_lost += st["lost"]
        ctrl_sps = (st["ticks"] * len(w)) / max(wdt, 1e-6)
        n_segs_now = sum(len(v) for v in part_buckets.values())
        print(
            f"  wave {wi+1:2d}/{len(all_waves)} [{tag:6s} n={len(w):5d} wk={n_wk:5d}] "
            f"{st['ticks']:4d} ticks in {wdt:5.1f}s ({ctrl_sps:9,.0f} eff ctrl/s) | "
            f"fell={st['fell']} lost={st['lost']} | segs={n_segs_now:,}",
            flush=True,
        )

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = dict(total_resets=total_resets, batch_size=a.batch_size, bf16=not a.fp32, parts={})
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

    summary["timing_s"] = dict(
        total_wall_s=round(wall_s, 2),
        total_wall_min=round(wall_s / 60.0, 2),
        plan_gen_s=round(plan_gen_s, 2),
        gpu_init_s=round(init_s, 2),
        sim_s=round(timers["sim_s"], 2),
        fk_s=round(timers["fk_s"], 2),
        ik_s=round(timers["ik_s"], 2),
        pack_s=round(timers["pack_s"], 2),
        io_s=round(io_s, 2),
        total_wave_ticks=tot_ticks,
        total_fell=tot_fell,
        total_lost=tot_lost,
    )
    (a.out / "gpu_collect_summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\n=== DONE {total_resets:,} resets in {wall_s:.1f} s ({wall_s/60.0:.2f} min) ===\n"
        f"  breakdown: plan={plan_gen_s:.1f}s | init={init_s:.1f}s | sim={timers['sim_s']:.1f}s | "
        f"fk={timers['fk_s']:.1f}s | ik={timers['ik_s']:.1f}s | pack={timers['pack_s']:.1f}s | io={io_s:.1f}s\n"
        f"  totals: fell={tot_fell} ({100*tot_fell/total_resets:.2f}%), lost={tot_lost} ({100*tot_lost/total_resets:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
