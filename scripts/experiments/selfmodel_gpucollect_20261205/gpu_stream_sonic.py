"""Zero-Tail-Waste Streaming GPU Collector for 90,000 SONIC v1.1 Resets on 1× RTX 5090.

Matches `scripts/experiments/selfmodel_sonicdex1data_20261201/sdx_run.sh` + `sc_collect.py`:
  - Controller: SONIC v1.1 (teleop vr3pt, vr_frame="robot", kPlanner + Encoder + Decoder)
  - Body: simple_g1_dex1, SonicSim PD gains/effort/default pose, BFM_ROOT=odo, hand_off=0.13m
  - Recipe: in-place (--no-walk), perturb=0.005 rad, delay_f=4, 2.0s reset settle (100 ticks),
    relaxed settle rule (5 cm/s, max 6 s, hold 7.5 s), 10 Hz k0=3 segments + SONIC EXTRA fields
  - 90,000 resets = 60,000 data3 + 30,000 data3b (2× D_Sx = same scale as D2x ScaleBFM).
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

REPO = Path(os.environ.get("LOCOMANI_ROOT", Path(__file__).resolve().parents[3]))
_DEFAULT_ASRUN = REPO / "outputs/selfmodel_dex1data_20261201/asrun/repo"
A_REPO = Path(os.environ.get("SX_REPO", str(_DEFAULT_ASRUN if _DEFAULT_ASRUN.exists() else REPO)))
os.environ.setdefault("SX_REPO", str(A_REPO))
os.environ.setdefault("SX_SCENE", "simple_g1_dex1")
sys.path[:0] = [
    str(Path(__file__).resolve().parent),
    str(A_REPO / "src"),
    str(A_REPO / "third_party/GR00T-WholeBodyControl"),
    str(A_REPO / "scripts/experiments/selfmodel_simplecollect_20261126"),
    str(A_REPO / "scripts/experiments/selfmodel_xfer_20261125"),
    str(A_REPO / "scripts/experiments/selfmodel_data3_20261125"),
    str(A_REPO / "scripts/experiments/locomanilab_20261117"),
]

import d3_collect as D3  # noqa: E402
from locomani import paths  # noqa: E402
from locomani.backends.scalebfm import runtime as RT  # noqa: E402
from locomani.backends.scalebfm.config import ScaleBfmBackendConfig  # noqa: E402
from locomani.backends.sonic_onnx import runtime as S  # noqa: E402
import gpu_kinematics as GK  # noqa: E402
import gpu_env as GE  # noqa: E402
import warp_fk as WFK  # noqa: E402
import gpu_sonic as GS  # noqa: E402
from gpu_collect_scalebfm import parse_parts, save_part_npz  # noqa: E402
from gpu_stream_collect import build_subset_waypoints  # noqa: E402

L = D3.L
FPS, TICKS, DT = 50, 5, 0.02
K0 = 3
RESET_SETTLE_F = 100   # 2.0 s SONIC reset settle off the episode clock
FIRST_OPEN_F = 10      # 0.2 s
DELAY_F = 4            # DELAY_F["sonic"] = 4 frames (0.08 s)
PERTURB_RAD = 0.005    # PERTURB["sonic"] = 0.005 rad
SETTLE_V = 0.05        # 5 cm/s relaxed settle rule
SETTLE_F = 25          # 0.5 s quiet window
SETTLE_MAX_F = 300     # 6.0 s max settle wait
FALL_Z = 0.45
LOST_M = 0.50
MAX_ROWS = 240         # 24.0 s at 10 Hz (covers worst slow rel/detour + 6s wait + k0)

ST_RESET_SETTLE = 0
ST_INIT = 1
ST_POST_WAIT = 2
ST_REACH = 3
ST_WAIT_PLAN = 4
ST_IDLE = 5


# -- Parallel CPU plan generation (in-place --no-walk, perturb=0.005) ----------------------------------------
_PLAN_TABLE = None
_PLAN_CFG_B = None


def _init_sonic_plan_worker(table_path: str):
    global _PLAN_TABLE, _PLAN_CFG_B
    _PLAN_TABLE = json.loads(Path(table_path).read_text())
    _PLAN_CFG_B = D3.b_config(None)


def _gen_sonic_plan_chunk(args):
    part_tag, mode_b, seed, id0, start_i, end_i = args
    table = _PLAN_TABLE
    cfg = _PLAN_CFG_B
    out = []
    for i in range(start_i, end_i):
        rid = id0 + i
        rng = np.random.default_rng(seed + i)
        # walk_ok=False matches `sc_collect.py --no-walk`!
        plan = D3.reset_plan_b(rng, table, False, cfg) if mode_b else D3.reset_plan(rng, table, False)
        noise = np.random.default_rng([seed + i, 1]).standard_normal(29).astype(np.float32) * PERTURB_RAD
        pert_rms_deg = float(np.degrees(np.sqrt(np.mean(noise.astype(np.float64) ** 2))))
        if mode_b:
            est_slot_s = 0.6
            for sl in plan["slots"]:
                sp = float(sl["speed"])
                if sl["kind"] == "rel":
                    est_slot_s = max(est_slot_s, max(hs["d"] for hs in sl["hands"].values()) / sp)
                elif sl["kind"] == "detour":
                    est_slot_s = max(est_slot_s, 3.8)
                elif sl["kind"] == "entry":
                    est_slot_s = max(est_slot_s, max(hs["back"] for hs in sl["hands"].values()) / sp)
                else:
                    est_slot_s = max(est_slot_s, 2.5)
        else:
            est_slot_s = 0.6
            for cm in plan["cmds"]:
                for s_nm, hc in cm["hands"].items():
                    neu = np.array([0.25, -0.20 if s_nm == "right" else 0.20, 0.85])
                    est_slot_s = max(est_slot_s, float(np.linalg.norm(hc["target"] - neu)) / 0.15)
        out.append(dict(
            part=part_tag, mode_b=mode_b, reset_id=rid, plan=plan, noise=noise,
            pert_rms_deg=pert_rms_deg, est_w=0.0, est_slot_s=est_slot_s,
        ))
    return out


def generate_sonic_plans(parts_spec: list[tuple[str, bool, int, int, int]], table_path: Path, n_workers: int = 16):
    jobs = []
    chunk = 1500
    for part_tag, mode_b, n_res, seed, id0 in parts_spec:
        for s in range(0, n_res, chunk):
            jobs.append((part_tag, mode_b, seed, id0, s, min(s + chunk, n_res)))
    items_d3, items_b = [], []
    with ProcessPoolExecutor(
        max_workers=min(n_workers, len(jobs)),
        initializer=_init_sonic_plan_worker,
        initargs=(str(table_path),),
    ) as ex:
        for res in ex.map(_gen_sonic_plan_chunk, jobs):
            if res and res[0]["mode_b"]:
                items_b.extend(res)
            else:
                items_d3.extend(res)
    return items_d3, items_b


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--ik-batch-min", type=int, default=2048)
    ap.add_argument("--ik-max-wait", type=int, default=120)
    ap.add_argument("--planner-chunk", type=int, default=512, help="Compiled chunk size for SonicPlannerGPU")
    ap.add_argument("--no-compile-planner", action="store_true", help="Use CUDA graph instead of torch.compile for fast smoke startup")
    ap.add_argument(
        "--parts",
        default="b1:data3:30000:142000000:140000000,b1:data3b:15000:143000000:141000000,"
                "b2:data3:30000:142100000:140100000,b2:data3b:15000:143100000:141100000",
    )
    ap.add_argument("--fp32", action="store_true", help="Run encoder, decoder, and planner in full FP32")
    ap.add_argument("--compress", action="store_true")
    ap.add_argument("--plan-workers", type=int, default=16)
    a = ap.parse_args()

    t_wall0 = time.perf_counter()
    parts_spec = parse_parts(a.parts)
    total_resets = sum(p[2] for p in parts_spec)
    table_path = A_REPO / "scripts/experiments/selfmodel_data3_20261125/d3_reach_table.json"
    table = json.loads(table_path.read_text())
    cfg_b = D3.b_config(None)

    print(
        f"=== Streaming GPU SONIC Collector: {total_resets:,} resets, B={a.batch_size}, "
        f"fp16={not a.fp32}, compiled_planner={not a.no_compile_planner} (cs={a.planner_chunk}), "
        f"ik_min={a.ik_batch_min} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    items_d3, items_b = generate_sonic_plans(parts_spec, table_path, n_workers=a.plan_workers)
    # Longest resets (4-slot data3b) first so tail at end of queue is short 2-slot data3 resets
    queue = (
        sorted(items_b, key=lambda x: -x["est_slot_s"])
        + sorted(items_d3, key=lambda x: -x["est_slot_s"])
    )
    plan_gen_s = time.perf_counter() - t0
    print(f"Plans generated in {plan_gen_s:.2f}s: {len(items_d3):,} data3 + {len(items_b):,} data3b = {len(queue):,} resets", flush=True)

    # Init GPU engines ONCE
    t0 = time.perf_counter()
    B = min(a.batch_size, len(queue))
    dev = torch.device("cuda:0")
    _xml_candidates = [
        A_REPO / "outputs/scene/simple_g1_dex1/scene_locomani.xml",
        REPO / "outputs/selfmodel_dex1data_20261201/scene/simple_g1_dex1/scene_locomani.xml",
    ]
    xml_sim = str(next((p for p in _xml_candidates if p.exists()), _xml_candidates[0]))
    xml_ik = str(REPO / "outputs/scene/walk_mars/scene_locomani.xml")

    meta_raw = json.loads(Path(RT.META).read_text())
    smeta = GS.SonicSimMeta(meta_raw, ScaleBfmBackendConfig())
    sim = GE.BatchedWarpSim(xml_sim, B, smeta, "cuda:0")
    fk_sim = GK.BatchedG1FK(xml_sim, "cuda:0", skip_fixed=True)
    fk_ik = GK.BatchedG1FK(xml_ik, "cuda:0", skip_fixed=False)
    gik = GK.BatchedWholeBodyIK(fk_ik, tool_offset=(0.13, 0.0, 0.0))
    odo = GE.BatchedOdoRoot(B, fk_sim, "cuda:0")

    vr_ids = [fk_sim.name_to_local[n] for n in S.VR_LINKS]
    vr_fk = WFK.WarpG1FK.from_batched_fk(fk_sim, vr_ids, max_M=B, device="cuda:0")
    ank_ids = [fk_sim.name_to_local["left_ankle_roll_link"], fk_sim.name_to_local["right_ankle_roll_link"]]
    ank_fk = WFK.WarpG1FK.from_batched_fk(fk_sim, ank_ids, max_M=B, device="cuda:0")

    enc_dt = torch.float32
    dec_dt = torch.float32 if a.fp32 else torch.float16
    plan_dt = None if a.fp32 else torch.float16
    encdec = GS.SonicEncDecGPU(paths.SONIC_POLICY_DIR, dev, enc_dtype=enc_dt, dec_dtype=dec_dt)
    plan_path = f"{paths.SONIC_DEPLOY}/planner/target_vel/V2/planner_sonic.onnx"
    if a.no_compile_planner:
        g_chunks = (min(B, 256), min(B, a.planner_chunk)) if B >= 256 else ()
        c_chunks = ()
    else:
        g_chunks = ()
        c_chunks = (min(B, a.planner_chunk),)
    planner = GS.SonicPlannerGPU(plan_path, dev, heavy_dtype=plan_dt, graph_chunks=g_chunks, compiled_chunks=c_chunks)
    bpol = GS.BatchedSonicPolicy(B, smeta.jn, encdec, planner, vr_fk, dev)

    # Measure clean unperturbed stance (after 2s SONIC settle) matching sc_collect.Host.__init__!
    sim.reset_all(None)
    bpol.reset_envs(torch.tensor([0], dtype=torch.long, device=dev), sim.qpos[:1, sim.qadr_s_t], sim.qpos[:1, 3:7])
    all_true = torch.ones(B, dtype=torch.bool, device=dev)
    only0 = torch.zeros(B, dtype=torch.bool, device=dev); only0[0] = True
    odo.reset_mask(all_true)
    dummy_p = torch.zeros((B, 3), dtype=torch.float32, device=dev)
    dummy_q = torch.zeros((B, 4), dtype=torch.float32, device=dev); dummy_q[:, 0] = 1.0
    dummy_j = torch.zeros((B, 29), dtype=torch.float32, device=dev)
    root_est = sim.qpos[:, :3].clone()
    for _ in range(RESET_SETTLE_F):
        tgt0 = bpol.step(only0, sim.qpos[:, sim.qadr_s_t], sim.qvel[:, sim.vadr_s_t],
                         sim.qpos[:, 3:7], sim.qvel[:, 3:6], dummy_p, dummy_q, dummy_j, root_est, all_true)
        root_est = odo.step(sim.qpos[:, :3], sim.qpos[:, 3:7], sim.qpos[:, sim.qadr_mj_t], sim.qvel[:, 3:6],
                            sole_xpos_w=sim.geom_xpos[:, sim.sole_gids_t], pelvis_xpos_w=sim.xpos[:, sim.b_pelvis])
        sim.step_pd(tgt0)
    clean_z_settled = float(sim.qpos[0, 2].item())
    clean_q_settled_t = sim.qpos[0, sim.qadr_mj_t].clone()
    # Reset profiling counters from calibration
    torch.cuda.synchronize()
    bpol.clear_gpu_timers()

    K_WP = 10
    hand_off = torch.tensor([0.13, 0.0, 0.0], dtype=torch.float32, device=dev)
    torso_off = torch.tensor([0.0, 0.0, 0.35], dtype=torch.float32, device=dev)
    g_world = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=dev).view(1, 3).expand(B, 3)
    clean_qpos_t = torch.tensor(sim.clean_qpos, dtype=torch.float32, device=dev)
    def_q_s_t = torch.tensor(sim.def_q_s, dtype=torch.float32, device=dev)
    sole_loc_l = fk_sim.sole_local_t[0]
    sole_loc_r = fk_sim.sole_local_t[1]
    foot_corners_l = sim.foot_corners_local[sim.b_ankle_l]
    foot_corners_r = sim.foot_corners_local[sim.b_ankle_r]

    # Per-world state tensors
    state = torch.full((B,), ST_IDLE, dtype=torch.long, device=dev)
    settle_rem = torch.zeros(B, dtype=torch.long, device=dev)
    f_local = torch.zeros(B, dtype=torch.long, device=dev)
    open_f = torch.zeros(B, dtype=torch.long, device=dev)
    f_cmd = torch.zeros(B, dtype=torch.long, device=dev)
    f_end_rel = torch.zeros(B, dtype=torch.long, device=dev)
    has_anchor = torch.zeros(B, dtype=torch.bool, device=dev)

    # Hold / reach reference tensors
    ref_pos = torch.zeros(B, 3, dtype=torch.float32, device=dev)
    ref_quat = torch.zeros(B, 4, dtype=torch.float32, device=dev); ref_quat[:, 0] = 1.0
    ref_q = clean_q_settled_t.unsqueeze(0).repeat(B, 1)
    wp_pos = torch.zeros(B, K_WP + 1, 3, dtype=torch.float32, device=dev)
    wp_quat = torch.zeros(B, K_WP + 1, 4, dtype=torch.float32, device=dev); wp_quat[..., 0] = 1.0
    wp_q = clean_q_settled_t.view(1, 1, 29).repeat(B, K_WP + 1, 1)
    dur_t = torch.full((B,), 0.6, dtype=torch.float32, device=dev)
    leg_dur_t = torch.full((B,), 0.6 / K_WP, dtype=torch.float32, device=dev)
    anc_pel_xy = torch.zeros(B, 2, dtype=torch.float32, device=dev)
    anc_ref_xy = torch.zeros(B, 2, dtype=torch.float32, device=dev)
    is_right_t = torch.ones(B, dtype=torch.bool, device=dev)

    # Settle & jitter rings
    pts_ring = torch.zeros(B, TICKS + 1, 3, 3, dtype=torch.float32, device=dev)
    v_ring = torch.full((B, SETTLE_F), 1e9, dtype=torch.float32, device=dev)
    hr_ring = torch.zeros(B, SETTLE_F, 3, dtype=torch.float32, device=dev)
    hl_ring = torch.zeros(B, SETTLE_F, 3, dtype=torch.float32, device=dev)
    quiet_cnt = torch.zeros(B, dtype=torch.long, device=dev)
    pend_fell_h = torch.zeros(B, dtype=torch.bool, device=dev)
    pend_fell_l = torch.zeros(B, dtype=torch.bool, device=dev)

    # 4-slot 10 Hz ring
    S_r10 = torch.zeros(B, 4, 65, dtype=torch.float32, device=dev)
    W_r10 = torch.zeros(B, 4, 13, dtype=torch.float32, device=dev)
    Jr_r10 = torch.zeros(B, 4, 6, dtype=torch.float32, device=dev)
    Jl_r10 = torch.zeros(B, 4, 6, dtype=torch.float32, device=dev)
    rhr_r10 = torch.zeros(B, 4, 3, dtype=torch.float32, device=dev)
    rhl_r10 = torch.zeros(B, 4, 3, dtype=torch.float32, device=dev)
    pq_r10 = torch.zeros(B, 4, 4, dtype=torch.float32, device=dev); pq_r10[..., 0] = 1.0

    # Active segment recording buffer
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
    active_meta: list[dict | None] = [None] * B
    active_ik_err_np = np.zeros(B, dtype=np.float64)
    active_ref_q_np = np.zeros((B, 29), dtype=np.float32)
    active_ref_pel_np = np.zeros((B, 7), dtype=np.float32)
    active_start_np = np.zeros((B, 4), dtype=np.float32)
    pre_world: dict = {}

    part_buckets: dict[str, list[dict]] = {p[0]: [] for p in parts_spec}
    timers = dict(sim_s=0.0, phys_gpu_s=0.0, ref_s=0.0, ik_s=0.0, pack_s=0.0, reset_s=0.0)
    ev_phys: list[tuple] = []
    init_s = time.perf_counter() - t0
    print(
        f"GPU SONIC streaming engine ready in {init_s:.2f}s (clean_z={clean_z_settled:.5f}, "
        f"VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB)",
        flush=True,
    )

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
        for j, b in enumerate(assign_ids):
            it = queue[q_ptr]
            q_ptr += 1
            active_items[b] = it
            active_meta[b] = None
            slot_idx_np[b] = 0
            n_slots_np[b] = 4 if it["mode_b"] else 2
            chain_cnt_np[b] = 0
            noises[j] = it["noise"]
            pre_world.pop((b, "left"), None)
            pre_world.pop((b, "right"), None)

        idx_t = torch.tensor(assign_ids, dtype=torch.long, device=dev)
        n_t = torch.tensor(noises, dtype=torch.float32, device=dev)

        # Spawn pose + exact 5 mm foot drop via ank_fk (ZERO mjw.forward!)
        qpos_new = clean_qpos_t.unsqueeze(0).repeat(n_assign, 1)
        qpos_new[:, sim.qadr_s_t] = torch.clamp(qpos_new[:, sim.qadr_s_t] + n_t, sim.lim_s_lo, sim.lim_s_hi)
        q_mj_new = qpos_new[:, sim.qadr_mj_t]
        p_ank, q_ank = ank_fk.forward(q_mj_new, qpos_new[:, :3], qpos_new[:, 3:7], clone_out=True)

        al_p, al_q = p_ank[:, 0], q_ank[:, 0]
        ar_p, ar_q = p_ank[:, 1], q_ank[:, 1]
        al_m = GK.quat_to_mat_wxyz(al_q)
        ar_m = GK.quat_to_mat_wxyz(ar_q)
        cz_l = al_p[:, 2:3] + torch.einsum("bj,mj->bm", al_m[:, 2, :], foot_corners_l)
        cz_r = ar_p[:, 2:3] + torch.einsum("bj,mj->bm", ar_m[:, 2, :], foot_corners_r)
        dz = 0.005 - torch.minimum(cz_l.min(dim=1).values, cz_r.min(dim=1).values)
        qpos_new[:, 2] += dz
        al_p[:, 2] += dz
        ar_p[:, 2] += dz

        sim.qpos[idx_t] = qpos_new
        sim.qvel[idx_t] = 0.0
        sim.ctrl[idx_t] = 0.0
        sim.qacc_ws[idx_t] = 0.0
        sim.xpos[idx_t, sim.b_pelvis] = qpos_new[:, :3]
        sole_l_w = al_p + GE.quat_apply(al_q, sole_loc_l.unsqueeze(0).expand(n_assign, 3))
        sole_r_w = ar_p + GE.quat_apply(ar_q, sole_loc_r.unsqueeze(0).expand(n_assign, 3))
        sim.geom_xpos[idx_t, sim.sole_gids_t[0]] = sole_l_w
        sim.geom_xpos[idx_t, sim.sole_gids_t[1]] = sole_r_w

        # Reset SONIC policy + kPlanner initial IDLE plan
        bpol.reset_envs(idx_t, qpos_new[:, sim.qadr_s_t], qpos_new[:, 3:7])

        # Reset OdoRoot before 2s settle
        pend_m = torch.zeros(B, dtype=torch.bool, device=dev)
        pend_m[idx_t] = True
        odo.reset_mask(pend_m)
        root_est[idx_t] = qpos_new[:, :3]

        state[idx_t] = ST_RESET_SETTLE
        settle_rem[idx_t] = RESET_SETTLE_F
        f_local[idx_t] = 0
        open_f[idx_t] = FIRST_OPEN_F
        has_anchor[idx_t] = False
        quiet_cnt[idx_t] = 0
        v_ring[idx_t] = 1e9
        pend_fell_h[idx_t] = False
        pend_fell_l[idx_t] = False
        timers["reset_s"] += time.perf_counter() - tr0

    def flush_segments(fin_ids_np: np.ndarray, settled_arr: np.ndarray, fell_arr: np.ndarray, lost_arr: np.ndarray) -> None:
        if len(fin_ids_np) == 0:
            return
        tp0 = time.perf_counter()
        keep_pos, keep_env = [], []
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
        vend_c = (100.0 * v_ring[ke_t].max(dim=1).values).cpu().numpy()
        # Jitter over last 25 steps on GPU (fast!)
        P_jit = torch.where(is_right_t[ke_t].view(-1, 1, 1), hr_ring[ke_t], hl_ring[ke_t])  # (K, 25, 3)
        diff_pp = P_jit.unsqueeze(2) - P_jit.unsqueeze(1)
        jit_pp_c = (100.0 * torch.linalg.norm(diff_pp, dim=-1).amax(dim=(1, 2))).cpu().numpy()
        jit_rms_c = (100.0 * torch.sqrt(((P_jit - P_jit.mean(dim=1, keepdim=True)) ** 2).sum(dim=-1).mean(dim=1))).cpu().numpy()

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
            is_fell = bool(fell_arr[idx_i])
            is_set = bool(settled_arr[idx_i])
            settle_s = float((step_rel_end - int(fend_c[m])) * DT) if not is_fell else -1.0
            vend_val = float(vend_c[m])
            ok_set = is_set and (not is_fell)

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
                walked=False,
                walk_task=0,
                walk_cmd=np.zeros(3, np.float32),
                walk_real=np.zeros(3, np.float32),
                chain=int(chain_cnt_np[b]),
                slot=int(slot_idx_np[b]),
                hands=side,
                core=meta["core"],
                homed=False,
                fell=is_fell,
                lost=bool(lost_arr[idx_i]),
                ok=bool(jaw_err < 2.0),
                settled_end=is_set,
                settled_2cm=bool(ok_set and vend_val < 2.0),
                jit_pp_cm=float(jit_pp_c[m]) if ok_set else float("nan"),
                jit_rms_cm=float(jit_rms_c[m]) if ok_set else float("nan"),
                jaw_err_cm=jaw_err,
                att_err_deg=att_err,
                ik_err_cm=float(active_ik_err_np[b]),
                reach_s=meta["reach_s"],
                ref_s=meta["reach_s"],
                settle_s=settle_s,
                pre_wait_s=0.5,
                v_end_cms=vend_val,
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

        wp_pos[plan_ids_t] = wp_p_sub
        wp_quat[plan_ids_t] = wp_q_sub
        wp_q[plan_ids_t] = wp_j_sub
        dur_sub = torch.tensor(dur_np, dtype=torch.float32, device=dev)
        dur_t[plan_ids_t] = dur_sub
        leg_dur_t[plan_ids_t] = dur_sub / float(K_WP)
        f_cmd[plan_ids_t] = f_global - 1
        f_end_rel[plan_ids_t] = torch.ceil(dur_sub / DT - 1e-9).to(torch.long)

        anc_pel_xy[plan_ids_t] = pel_p[:, :2]
        anc_ref_xy[plan_ids_t] = ref_pos[plan_ids_t, :2]
        has_anchor[plan_ids_t] = True

        isr = np.array([(mt is None or mt["side"] > 0) for mt in metas], dtype=bool)
        isr_t = torch.tensor(isr, dtype=torch.bool, device=dev)
        is_right_t[plan_ids_t] = isr_t

        ik_err_np = sol["hand_err"].cpu().numpy()
        rq_last_np = wp_j_sub[:, -1].cpu().numpy()
        rp_last_np = torch.cat([wp_p_sub[:, -1], wp_q_sub[:, -1]], dim=-1).cpu().numpy()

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

        seg_row[plan_ids_t] = K0 + 1
        pend_fell_h[plan_ids_t] = False
        pend_fell_l[plan_ids_t] = False
        state[plan_ids_t] = ST_REACH
        timers["ik_s"] += time.perf_counter() - tik0

    # Fill all B initial worlds! (at f_global=0 so all pol_k % 5 == 0 lockstep!)
    assign_resets(np.arange(B, dtype=np.int64))

    t_loop0 = time.perf_counter()
    last_log_t = t_loop0

    # ── MAIN CONTINUOUS STREAMING LOOP ──────────────────────────────────────────────────────────────────────────
    while True:
        # 1. Evaluate current 50 Hz reference pose (ref_p_now, ref_q_now, ref_j_now)
        t_ref0 = time.perf_counter()
        ref_p_now = ref_pos.clone()
        ref_q_now = ref_quat.clone()
        ref_j_now = ref_q.clone()

        in_reach = state == ST_REACH
        if in_reach.any():
            step_rel_all = f_global - f_cmd  # 1 on first tick after f_cmd
            moving_r = in_reach & (step_rel_all <= f_end_rel + 1)
            past_r = in_reach & ~moving_r
            if past_r.any():
                ref_p_now = torch.where(past_r.unsqueeze(-1), wp_pos[:, -1], ref_p_now)
                ref_q_now = torch.where(past_r.unsqueeze(-1), wp_quat[:, -1], ref_q_now)
                ref_j_now = torch.where(past_r.unsqueeze(-1), wp_q[:, -1], ref_j_now)
            if moving_r.any():
                mv_ids = torch.nonzero(moving_r, as_tuple=False).squeeze(-1)
                tt = (step_rel_all[mv_ids] - 1).float() * DT
                ld = leg_dur_t[mv_ids]
                seg_i = torch.clamp((tt / ld).long(), 0, K_WP - 1)
                u = torch.clamp((tt - seg_i.float() * ld) / ld, 0.0, 1.0)
                past_h = tt >= dur_t[mv_ids]
                u = torch.where(past_h, torch.ones_like(u), u)
                seg_i = torch.where(past_h, torch.full_like(seg_i, K_WP - 1), seg_i)
                s_mj = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)

                pa, pb = wp_pos[mv_ids, seg_i], wp_pos[mv_ids, seg_i + 1]
                qa, qb = wp_quat[mv_ids, seg_i], wp_quat[mv_ids, seg_i + 1]
                qb = torch.where((qa * qb).sum(dim=-1, keepdim=True) < 0.0, -qb, qb)
                ja, jb = wp_q[mv_ids, seg_i], wp_q[mv_ids, seg_i + 1]

                p_m = pa + s_mj.unsqueeze(-1) * (pb - pa)
                q_m = (1.0 - s_mj.unsqueeze(-1)) * qa + s_mj.unsqueeze(-1) * qb
                q_m = q_m / torch.linalg.norm(q_m, dim=-1, keepdim=True).clamp(min=1e-12)
                j_m = ja + s_mj.unsqueeze(-1) * (jb - ja)
                ref_p_now[mv_ids] = p_m
                ref_q_now[mv_ids] = q_m
                ref_j_now[mv_ids] = j_m
        timers["ref_s"] += time.perf_counter() - t_ref0

        # 2. SONIC Policy (VR FK + kPlanner + Encoder + Decoder) + OdoRoot + MuJoCo Warp step!
        ts0 = time.perf_counter()
        active_m = state != ST_IDLE
        in_settle = state == ST_RESET_SETTLE

        tgt = bpol.step(
            active_m,
            sim.qpos[:, sim.qadr_s_t],
            sim.qvel[:, sim.vadr_s_t],
            sim.qpos[:, 3:7],
            sim.qvel[:, 3:6],
            ref_p_now,
            ref_q_now,
            ref_j_now,
            root_est,
            in_settle,
        )
        tgt = torch.where(active_m.unsqueeze(-1), tgt, def_q_s_t)

        # OdoRoot runs after _command (exact runtime.py:465 order!)
        sole_w = sim.geom_xpos[:, sim.sole_gids_t]
        root_est = odo.step(
            sim.qpos[:, :3], sim.qpos[:, 3:7], sim.qpos[:, sim.qadr_mj_t], sim.qvel[:, 3:6],
            sole_xpos_w=sole_w, pelvis_xpos_w=sim.xpos[:, sim.b_pelvis],
        )
        eph0 = torch.cuda.Event(enable_timing=True); eph1 = torch.cuda.Event(enable_timing=True)
        eph0.record()
        sim.step_pd(tgt)
        eph1.record()
        ev_phys.append((eph0, eph1))

        # 3. 50 Hz settle speed + jitter ring + fall/lost accumulation (only for post-settle episode worlds!)
        p_w = sim.qpos[:, :3]
        wr_r_p, wr_r_m = sim.xpos[:, sim.b_wrist_r], sim.xmat[:, sim.b_wrist_r]
        wr_l_p, wr_l_m = sim.xpos[:, sim.b_wrist_l], sim.xmat[:, sim.b_wrist_l]
        hr_w = wr_r_p + torch.einsum("bij,j->bi", wr_r_m, hand_off)
        hl_w = wr_l_p + torch.einsum("bij,j->bi", wr_l_m, hand_off)

        pts_now = torch.stack([p_w, hr_w, hl_w], dim=1)
        pts_ring[:, f_global % (TICKS + 1)] = pts_now
        p_old = pts_ring[:, (f_global - TICKS) % (TICKS + 1)]
        v_now = torch.where(
            (~in_settle) & (f_local >= TICKS),
            torch.linalg.norm(pts_now - p_old, dim=-1).max(dim=1).values / (TICKS * DT),
            torch.full((B,), 1e9, dtype=torch.float32, device=dev),
        )
        r25 = f_global % SETTLE_F
        v_ring[:, r25] = v_now
        hr_ring[:, r25] = hr_w
        hl_ring[:, r25] = hl_w
        quiet_cnt[:] = torch.where(v_now < SETTLE_V, quiet_cnt + 1, torch.zeros_like(quiet_cnt))

        # Fall / lost checks (episode worlds only — during reset settle, SonicMotor.reset does not abort)
        ep_m = active_m & (~in_settle)
        fh = ep_m & (p_w[:, 2] < FALL_Z)
        dev_xy = torch.linalg.norm((p_w[:, :2] - anc_pel_xy) - (ref_p_now[:, :2] - anc_ref_xy), dim=-1)
        fl = ep_m & has_anchor & (~fh) & (~pend_fell_h) & (dev_xy > LOST_M)
        pend_fell_h |= fh
        pend_fell_l |= fl

        # Advance counters
        settle_rem = torch.where(in_settle, settle_rem - 1, settle_rem)
        f_local = torch.where(ep_m, f_local + 1, f_local)
        f_global += 1
        timers["sim_s"] += time.perf_counter() - ts0

        # 4. Every 10 Hz tick (5 steps): record rows, advance state machine, flush & auto-reset!
        if f_global % TICKS != 0:
            continue

        # Record 10 Hz row into 4-slot ring (using reference wrists computed by bpol.vr_fk!)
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
        # bpol.last_link_pos: idx 0 = left_wrist_yaw_link, idx 1 = right_wrist_yaw_link
        rhl_r10[:, sl10] = bpol.last_link_pos[:, 0] + GE.quat_apply(bpol.last_link_quat[:, 0], hand_off.unsqueeze(0).expand(B, 3))
        rhr_r10[:, sl10] = bpol.last_link_pos[:, 1] + GE.quat_apply(bpol.last_link_quat[:, 1], hand_off.unsqueeze(0).expand(B, 3))
        pq_r10[:, sl10] = q_w
        ten_hz_k += 1

        # Append row to active reach segments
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

        # (0) ST_RESET_SETTLE -> ST_INIT when 100 ticks finished!
        done_settle = (state == ST_RESET_SETTLE) & (settle_rem <= 0)
        if done_settle.any():
            ds_ids = torch.nonzero(done_settle, as_tuple=False).squeeze(-1)
            # Check if robot fell during 2s settle (rare)
            fell_settle = sim.qpos[ds_ids, 2] < FALL_Z
            if fell_settle.any():
                fs_ids = ds_ids[fell_settle]
                fs_np = fs_ids.cpu().numpy()
                tot_fell += len(fs_np)
                to_reset_list.append(fs_np)
                done_resets += len(fs_np)
                state[fs_ids] = ST_IDLE
                ds_ids = ds_ids[~fell_settle]
            if ds_ids.numel() > 0:
                ds_m = torch.zeros(B, dtype=torch.bool, device=dev)
                ds_m[ds_ids] = True
                odo.reset_mask(ds_m)
                root_est[ds_ids] = sim.qpos[ds_ids, :3]
                # Unperturbed clean stance reference at measured xy and heading (sc_collect.Host.start_frames)
                rp_new = sim.qpos[ds_ids, :3].clone()
                rp_new[:, 2] = clean_z_settled
                rq_new = GE.yaw_quat_wxyz(GE.yaw_of_quat_wxyz(sim.qpos[ds_ids, 3:7]))
                ref_pos[ds_ids] = rp_new
                ref_quat[ds_ids] = rq_new
                ref_q[ds_ids] = clean_q_settled_t
                state[ds_ids] = ST_INIT
                f_local[ds_ids] = 0
                open_f[ds_ids] = FIRST_OPEN_F
                quiet_cnt[ds_ids] = 0
                v_ring[ds_ids] = 1e9
                pend_fell_h[ds_ids] = False
                pend_fell_l[ds_ids] = False

        # (A) Handle fallen / lost episode worlds
        dead_m = pend_fell_h | pend_fell_l
        if dead_m.any():
            dead_ids = torch.nonzero(dead_m, as_tuple=False).squeeze(-1)
            fh_d = pend_fell_h[dead_ids].cpu().numpy()
            fl_d = pend_fell_l[dead_ids].cpu().numpy()
            tot_fell += int(fh_d.sum())
            tot_lost += int(fl_d.sum())
            in_r_d = (state[dead_ids] == ST_REACH).cpu().numpy()
            dead_np = dead_ids.cpu().numpy()
            if in_r_d.any():
                flush_segments(dead_np[in_r_d], np.zeros(int(in_r_d.sum()), bool), np.ones(int(in_r_d.sum()), bool), fl_d[in_r_d])
            to_reset_list.append(dead_np)
            done_resets += len(dead_np)
            pend_fell_h[dead_ids] = False
            pend_fell_l[dead_ids] = False
            state[dead_ids] = ST_IDLE

        # (B) ST_REACH -> settled or timeout (with DELAY_F=4!)
        in_reach = state == ST_REACH
        if in_reach.any():
            step_rel_c = (f_global - 1) - f_cmd
            is_set = in_reach & (step_rel_c >= f_end_rel + DELAY_F + SETTLE_F) & (quiet_cnt >= SETTLE_F)
            is_to = in_reach & ~is_set & ((step_rel_c >= f_end_rel + DELAY_F + SETTLE_MAX_F) | (seg_row >= MAX_ROWS))
            fin_r = is_set | is_to
            if fin_r.any():
                fin_ids = torch.nonzero(fin_r, as_tuple=False).squeeze(-1)
                fin_np = fin_ids.cpu().numpy()
                set_np = is_set[fin_ids].cpu().numpy()
                flush_segments(fin_np, set_np, np.zeros(len(fin_np), bool), np.zeros(len(fin_np), bool))

                ref_pos[fin_ids] = wp_pos[fin_ids, -1]
                ref_quat[fin_ids] = wp_quat[fin_ids, -1]
                ref_q[fin_ids] = wp_q[fin_ids, -1]

                next_wait_plan, next_post_wait, fin_reset = [], [], []
                for idx_i, b in enumerate(fin_np):
                    chain_cnt_np[b] += 1
                    slot_idx_np[b] += 1
                    active_meta[b] = None
                    if slot_idx_np[b] >= n_slots_np[b]:
                        fin_reset.append(b)
                    elif set_np[idx_i]:
                        next_wait_plan.append(b)
                    else:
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
                    state[pw_t] = ST_POST_WAIT
                    open_f[pw_t] = f_global - 1
                if fin_reset:
                    fr_np = np.array(fin_reset, dtype=np.int64)
                    to_reset_list.append(fr_np)
                    done_resets += len(fr_np)
                    state[torch.tensor(fr_np, dtype=torch.long, device=dev)] = ST_IDLE

        # (C) ST_INIT -> ST_WAIT_PLAN (settled) or timeout skip
        in_init = state == ST_INIT
        if in_init.any():
            ip_set = in_init & (f_local >= FIRST_OPEN_F + SETTLE_F) & (quiet_cnt >= SETTLE_F)
            if ip_set.any():
                state[ip_set] = ST_WAIT_PLAN
            ip_to = in_init & ~ip_set & (f_local >= FIRST_OPEN_F + SETTLE_MAX_F)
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
                    state[pw_t] = ST_POST_WAIT
                    open_f[pw_t] = f_global - 1
                if to_res:
                    tr_np = np.array(to_res, dtype=np.int64)
                    to_reset_list.append(tr_np)
                    done_resets += len(tr_np)
                    state[torch.tensor(tr_np, dtype=torch.long, device=dev)] = ST_IDLE

        # (D) ST_POST_WAIT -> ST_WAIT_PLAN or timeout skip
        in_pw = state == ST_POST_WAIT
        if in_pw.any():
            pw_set = in_pw & ((f_global - 1) >= open_f + SETTLE_F) & (quiet_cnt >= SETTLE_F)
            if pw_set.any():
                state[pw_set] = ST_WAIT_PLAN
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

        # (E) Auto-reset finished/dead worlds from queue (aligned to f_global % 5 == 0!)
        if to_reset_list:
            assign_resets(np.concatenate(to_reset_list))

        # (F) Trigger Batched GPU IK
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

        # Progress log every ~15 s (drain CUDA events cleanly after sync)
        now = time.perf_counter()
        if now - last_log_t >= 15.0:
            torch.cuda.synchronize()
            bpol.drain_gpu_timers()
            for es, ee in ev_phys:
                timers["phys_gpu_s"] += es.elapsed_time(ee) * 1e-3
            ev_phys.clear()
            last_log_t = now
            el = now - t_loop0
            n_segs = sum(len(v) for v in part_buckets.values())
            sps = (f_global * B) / max(el, 1e-6)
            print(
                f"  t={el:5.1f}s | tick={f_global:5d} ({sps:8,.0f} ctrl/s) | "
                f"resets={done_resets:6,}/{total_resets:,} (active={n_alive:4d}, wait_ik={n_wait:4d}) | "
                f"segs={n_segs:7,} | phys={timers['phys_gpu_s']:.1f}s plan={bpol.t_planner:.1f}s ({bpol.n_planner_calls:,}) encdec={bpol.t_encdec:.1f}s | "
                f"ik={timers['ik_s']:.1f}s ({ik_calls}) | fell={tot_fell} lost={tot_lost}",
                flush=True,
            )

    torch.cuda.synchronize()
    bpol.drain_gpu_timers()
    for es, ee in ev_phys:
        timers["phys_gpu_s"] += es.elapsed_time(ee) * 1e-3
    ev_phys.clear()

    # Save output parts
    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    summary = dict(controller="sonic", total_resets=total_resets, batch_size=B, fp16=not a.fp32, parts={})
    for part_tag, is_b, n_res, seed, id0 in parts_spec:
        segs = part_buckets[part_tag]
        p_out = a.out / part_tag / "data" / "all.npz"
        save_part_npz(segs, p_out, compress=a.compress)
        ok = [s for s in segs if not s["fell"] and s["settled_end"]]
        je_med = float(np.median([s["jaw_err_cm"] for s in ok])) if ok else float("nan")
        ae_med = float(np.median([s["att_err_deg"] for s in ok])) if ok else float("nan")
        ik_med = float(np.median([s["ik_err_cm"] for s in ok])) if ok else float("nan")
        set_pct = 100.0 * len(ok) / max(len(segs), 1)
        s2_pct = 100.0 * sum(1 for s in segs if s["settled_2cm"]) / max(len(segs), 1)
        n_rows = sum(s["n_steps"] for s in segs)
        sz_mb = p_out.stat().st_size / (1024 * 1024) if p_out.exists() else 0.0
        summary["parts"][part_tag] = dict(
            resets=n_res, segments=len(segs), kept=len(ok), rows=n_rows,
            settled_pct=round(set_pct, 2), settled_2cm_pct=round(s2_pct, 2),
            jaw_err_med_cm=round(je_med, 3), att_err_med_deg=round(ae_med, 2), ik_err_med_cm=round(ik_med, 3),
            size_mb=round(sz_mb, 1),
        )
        print(
            f"Saved {p_out} ({sz_mb:.1f} MB): {len(segs):,} segs ({len(ok):,} kept {set_pct:.1f}%, {n_rows:,} rows) | "
            f"jaw_err med={je_med:.2f}cm, att med={ae_med:.1f}deg, ik med={ik_med:.3f}cm",
            flush=True,
        )
    io_s = time.perf_counter() - t0
    wall_s = time.perf_counter() - t_wall0
    loop_s = time.perf_counter() - t_loop0 - io_s
    sim_phys_s = timers["phys_gpu_s"]
    summary["timing_s"] = dict(
        total_wall_s=round(wall_s, 2),
        total_wall_min=round(wall_s / 60.0, 2),
        loop_wall_s=round(loop_s, 2),
        loop_wall_min=round(loop_s / 60.0, 2),
        plan_gen_s=round(plan_gen_s, 2),
        gpu_init_s=round(init_s, 2),
        sim_total_s=round(timers["sim_s"], 2),
        sim_phys_gpu_s=round(sim_phys_s, 2),
        sonic_planner_gpu_s=round(bpol.t_planner, 2),
        sonic_planner_calls=int(bpol.n_planner_calls),
        sonic_encdec_gpu_s=round(bpol.t_encdec, 2),
        sonic_fk_gpu_s=round(bpol.t_fk, 2),
        ref_interp_s=round(timers["ref_s"], 2),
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
        f"\n=== DONE {total_resets:,} SONIC resets in {wall_s:.1f} s ({wall_s/60.0:.2f} min) [loop {loop_s:.1f}s = {loop_s/60.0:.2f} min] ===\n"
        f"  ticks={f_global:,} ({(f_global*B)/max(loop_s,1e-6):,.0f} ctrl/s) | planner_calls={bpol.n_planner_calls:,} | ik_calls={ik_calls}\n"
        f"  breakdown: plan_gen={plan_gen_s:.1f}s | init={init_s:.1f}s | phys_gpu={sim_phys_s:.1f}s | "
        f"kPlanner_gpu={bpol.t_planner:.1f}s | enc+dec_gpu={bpol.t_encdec:.1f}s | fk_gpu={bpol.t_fk:.1f}s | "
        f"ik={timers['ik_s']:.1f}s | reset={timers['reset_s']:.1f}s | pack={timers['pack_s']:.1f}s | io={io_s:.1f}s\n"
        f"  totals: fell={tot_fell} ({100*tot_fell/total_resets:.2f}%), lost={tot_lost} ({100*tot_lost/total_resets:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
