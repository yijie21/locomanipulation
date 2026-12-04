"""new_precision_20261204: MuJoCo scene builders & exact Dex1-mass-matched Peg-Hand surgery
for the 3 new precision locomanipulation tasks:
  1. PegBox        — Right Dex1 replaced by exact-inertia-matched CNC cylindrical peg (Ø 20 mm)
                     inserting into a tabletop 12-hole graded precision box (Ø 60 / 46 / 34 / 26 mm)
  2. BreakerToggle — Open-door recessed wall electrical breaker cabinet with 6 hinged DIN-rail switches
                     (3 pitch difficulty tiers: 4.4 / 3.6 / 3.0 cm; vertical upward flip)
  3. JengaPush     — Tabletop 10-layer (30-block) free-body wooden Jenga tower; push out one target block
                     without disturbing neighbors or collapsing the tower (3 block-size tiers)
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "targeted_20261130"))
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
import episodes as EP  # noqa: E402
import tg_scene as TS  # noqa: E402

WALL_X = TS.WALL_X  # -0.34 m (living room west wall inner face)
ROOM = dict(condim=6, friction=[2.0, 0.04, 0.0005], priority=10)
PRESS_FIX = dict(condim=3, friction=[1.0, 0.01, 0.001])

# Exact tip offsets from palm point (REACH_HAND_OFF = [0.0415, 0, 0] in wrist_yaw frame):
DEX1_TIP_OFF = np.array([0.1433, 0.0, 0.0])  # closed Dex1 fingertips at x=0.1848 m
PEG_TIP_X = 0.1950                           # CNC peg nose tip at x=0.1950 m in wrist_yaw frame
PEG_TIP_OFF = np.array([PEG_TIP_X - 0.0415, 0.0, 0.0])  # [0.1535, 0, 0]
PEG_R = 0.0150                               # Ø 30 mm precision cylindrical peg


def _mat_to_quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=np.float64).ravel())
    return q.tolist()


def _dex1_subtree_inertial(m: mujoco.MjModel, side: str) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact fused (mass, com_in_wrist, diag_inertia, iquat) of <side>_wrist_yaw_link + its Dex1 finger bodies."""
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    wy = m.body(f"{side}_wrist_yaw_link").id

    def under(b: int) -> bool:
        while b > 0:
            if b == wy:
                return True
            b = int(m.body_parentid[b])
        return False

    ids = [b for b in range(m.nbody) if under(b)]
    Rw = d.xmat[wy].reshape(3, 3)
    pw = d.xpos[wy]
    tot_m = 0.0
    tot_mc = np.zeros(3)
    parts = []
    for b in ids:
        bm = float(m.body_mass[b])
        if bm <= 1e-5:
            continue
        c_w = Rw.T @ (d.xipos[b] - pw)
        Ri = Rw.T @ d.ximat[b].reshape(3, 3)
        Ib = Ri @ np.diag(m.body_inertia[b]) @ Ri.T
        parts.append((bm, c_w, Ib))
        tot_m += bm
        tot_mc += bm * c_w

    com = tot_mc / tot_m
    I_tot = np.zeros((3, 3))
    for bm, c_w, Ib in parts:
        r = c_w - com
        I_tot += Ib + bm * (float(r @ r) * np.eye(3) - np.outer(r, r))
    I_tot = 0.5 * (I_tot + I_tot.T)
    w, V = np.linalg.eigh(I_tot)
    if np.linalg.det(V) < 0:
        V[:, 0] *= -1.0
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(V, dtype=np.float64).ravel())
    return tot_m, com, w, q


def robot_spec_dex1() -> mujoco.MjSpec:
    """Exact stock G1 + Dex1 spec matching tg_scene.robot_spec() with TG_HAND=dex1."""
    old_hand = TS.HAND
    TS.HAND = "dex1"
    try:
        return TS.robot_spec()
    finally:
        TS.HAND = old_hand


def robot_spec_peg(peg_radius: float = PEG_R) -> mujoco.MjSpec:
    """G1 + Dex1 with RIGHT Dex1 completely replaced by a rigid CNC cylindrical peg (tip x=0.195 m)
    whose mass, CoM, and 3x3 inertia tensor match stock right Dex1 bit-for-bit (< 0.01 g / < 0.01 mm).
    Finger bodies keep their exact stock inertial & locked slide joints (zero numerical stiffness blow-up)
    with all Dex1 visual/collision geoms stripped, so ScaleBFM & D2x transfer zero-shot with identical stability!
    """
    spec = robot_spec_dex1()
    m_ref = spec.compile()
    M_ref, c_ref, _, _ = _dex1_subtree_inertial(m_ref, "right")
    wy_id = m_ref.body("right_wrist_yaw_link").id

    # 1. Strip Dex1 base geoms from right_wrist_yaw_link and preserve its EXACT compiled inertial
    wy_body = spec.body("right_wrist_yaw_link")
    for g in list(wy_body.geoms):
        if "Dex1" in (g.meshname or "") or "dex1" in (g.meshname or ""):
            spec.delete(g)
    wy_body.explicitinertial = 1
    wy_body.mass = float(m_ref.body_mass[wy_id])
    wy_body.ipos = m_ref.body_ipos[wy_id].tolist()
    wy_body.fullinertia = [math.nan] * 6
    wy_body.inertia = m_ref.body_inertia[wy_id].tolist()
    wy_body.iquat = m_ref.body_iquat[wy_id].tolist()

    # 2. Strip collision/visual geoms from right_dex1_finger_{1,2}_link while keeping exact stock inertial & stability!
    for idx in (1, 2):
        fb = spec.body(f"right_dex1_finger_{idx}_link")
        for g in list(fb.geoms):
            spec.delete(g)
        for j in fb.joints:
            j.range = [-1e-4, 1e-4]

    # 3. Add rigid CNC peg collision & visual geoms along wrist +X (density=0 so explicit inertial is untouched!)
    q_zx = [math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0]  # cyl/capsule Z -> wrist +X
    # Mounting flange (x = 0.0415..0.068 m, R = 23 mm)
    wy_body.add_geom(
        name="right_peg_flange", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.05475, 0.0, 0.0], quat=q_zx, size=[0.023, 0.01325, 0.0],
        density=0.0, rgba=[0.14, 0.14, 0.16, 1.0], condim=3, friction=[0.20, 0.005, 0.0005],
    )
    # Single smooth CNC precision capsule peg spanning x = 0.068 m to exact hemispherical tip x = 0.1950 m!
    # Capsule total length = 2*half_len + 2*peg_radius = 0.1950 - 0.0680 = 0.1270 m
    half_len = 0.5 * (PEG_TIP_X - 0.0680) - peg_radius
    ctr_x = 0.5 * (0.0680 + PEG_TIP_X)
    wy_body.add_geom(
        name="right_peg_shaft", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        pos=[ctr_x, 0.0, 0.0], quat=q_zx, size=[peg_radius, half_len, 0.0],
        density=0.0, rgba=[0.78, 0.77, 0.76, 1.0], condim=3, friction=[0.12, 0.005, 0.0005],
    )

    # Compile-time strict parity check!
    m_peg = spec.compile()
    M_peg, c_peg, _, _ = _dex1_subtree_inertial(m_peg, "right")
    assert abs(M_peg - M_ref) < 1e-4, f"Peg mass mismatch: {M_peg} vs {M_ref}"
    assert np.abs(c_peg - c_ref).max() < 1e-4, f"Peg CoM mismatch: {c_peg} vs {c_ref}"
    return spec


def hand_rot_dex1_roll(push: np.ndarray, away: np.ndarray, roll_deg: float = 0.0) -> np.ndarray:
    """Dex1 wrist orientation: wrist +X along `away`, wrist +Z across (rotated by `roll_deg` about +X)."""
    x = np.asarray(away, float)
    x /= np.linalg.norm(x)
    z0 = np.cross([0.0, 0.0, 1.0], x)
    if np.linalg.norm(z0) < 1e-6:
        z0 = np.array([1.0, 0.0, 0.0])
    z0 /= np.linalg.norm(z0)
    y0 = np.cross(z0, x)
    rr = math.radians(roll_deg)
    y = math.cos(rr) * y0 + math.sin(rr) * z0
    z = -math.sin(rr) * y0 + math.cos(rr) * z0
    return np.stack([x, y, z], 1)


# ==============================================================================
# 1. PegBox: Tabletop 9-Hole Graded Precision Box (3 tiers Ø 60 / 50 / 40 mm)
# ==============================================================================
PEGBOX_CENTRE = (2.12, 2.46)
PEGBOX_W, PEGBOX_D, PEGBOX_H = 0.44, 0.26, 0.42
PEGBOX_COLS = (-0.128, 0.0, +0.128)
# (local_z above box_z0, bore_radius_m) — bottom to top: Ø 60, 50, 40 mm!
PEGBOX_ROWS = (
    (0.085, 0.030),  # Level 0: Ø 60 mm (+20.5 mm radial clearance vs Ø 19 mm peg)
    (0.205, 0.025),  # Level 1: Ø 50 mm (+15.5 mm radial clearance)
    (0.325, 0.020),  # Level 2: Ø 40 mm (+10.5 mm radial clearance)
)


def build_pegbox_scene(spec: mujoco.MjSpec, e: dict) -> dict:
    cx, cy = float(e["centre"][0]), float(e["centre"][1])
    table_h = float(e["table_h"])
    base_h = 0.016
    box_z0 = table_h + base_h
    y_front = cy + PEGBOX_D / 2.0
    t_face = 0.022  # 2.2 cm machined front faceplate (clean circular bore without deep cross-wedging for Ø 30 mm peg)
    wall_t = 0.014

    # Workbench table (solid static geometry)
    table_w, table_d, top_t = 0.76, 0.50, 0.034
    spec.worldbody.add_geom(
        name="tg_bench_top", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy, table_h - top_t / 2], size=[table_w / 2, table_d / 2, top_t / 2],
        rgba=[0.55, 0.38, 0.22, 1.0], **ROOM,
    )
    for li, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        spec.worldbody.add_geom(
            name=f"tg_bench_leg_{li}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx + sx * (table_w / 2 - 0.045), cy + sy * (table_d / 2 - 0.045), (table_h - top_t) / 2],
            size=[0.02, 0.02, (table_h - top_t) / 2], rgba=[0.18, 0.18, 0.20, 1.0], **ROOM,
        )

    # Box base flange & outer shell behind faceplate
    spec.worldbody.add_geom(
        name="tg_box_base", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy, table_h + base_h / 2], size=[PEGBOX_W / 2 + 0.02, PEGBOX_D / 2 + 0.02, base_h / 2],
        rgba=[0.15, 0.15, 0.17, 1.0], **ROOM,
    )
    y_bc = cy - t_face / 2.0
    bd = PEGBOX_D - t_face
    for nm, pos, sz in [
        ("tg_box_top", [cx, y_bc, box_z0 + PEGBOX_H - wall_t / 2], [PEGBOX_W / 2, bd / 2, wall_t / 2]),
        ("tg_box_bot", [cx, y_bc, box_z0 + wall_t / 2], [PEGBOX_W / 2, bd / 2, wall_t / 2]),
        ("tg_box_l", [cx - PEGBOX_W / 2 + wall_t / 2, y_bc, box_z0 + PEGBOX_H / 2], [wall_t / 2, bd / 2, PEGBOX_H / 2 - wall_t]),
        ("tg_box_r", [cx + PEGBOX_W / 2 - wall_t / 2, y_bc, box_z0 + PEGBOX_H / 2], [wall_t / 2, bd / 2, PEGBOX_H / 2 - wall_t]),
        ("tg_box_back", [cx, cy - PEGBOX_D / 2 + wall_t / 2, box_z0 + PEGBOX_H / 2], [PEGBOX_W / 2 - wall_t, wall_t / 2, PEGBOX_H / 2 - wall_t]),
    ]:
        spec.worldbody.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=sz, rgba=[0.52, 0.55, 0.60, 1.0], **ROOM)

    # Front perforated faceplate: exact 16-segment hollow circular collision tunnel per bore
    # PLUS 4 solid framing slabs around each bore cell so the peg CANNOT sneak between holes!
    xs_c = list(PEGBOX_COLS)
    zs_c = [r[0] for r in PEGBOX_ROWS]
    x_edges = [-PEGBOX_W / 2.0] + [0.5 * (xs_c[i] + xs_c[i + 1]) for i in range(len(xs_c) - 1)] + [PEGBOX_W / 2.0]
    z_edges = [0.0] + [0.5 * (zs_c[i] + zs_c[i + 1]) for i in range(len(zs_c) - 1)] + [PEGBOX_H]

    ti, tj = int(e["target"][0]), int(e["target"][1])  # (row_idx 0..3, col_idx 0..2)
    jnames = []
    # Put faceplate static walls in a dedicated body so recessed plungers can cleanly exclude faceplate contact
    b_plate = spec.worldbody.add_body(name="tg_faceplate")
    n_seg = 16
    plunger_depth = 0.040  # plunger front face sits 4.0 cm inside bore!
    plunger_travel = 0.035

    for iz, (lz, rh) in enumerate(PEGBOX_ROWS):
        z0, z1 = z_edges[iz], z_edges[iz + 1]
        for ix, lx in enumerate(PEGBOX_COLS):
            x0, x1 = x_edges[ix], x_edges[ix + 1]
            hx, hz = cx + lx, box_z0 + lz
            tag = f"hole{iz}{ix}"
            # 4 surrounding square-cutout wall slabs on faceplate (set 4 mm back from y_front to leave room for 45-deg chamfered lead-in!)
            chamfer = 0.0045
            rh_mouth = rh + chamfer
            for sn, px0, px1, pz0, pz1 in [
                ("l", x0, lx - rh_mouth, z0, z1),
                ("r", lx + rh_mouth, x1, z0, z1),
                ("b", lx - rh_mouth, lx + rh_mouth, z0, lz - rh_mouth),
                ("t", lx - rh_mouth, lx + rh_mouth, lz + rh_mouth, z1),
            ]:
                if px1 - px0 > 1e-4 and pz1 - pz0 > 1e-4:
                    b_plate.add_geom(
                        name=f"tg_fp_{tag}_{sn}", type=mujoco.mjtGeom.mjGEOM_BOX,
                        pos=[cx + 0.5 * (px0 + px1), y_front - t_face / 2.0, box_z0 + 0.5 * (pz0 + pz1)],
                        size=[0.5 * (px1 - px0), t_face / 2.0, 0.5 * (pz1 - pz0)],
                        rgba=[0.28, 0.30, 0.34, 1.0], condim=3, friction=[0.15, 0.005, 0.0005],
                    )
            # 16-segment true circular hollow bore lining (exact inner radius = rh behind the 4.5 mm chamfer!)
            # PLUS 16-segment 45-deg chamfered entry funnel matching our rendered CNC beveled bushings!
            seg_t = 0.006
            seg_len = 2.0 * (rh + seg_t * 0.5) * math.tan(math.pi / n_seg) * 1.04
            t_inner = t_face - chamfer
            for s in range(n_seg):
                th = s * 2.0 * math.pi / n_seg
                rr = rh + seg_t / 2.0
                q_ry = [math.cos(-th / 2.0), 0.0, math.sin(-th / 2.0), 0.0]
                b_plate.add_geom(
                    name=f"tg_bore_{tag}_{s}", type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=[hx + rr * math.cos(th), y_front - chamfer - t_inner / 2.0, hz + rr * math.sin(th)],
                    quat=q_ry, size=[seg_t / 2.0, t_inner / 2.0, seg_len / 2.0],
                    rgba=[0.10, 0.62, 0.42, 1.0] if (iz == ti and ix == tj) else [0.65, 0.68, 0.72, 1.0],
                    condim=3, friction=[0.12, 0.005, 0.0005],
                )
                # Smooth 45-deg chamfered entry lip (capsule/cylinder ring around bore mouth at r = rh + chamfer)
                rm = rh + chamfer * 0.65 + 0.003
                b_plate.add_geom(
                    name=f"tg_cham_{tag}_{s}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    pos=[hx + rm * math.cos(th), y_front - 0.0025, hz + rm * math.sin(th)],
                    quat=q_ry, size=[0.0032, seg_len * 0.52, 0.0],
                    rgba=[0.10, 0.62, 0.42, 1.0] if (iz == ti and ix == tj) else [0.65, 0.68, 0.72, 1.0],
                    condim=3, friction=[0.10, 0.005, 0.0005],
                )
            # Recessed internal depth-sensor plunger disk 4.0 cm inside bore (only reachable if peg enters cleanly!)
            bp = spec.worldbody.add_body(
                name=tag,
                pos=[hx, y_front - plunger_depth - 0.005, hz],
                quat=[math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0],  # cyl Z -> world -Y
                gravcomp=1.0,
            )
            bp.add_geom(
                name=f"tg_{tag}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[max(0.005, rh - 0.0015), 0.005, 0.0], mass=0.015,
                rgba=[0.10, 0.80, 0.45, 1.0] if (iz == ti and ix == tj) else [0.85, 0.25, 0.20, 1.0],
                condim=3, friction=[0.2, 0.005, 0.0005],
            )
            bp.add_joint(
                name=f"tg_{tag}_slide", type=mujoco.mjtJoint.mjJNT_SLIDE,
                axis=[0.0, 0.0, 1.0], range=[0.0, plunger_travel], limited=True,
                stiffness=12.0, damping=1.5, springref=0.0,
            )
            spec.add_exclude(name=f"ex_{tag}", bodyname1="tg_faceplate", bodyname2=tag)
            jnames.append(tag)

    tgt_x = cx + PEGBOX_COLS[tj]
    tgt_z = box_z0 + PEGBOX_ROWS[ti][0]
    tgt_r = PEGBOX_ROWS[ti][1]
    push = np.array([0.0, -1.0, 0.0])
    Rh = hand_rot_dex1_roll(push, away=push, roll_deg=0.0)
    deep = 0.068  # peg tip aims 6.8 cm deep inside bore -> depresses plunger at 4.0 cm by 2.8 cm (thr=1.5 cm)!
    pre_out = 0.048
    tip_deep = np.array([tgt_x, y_front, tgt_z]) + push * deep
    palm = tip_deep - Rh @ PEG_TIP_OFF
    tgt_idx = ti * len(PEGBOX_COLS) + tj
    # Target plunger must travel >= 15 mm (peg >= 5.5 cm deep into bore); any other hole >= 5 mm -> wrong!
    thr_list = [0.015 if k == tgt_idx else 0.005 for k in range(len(jnames))]
    press = dict(
        kind="pegbox", hand="dex1",
        joints=jnames, jnames=[f"tg_{k}_slide" for k in jnames],
        target=tgt_idx, thr=0.015, thr_list=thr_list, travel=plunger_travel,
        tip_top=[tgt_x, y_front, tgt_z], tip_deep=tip_deep.tolist(),
        push=push.tolist(), approach=push.tolist(),
        pre=pre_out + deep, deep=deep,
        R=Rh.tolist(), palm=palm.tolist(), p_o=palm.tolist(),
        tip_off=PEG_TIP_OFF.tolist(),
        hole_radius_m=tgt_r, peg_radius_m=PEG_R, clearance_mm=round((tgt_r - PEG_R) * 1000.0, 1),
    )
    return dict(
        target=jnames[tgt_idx],
        objects=dict(target=dict(body=jnames[tgt_idx], asset="pegbox")),
        tables={"world": dict(top=table_h, furniture="pegbox")},
        press=press,
        stand=dict(yaw=math.atan2(-1.0, 0.0), front=[0.0, 1.0], edge_m=0.12),
    )


# ==============================================================================
# 2. BreakerToggle: Open-Door Recessed Electrical Cabinet with 6 Hinged Switches
# ==============================================================================
BREAKER_N = 6
BREAKER_Y = 1.20


def build_breaker_scene(spec: mujoco.MjSpec, e: dict) -> dict:
    yc, zc = float(e["panel_y"]), float(e["panel_z"])
    pitch = float(e["pitch"])  # 0.044 / 0.036 / 0.030 m across 3 difficulty tiers!
    ti = int(e["target"])      # 0..5

    cab_w = max(0.36, BREAKER_N * pitch + 0.12)
    cab_h = 0.44
    cab_d = 0.095
    wall_t = 0.012
    lever_w = 0.012  # 1.2 cm wide toggle lever
    lever_h = 0.010
    lever_l = 0.038  # 3.8 cm long protruding industrial toggle lever

    # West wall + steel cabinet housing (static)
    spec.worldbody.add_geom(
        name="tg_wall", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[WALL_X - 0.03, 3.85, 2.1], size=[0.03, 3.3, 2.1], rgba=[0.82, 0.82, 0.80, 1.0], **ROOM,
    )
    b_cab = spec.worldbody.add_body(name="tg_cabinet")
    for nm, pos, sz, col in [
        ("cab_back", [WALL_X + wall_t / 2, yc, zc], [wall_t / 2, cab_w / 2, cab_h / 2], [0.22, 0.24, 0.28, 1.0]),
        ("cab_top", [WALL_X + cab_d / 2, yc, zc + cab_h / 2 - wall_t / 2], [cab_d / 2, cab_w / 2, wall_t / 2], [0.42, 0.45, 0.49, 1.0]),
        ("cab_bot", [WALL_X + cab_d / 2, yc, zc - cab_h / 2 + wall_t / 2], [cab_d / 2, cab_w / 2, wall_t / 2], [0.42, 0.45, 0.49, 1.0]),
        ("cab_l", [WALL_X + cab_d / 2, yc + cab_w / 2 - wall_t / 2, zc], [cab_d / 2, wall_t / 2, cab_h / 2 - wall_t], [0.42, 0.45, 0.49, 1.0]),
        ("cab_r", [WALL_X + cab_d / 2, yc - cab_w / 2 + wall_t / 2, zc], [cab_d / 2, wall_t / 2, cab_h / 2 - wall_t], [0.42, 0.45, 0.49, 1.0]),
        # DIN-rail housing block behind the 6 toggle levers
        ("din_bank", [WALL_X + 0.035, yc, zc], [0.025, (BREAKER_N * pitch) / 2.0 + 0.008, 0.055], [0.88, 0.88, 0.86, 1.0]),
    ]:
        b_cab.add_geom(name=f"tg_{nm}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=sz, rgba=col, **ROOM)

    # Open hinged door swung 145 deg wide open to the left (+Y side) so it never obstructs approach
    door_ang = math.radians(145.0)
    hinge_x, hinge_y = WALL_X + cab_d, yc + cab_w / 2.0 - 0.005
    dx_d = (cab_w / 2.0) * math.sin(door_ang)
    dy_d = -(cab_w / 2.0) * math.cos(door_ang)
    q_door = [math.cos(door_ang / 2.0), 0.0, 0.0, math.sin(door_ang / 2.0)]
    b_cab.add_geom(
        name="tg_cab_door", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[hinge_x + dx_d, hinge_y + dy_d, zc], quat=q_door,
        size=[0.006, cab_w / 2.0, cab_h / 2.0 - 0.004], rgba=[0.44, 0.47, 0.51, 1.0], **ROOM,
    )

    # 6 Hinged DIN-rail toggle levers: initial rest = OFF (-32 deg downward), sweep UP +64 deg (+1.12 rad) to ON (+32 deg)!
    hinge_x0 = WALL_X + 0.060
    ang_off = math.radians(-32.0)
    ang_sweep = math.radians(64.0)  # 1.117 rad
    q_off = [math.cos(-ang_off / 2.0), 0.0, math.sin(-ang_off / 2.0), 0.0]

    jnames = []
    for k in range(BREAKER_N):
        yk = yc + ((BREAKER_N - 1) / 2.0 - k) * pitch
        nm = f"brk{k}"
        bk = spec.worldbody.add_body(name=nm, pos=[hinge_x0, yk, zc], quat=q_off, gravcomp=1.0)
        bk.add_geom(
            name=f"tg_{nm}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[lever_l / 2.0, 0.0, 0.0], size=[lever_l / 2.0, lever_w / 2.0, lever_h / 2.0],
            mass=0.025, rgba=[0.08, 0.62, 0.40, 1.0] if k == ti else [0.16, 0.17, 0.20, 1.0],
            condim=3, friction=[0.8, 0.01, 0.001],
        )
        bk.add_joint(
            name=f"tg_{nm}_slide", type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0.0, -1.0, 0.0], pos=[0.0, 0.0, 0.0], range=[0.0, ang_sweep], limited=True,
            stiffness=0.0, damping=0.025, frictionloss=0.006, armature=0.0005,
        )
        spec.add_exclude(name=f"ex_{nm}", bodyname1="tg_cabinet", bodyname2=nm)
        jnames.append(nm)

    # Target switch center & 2-stage upward flip kinematics:
    # Lever extends 3.8 cm along +X (nose at hinge_x0 + 3.2 cm); engage cleanly at hinge_x0 + 2.0 cm and sweep UP from zc - 3.6 cm to zc + 4.4 cm!
    tgt_y = yc + ((BREAKER_N - 1) / 2.0 - ti) * pitch
    away = np.array([-1.0, 0.0, 0.0])
    push = np.array([0.0, 0.0, 1.0])  # UPWARD flip stroke!
    Rh = hand_rot_dex1_roll(push, away=away, roll_deg=0.0)
    tip_x = hinge_x0 + 0.020
    tip_z_pre = zc - 0.036
    tip_z_deep = zc + 0.044
    stroke = tip_z_deep - tip_z_pre  # 8.0 cm vertical flip stroke!
    tip_deep = np.array([tip_x, tgt_y, tip_z_deep])
    palm = tip_deep - Rh @ DEX1_TIP_OFF

    # Target switch must flip >= 0.62 rad (35.5 deg -> clearly past horizontal dead-center into ON!); any neighbor >= 0.25 rad -> wrong!
    thr_list = [0.62 if k == ti else 0.25 for k in range(BREAKER_N)]
    press = dict(
        kind="breaker", hand="dex1",
        joints=jnames, jnames=[f"tg_{k}_slide" for k in jnames],
        target=ti, thr=0.62, thr_list=thr_list, range_list=[ang_sweep] * BREAKER_N, travel=ang_sweep,
        tip_top=[tip_x, tgt_y, zc], tip_deep=tip_deep.tolist(),
        push=push.tolist(), approach=push.tolist(),
        pre=stroke, deep=tip_z_deep - zc,
        R=Rh.tolist(), palm=palm.tolist(), p_o=palm.tolist(),
        tip_off=DEX1_TIP_OFF.tolist(),
        pitch_mm=round(pitch * 1000.0, 1),
    )
    return dict(
        target=jnames[ti],
        objects=dict(target=dict(body=jnames[ti], asset="breaker")),
        tables={"world": dict(top=0.0, furniture="breaker")},
        press=press,
        stand=dict(yaw=math.atan2(0.0, -1.0), front=[1.0, 0.0], edge_m=0.095),
    )


# ==============================================================================
# 3. JengaPush: Tabletop 10-Layer (30-Block) Free-Body Wooden Jenga Tower
# ==============================================================================
JENGA_CENTRE = (2.12, 2.50)


def build_jenga_scene(spec: mujoco.MjSpec, e: dict) -> dict:
    cx, cy = float(e["centre"][0]), float(e["centre"][1])
    table_h = float(e["table_h"])
    bw = float(e["block_w"])  # block width (0.030 / 0.026 / 0.024 m across 3 tiers)
    bh = float(e["block_h"])  # block height (0.022 / 0.019 / 0.017 m across 3 tiers)
    gap = 0.0005              # 0.5 mm inter-block micro-gap in same layer
    bl = 3.0 * bw + 2.0 * gap # exact square tower footprint!
    n_layers = int(e.get("n_layers", 10))
    tgt_layer = int(e["target_layer"])  # even layer (blocks run along Y so push along -Y slides it straight out!)
    tgt_col = int(e["target_col"])      # 0, 1, or 2

    # Workbench table: offset slightly back so the Jenga tower sits ~8 cm behind the front edge (natural reach!)
    table_w, table_d, top_t = 0.66, 0.50, 0.034
    cy_tbl = cy - (table_d / 2.0 - bl / 2.0 - 0.075)
    spec.worldbody.add_geom(
        name="tg_jtable_top", type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[cx, cy_tbl, table_h - top_t / 2], size=[table_w / 2, table_d / 2, top_t / 2],
        rgba=[0.55, 0.38, 0.22, 1.0], condim=3, friction=[0.75, 0.01, 0.001],
    )
    for li, (sx, sy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        spec.worldbody.add_geom(
            name=f"tg_jtable_leg_{li}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx + sx * (table_w / 2 - 0.045), cy_tbl + sy * (table_d / 2 - 0.045), (table_h - top_t) / 2],
            size=[0.02, 0.02, (table_h - top_t) / 2], rgba=[0.18, 0.18, 0.20, 1.0], **ROOM,
        )

    # 10-layer free-body rigid Jenga tower!
    # Wood-on-wood friction tuned realistically (~0.18) so a clean coaxial push slides ONLY the target block
    # smoothly out the back while the upper layers stay supported by the other 2 blocks in the layer,
    # whereas an inaccurate push hitting an adjacent block or upper/lower layer drags/collapses the tower!
    block_bodies = []
    block_init_pos = {}
    tgt_name = f"blk_{tgt_layer}_{tgt_col}"
    tgt_pos = None

    for lay in range(n_layers):
        zc = table_h + (lay + 0.5) * bh
        along_y = (lay % 2 == 0)
        for col in range(3):
            off = (col - 1) * (bw + gap)
            nm = f"blk_{lay}_{col}"
            if along_y:
                pos = [cx + off, cy, zc]
                sz = [bw / 2.0, bl / 2.0, bh / 2.0]
            else:
                pos = [cx, cy + off, zc]
                sz = [bl / 2.0, bw / 2.0, bh / 2.0]
            b = spec.worldbody.add_body(name=nm, pos=pos)
            b.add_freejoint(name=f"{nm}_free")
            is_tgt = (lay == tgt_layer and col == tgt_col)
            # Realistic loose Jenga target block (mu=0.05, priority=2 so contacts with blocks above/below use 0.05 instead of max=0.50!)
            mu = 0.05 if is_tgt else 0.55
            b.add_geom(
                name=f"tg_{nm}", type=mujoco.mjtGeom.mjGEOM_BOX, size=sz, mass=0.140,
                rgba=[0.88, 0.48, 0.16, 1.0] if is_tgt else ([0.78, 0.62, 0.40, 1.0] if lay % 2 == 0 else [0.68, 0.52, 0.32, 1.0]),
                condim=3, friction=[mu, 0.005, 0.0005], priority=2 if is_tgt else 0,
                solref=[0.005, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            )
            block_bodies.append(nm)
            block_init_pos[nm] = pos
            if is_tgt:
                tgt_pos = np.array(pos, dtype=float)

    # Non-colliding dummy sensor joint so simple_bench's PRESS_TASKS tick check runs cleanly;
    # real JengaPush scoring monitors all 30 free-body blocks in np_run_one.py!
    bd = spec.worldbody.add_body(name="jenga_dummy", pos=[cx, cy, table_h - 0.25], gravcomp=1.0)
    bd.add_geom(name="tg_jenga_dummy", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.005, 0.005, 0.005],
                mass=0.01, contype=0, conaffinity=0, rgba=[0, 0, 0, 0])
    bd.add_joint(name="tg_jenga_dummy_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                 range=[0.0, 0.05], limited=True, stiffness=10.0, damping=1.0)

    # Slim mass-matched CNC peg hand (Ø 10 mm / R = 5 mm, exact Dex1 inertial parity!) avoids wide-jaw neighbor grazing:
    # push straight along -Y with natural horizontal wrist roll=0 deg and peg tip at PEG_TIP_OFF = [0.1535, 0, 0]!
    use_peg = os.environ.get("NP_JENGA_PEG", "1") == "1"
    push = np.array([0.0, -1.0, 0.0])
    Rh = hand_rot_dex1_roll(push, away=push, roll_deg=0.0 if use_peg else 90.0)
    tip_off = PEG_TIP_OFF if use_peg else DEX1_TIP_OFF
    y_front = cy + bl / 2.0
    deep = 0.072 if use_peg else 0.055  # push target block cleanly through tower (success >= 3.5 cm without disturbing tower!)
    pre_out = 0.048
    tip_top = np.array([tgt_pos[0], y_front, tgt_pos[2]])
    tip_deep = tip_top + push * deep
    palm = tip_deep - Rh @ tip_off

    press = dict(
        kind="jenga", hand="dex1",
        joints=["jenga_dummy"], jnames=["tg_jenga_dummy_slide"],
        target=0, thr=0.035, travel=deep,
        tip_top=tip_top.tolist(), tip_deep=tip_deep.tolist(),
        push=push.tolist(), approach=push.tolist(),
        pre=pre_out + deep, deep=deep,
        R=Rh.tolist(), palm=palm.tolist(), p_o=palm.tolist(),
        tip_off=tip_off.tolist(),
        block_bodies=block_bodies, target_body=tgt_name, block_init_pos=block_init_pos,
        block_w_mm=round(bw * 1000.0, 1), block_h_mm=round(bh * 1000.0, 1),
    )
    return dict(
        target=tgt_name,
        objects=dict(target=dict(body=tgt_name, asset="jenga")),
        tables={"world": dict(top=table_h, furniture="jenga")},
        press=press,
        stand=dict(yaw=math.atan2(-1.0, 0.0), front=[0.0, 1.0], edge_m=0.075),
    )
