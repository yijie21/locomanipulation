"""targeted_20261130: the three controlled scenes as one small spec per episode, and its MuJoCo bodies.

The spec is a list of primitives (boxes and cylinders) in the living room's frame (floor z 0, outputs/selfbench_20261127/
clean/livingroom.usd with its furniture hidden), each with a material name and, for a moving part (a key, a button), a slide
joint. The same list builds the MuJoCo bodies here and, later, the Isaac USD prims (tg_spec_to_usd is not written yet; the
film's qpos carries every slide joint by name, as sb_film.py carries the objects).

    prim = dict(name, shape 'box'|'cyl', pos [x y z], quat [w x y z], size [hx hy hz] | [radius, half_height], mat,
                body = None (static, in the world) | the moving body's name, slide = None | dict(axis [x y z] in the body frame,
                range [0, travel], stiffness N/m, damping Ns/m, mass kg))

Hand and press point (the thumb as the pressing tool): the Dex3 with every finger command 0 has its thumb straight along the
wrist frame's +y (the palm's normal), tip 11.4 cm out, a 1.7 x 0.9 cm flat end: the one point that goes first along +y, the other
fingers 10 cm behind it. The press point is that tip; the palm point the controller is told is the tip less R @ TIP_OFF (a rigid
offset of the hand in the pressing posture); the hand moves along its y.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

HAND = __import__("os").environ.get("TG_HAND", "dex3")  # "dex3" (default; the frozen ButtonPress test) or "dex1" (the closed parallel gripper)
TIP_OFF = np.array([0.0215, 0.1135, 0.0])  # m, the thumb's tip from the palm point (REACH_HAND_OFF 0.0415), wrist frame
if HAND == "dex1":  # the closed Dex1's fingertips' centre: x 0.1848 from the wrist-yaw origin (dex1_col meshes, jaws at their -0.02 stop), 17.8 mm across the
    TIP_OFF = np.array([0.1433, 0.0, 0.0])  # jaw (y) x 9.4 mm (z); the tool points along the wrist x
DEX1_DOWN_DEG = float(__import__("os").environ.get("TG_DEX1_DOWN", 60.0))  # the piano: the gripper's axis this far below horizontal (the push stays vertical)
# TG_DEX1_MASS_MATCH=1 (dex1_mass_20261201; default off; TG_HAND=dex1 only): a point-like body under each wrist-yaw link that
# brings the Dex1 hand's subtree to the Dex3's mass and centre of mass (D2's training hand; the arms are otherwise identical)
DEX1_MASS_MATCH = __import__("os").environ.get("TG_DEX1_MASS_MATCH") == "1"


def robot_spec():
    """The scene's robot: SIMPLE's G1 + Dex3 (episodes.robot_spec), or with TG_HAND=dex1 the same G1 with the Dex1 grippers (SONIC's
    g1_29dof_with_dex1.xml, which ScaleBFM's runtime detects by its gripper joints), with episodes.robot_spec's solver options, head camera and ground."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simple_eval_20261112"))
    import episodes as EP

    if HAND != "dex1":
        return EP.robot_spec()
    from locomani import paths

    spec = mujoco.MjSpec.from_file(paths.ROBOT_MJCF)
    spec.meshdir = str(Path(paths.ROBOT_MJCF).parent / "meshes")
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 2
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.array(EP.HEAD_CAM_QUAT), np.array([0.5, 0.5, -0.5, -0.5]))
    have = {c.name for c in spec.cameras}
    for name in (EP.HEAD_CAM, "head_camera"):
        if name not in have:
            spec.body("torso_link").add_camera(name=name, pos=EP.HEAD_CAM_POS, quat=q, fovy=EP.HEAD_CAM_FOVY)
    if "ground" not in {g.name for g in spec.geoms}:
        spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1], friction=[1.0, 0.005, 0.0001], rgba=[0.75, 0.75, 0.72, 1])
    _dex3_stand_ins(spec, EP)
    if DEX1_MASS_MATCH:
        _mass_match(spec, EP)
    return spec


_STAND_IN = ("hand_thumb_0_link", "hand_thumb_1_link", "hand_thumb_2_link", "hand_middle_0_link", "hand_middle_1_link", "hand_index_0_link", "hand_index_1_link")


def _hand_load(m, side: str) -> tuple[float, np.ndarray]:
    """The wrist-yaw link's subtree (the hand): its mass and centre of mass in the wrist-yaw frame, at the model's qpos0."""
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
    M = float(m.body_mass[ids].sum())
    c = (m.body_mass[ids, None] * d.xipos[ids]).sum(0) / M
    return M, d.xmat[wy].reshape(3, 3).T @ (c - d.xpos[wy])


def _mass_match(spec, EP) -> None:
    """TG_DEX1_MASS_MATCH: per hand, the mass the Dex1 lacks against SIMPLE's Dex3, as a point mass at the spot that also matches
    the first moment (the gravity load on the arm identical), merged into the wrist-yaw link's own inertial (mass, centre of mass,
    inertia by the parallel-axis rule, as principal axes; adding a body instead compiled the right one under the wrist-pitch link). The hands'
    second moments are otherwise not matched. Checked after: subtree mass within 0.1 g, centre of mass within 0.1 mm of the Dex3's."""
    m3, m1 = EP.robot_spec().compile(), spec.compile()
    want = {}
    for side in ("left", "right"):
        (M3, c3), (M1, c1) = _hand_load(m3, side), _hand_load(m1, side)
        dm = M3 - M1
        assert dm > 0, f"the Dex1 {side} hand is not lighter ({M1} vs {M3} kg)"
        pm = (M3 * c3 - M1 * c1) / dm  # the point mass, wrist-yaw frame
        i = m1.body(f"{side}_wrist_yaw_link").id
        mb, cb = float(m1.body_mass[i]), m1.body_ipos[i].astype(float)
        Rq = np.zeros(9)
        mujoco.mju_quat2Mat(Rq, m1.body_iquat[i])
        Rq = Rq.reshape(3, 3)
        Ib = Rq @ np.diag(m1.body_inertia[i]) @ Rq.T  # about cb, body frame
        M = mb + dm
        c = (mb * cb + dm * pm) / M
        par = lambda m_, r: m_ * (float(r @ r) * np.eye(3) - np.outer(r, r))  # noqa: E731
        I = Ib + par(mb, cb - c) + par(dm, pm - c)
        w, V = np.linalg.eigh(I)  # principal axes (MjSpec takes the diagonal inertia and its frame)
        V = V * np.sign(np.linalg.det(V))
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, V.reshape(9))
        b = spec.body(f"{side}_wrist_yaw_link")
        b.explicitinertial, b.mass, b.ipos, b.inertia, b.iquat = 1, M, c.tolist(), w.tolist(), q.tolist()
        want[side] = (M3, c3, M1)
    m2 = spec.compile()
    for side, (M3, c3, M1) in want.items():
        M2, c2 = _hand_load(m2, side)
        assert abs(M2 - M3) < 1e-4 and np.abs(c2 - c3).max() < 1e-4, (side, M2, M3, c2, c3)
        print(f"TG_DEX1_MASS_MATCH: {side} hand {M2:.4f} kg (Dex3 {M3:.4f}, Dex1 {M1:.4f}), centre of mass {np.round(c2, 4).tolist()} "
              f"(Dex3 {np.round(c3, 4).tolist()})", flush=True)


def _dex3_stand_ins(spec, EP) -> None:
    """Massless stand-ins for the Dex3's finger links (named and placed as in SIMPLE's model at the open pose, the thumb_2 and index_1 with their
    collision meshes, no contact) and the seven finger joints per hand, so that the self model's recorder (d3_collect.Rig: hand spheres, finger
    joints, fingertip meshes) runs unchanged on the Dex1 robot: D2 sees the inputs of a Dex3 robot, the physical hand is the Dex1. The joints have no actuator."""
    from scipy.spatial import ConvexHull

    m3 = EP.robot_spec().compile()
    d3 = mujoco.MjData(m3)
    mujoco.mj_forward(m3, d3)
    for side in ("left", "right"):
        wy = m3.body(f"{side}_wrist_yaw_link").id
        Rw, pw = d3.xmat[wy].reshape(3, 3), d3.xpos[wy]
        parent = spec.body(f"{side}_wrist_yaw_link")
        for link in _STAND_IN:
            b3 = m3.body(f"{side}_{link}").id
            pos = Rw.T @ (d3.xpos[b3] - pw)
            R = Rw.T @ d3.xmat[b3].reshape(3, 3)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, R.reshape(9))
            b = parent.add_body(name=f"{side}_{link}", pos=pos, quat=q)
            b.explicitinertial, b.mass, b.inertia = 1, 1e-6, [1e-10] * 3
            b.add_joint(name=f"{side}_{link[:-5]}_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], range=[0, 1e-4], limited=True)
            if link in ("hand_thumb_2_link", "hand_index_1_link"):
                gs = [g for g in range(m3.ngeom) if m3.geom_bodyid[g] == b3 and m3.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
                g = max(gs, key=lambda k: int(m3.geom_contype[k]))
                mid = int(m3.geom_dataid[g])
                V = m3.mesh_vert[m3.mesh_vertadr[mid] : m3.mesh_vertadr[mid] + m3.mesh_vertnum[mid]].astype(float)
                Rg = np.zeros(9)
                mujoco.mju_quat2Mat(Rg, m3.geom_quat[g])
                Vb = V @ Rg.reshape(3, 3).T + m3.geom_pos[g]
                nm = f"standin_{side}_{link}"
                spec.add_mesh(name=nm, uservert=Vb.ravel().tolist(), userface=ConvexHull(Vb).simplices.ravel().tolist())
                b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=nm, contype=0, conaffinity=0, density=0, group=4)


def hand_rot_dex1(push: np.ndarray, away: np.ndarray, down_deg: float) -> np.ndarray:
    """The Dex1's x (the fingers, the tool) at `down_deg` below `away` towards the push (0: along `away` = the push for a wall); z across
    (horizontal, the 9.4 mm side across keys / buttons), y = z cross x."""
    d, a = np.asarray(push, float), np.asarray(away, float)
    d, a = d / np.linalg.norm(d), a / np.linalg.norm(a)
    r = math.radians(down_deg)
    x = math.cos(r) * a + math.sin(r) * d
    x /= np.linalg.norm(x)
    z = np.cross([0.0, 0.0, 1.0], x)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], 1)
PRESS_FIX = dict(condim=3, friction=[1.0, 0.01, 0.001])
ROOM = dict(condim=6, friction=[2.0, 0.04, 0.0005], priority=10)
WALL_X = -0.34  # the living room's west wall (inner face), solid x in [-0.40, -0.34], y 0.55..7.15, z 0..4.2 (shell piece p1)
KEY_PITCH, KEY_W, KEY_LEN, KEY_H, KEY_TRAVEL = 0.04, 0.039, 0.15, 0.03, 0.010
KEY_TOP, KEY_PRE, KEY_DEEP = 0.75, 0.05, 0.015  # m, key top height; tip 5 cm over the top, then 1.5 cm under it
KEY_PRE = float(__import__("os").environ.get("TG_KEY_PRE", KEY_PRE))  # piano_route_20261202: the tip's height over the key top before the press (default as before)
BTN_PITCH, BTN_TRAVEL, BTN_PROUD, BOARD_T, BOARD_W = 0.08, 0.008, 0.012, 0.02, 0.30
BTN_PRE, BTN_DEEP = 0.05, 0.015
HAND_TWIST_DEG = float(__import__("os").environ.get("TG_TWIST_DEG", 25.0))  # development knob (A only), fixed before the dev runs


def rotz_quat(yaw: float) -> list:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def hand_rot(push: np.ndarray, up: np.ndarray, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """The pressing hand: y along the push, x along `up` (fingers), z = x cross y."""
    y = np.asarray(push, float) / np.linalg.norm(push)
    x = np.asarray(up, float) - (np.asarray(up, float) @ y) * y
    x /= np.linalg.norm(x)
    ang = math.radians(HAND_TWIST_DEG)  # the fingers turned about the push axis (towards the body's left): a fixed posture per scene
    z0 = np.cross(x, y)
    x = math.cos(ang) * x + math.sin(ang) * z0
    if pitch_deg:  # the hand pitched about its z axis: fingers (x) turned towards the push, the thumb (y) back from it
        pr = math.radians(pitch_deg)
        x, y = math.cos(pr) * x + math.sin(pr) * y, math.cos(pr) * y - math.sin(pr) * x
    if roll_deg:  # about the finger axis x: the thumb (y) swung sideways, a counter to the hand's measured sideways lean
        rr = math.radians(roll_deg)
        z1 = np.cross(x, y)
        y, z1 = math.cos(rr) * y + math.sin(rr) * z1, math.cos(rr) * z1 - math.sin(rr) * y
        return np.stack([x, y, z1], 1)
    return np.stack([x, y, np.cross(x, y)], 1)


# RoboPianist's piano (Zakka et al., CoRL 2023; google-research/robopianist, Apache-2.0, models/piano/piano_constants.py), written from
# its numbers: white key 22.5 x 150 x 22.5 mm (width x length x height), gap 1 mm; black key 10 x 90 x 18 mm, top 12.5 mm over the white
# top, centre 30 mm towards the back from the white key's centre; hinge about the key's width axis at its back end, range
# atan(travel / length) with travel 10 mm (white) / 8 mm (black); spring 2 Nm/rad to springref -1 deg, damping 0.05, armature 0.001;
# mass 0.04 / 0.02 kg; keys collide with the hand only (contype 0, conaffinity 1). Two octaves (C to B twice): 14 white, 10 black keys.
# Scaled uniformly by s (1.5 or 2; the Dex3 tip is 17.7 x 26 mm): geometry, travel, mass by s^3; the key's torque for the same force at
# the press point grows with the lever arm, so stiffness, damping and armature scale by s^2 (x2.25 at 1.5, x4 at 2): the force needed
# at the press point equals the original's.
RP = dict(w=0.0225, l=0.15, h=0.0225, gap=0.001, bw=0.01, bl=0.09, bh=0.018, b_up=0.0125, b_off=0.03, travel=0.01, b_travel=0.008,
          k=2.0, springref=-1.0, damp=0.05, arm=0.001, mass=0.04, b_mass=0.02)  # fmt: skip
BLACK_AFTER = (0, 1, 3, 4, 5)  # a black key after white key i (mod 7): C#, D#, F#, G#, A#
KEY_FRONT_GAP = 0.01  # m, the keys' front end this far behind the case's front edge
PIANO_PITCH_DEG = float(__import__("os").environ.get("TG_PITCH_DEG", 0.0))  # round 2: the hand pitched forward-down, the push still along the key's normal
PIANO_ROLL_DEG = float(__import__("os").environ.get("TG_ROLL_DEG", -5.0))
PIANO_FRAC = 0.8  # success: the target's depression >= this share of its travel, no other key over it


def piano(e: dict) -> tuple[list, dict]:
    """Two octaves along the local u axis, the front out along f (e['front']), white key i's centre u = (i - 6.5) pitch."""
    s, c, f = e["scale"], np.array(e["centre"], float), np.array(e["front"], float)
    u = np.array([-f[1], f[0]])
    ang = math.atan2(f[1], f[0])
    r = {k: v * s if k in ("w", "l", "h", "gap", "bw", "bl", "bh", "b_up", "b_off", "travel", "b_travel") else v for k, v in RP.items()}
    sc2, sc3 = s * s, s**3
    pitch = r["w"] + r["gap"]
    top = KEY_TOP
    prims, keys, ranges = [], [], []
    depth, width = r["l"] + 0.20, 14 * pitch + 0.10
    case_top = top - r["h"] - 0.012 * s
    tc = c - f * (depth / 2 - KEY_FRONT_GAP)
    prims.append(dict(name="case", shape="box", pos=[*tc, case_top / 2], quat=rotz_quat(ang), size=[depth / 2, width / 2, case_top / 2], mat="wood",
                      body=None, slide=None))  # fmt: skip

    def key(name, ui, depth_c, length, kw, kh, zc, travel, mass, mat):
        p = c + u * ui - f * (KEY_FRONT_GAP + depth_c)
        rng = math.atan(travel / length)
        prims.append(dict(name=name, shape="box", pos=[*p, zc], quat=rotz_quat(ang), size=[length / 2, kw / 2, kh / 2], mat=mat, body=name,
                          hinge=dict(axis=[0, 1, 0], pos=[-length / 2, 0, 0], range=[0, rng], springref=math.radians(RP["springref"]),
                                     stiffness=RP["k"] * sc2, damping=RP["damp"] * sc2, armature=RP["arm"] * sc2, mass=mass * sc3), slide=None))  # fmt: skip
        keys.append(name)
        ranges.append(rng)

    for i in range(14):
        key(f"wkey{i}", (i - 6.5) * pitch, r["l"] / 2, r["l"], r["w"], r["h"], top - r["h"] / 2, r["travel"], RP["mass"], "lacquer_white")
    for i in range(14):
        if i % 7 in BLACK_AFTER:
            key(f"bkey{i}", (i - 6.5) * pitch + pitch / 2, r["l"] / 2 + r["b_off"], r["bl"], r["bw"], r["bh"], top + r["b_up"] - r["bh"] / 2,
                r["b_travel"], RP["b_mass"], "lacquer_black")  # fmt: skip
    t = e["target"]  # a white key
    uc = (t - 6.5) * pitch
    along = r["b_off"]  # the front segment (no black key) is the first l/2 - b_off... of the key: its middle, 3 cm x s from the front end
    tip = c + u * uc - f * (KEY_FRONT_GAP + along)
    deep = float(__import__("os").environ.get("TG_DEEP", 1.5)) * r["travel"]  # design 1.5 x the travel below the key top (round 3 tried 1.2: no fewer RD wrong presses, A worse; reverted)
    press = dict(kind="piano", joints=keys, target=keys.index(f"wkey{t}"), thr=0.0, thr_list=[PIANO_FRAC * g for g in ranges], range_list=ranges,
                 travel=r["travel"], tip_top=[*tip, KEY_TOP], push=[0, 0, -1], pre=KEY_PRE + deep, deep=deep, hand_up=[*(-f), 0.0], width=r["w"],
                 pitch=pitch, centre_u=uc, scale=s, pitch_deg=PIANO_PITCH_DEG, approach=[0, 0, -1], roll_deg=PIANO_ROLL_DEG)  # fmt: skip
    return prims, press


def buttons(e: dict) -> tuple[list, dict]:
    """The panel on the west wall: columns along y (left to right seen from the room), rows up; button radius per episode."""
    yc, zc, r = e["panel_y"], e["panel_z"], e["diameter"] / 2
    prims = [dict(name="wall", shape="box", pos=[WALL_X - 0.03, 3.85, 2.1], quat=[1, 0, 0, 0], size=[0.03, 3.3, 2.1], mat="wall",
                  body=None, slide=None)]  # fmt: skip
    prims.append(dict(name="panel", shape="box", pos=[WALL_X + BOARD_T / 2, yc, zc], quat=[1, 0, 0, 0], size=[BOARD_T / 2, BOARD_W / 2, BOARD_W / 2],
                      mat="metal", body=None, slide=None))  # fmt: skip
    names = []
    for i in range(3):  # row, from the top
        for j in range(3):  # column
            y, z = yc + (1 - j) * BTN_PITCH, zc + (1 - i) * BTN_PITCH
            nm = f"btn{i}{j}"
            # cylinder along x: a MuJoCo cylinder is along its local z; the prim's quat turns it (the writer applies it)
            prims.append(dict(name=nm, shape="cyl", pos=[WALL_X + BOARD_T + BTN_PROUD - 0.010, y, z], quat=[0.70710678, 0, 0.70710678, 0],
                              size=[r, 0.010], mat="plastic_red", body=nm,
                              slide=dict(axis=[0, 0, -1], range=[0, BTN_TRAVEL], stiffness=100.0, damping=2.0, mass=0.02)))  # fmt: skip
            names.append(nm)
    ti, tj = e["target"]
    y, z = yc + (1 - tj) * BTN_PITCH, zc + (1 - ti) * BTN_PITCH
    face = WALL_X + BOARD_T + BTN_PROUD
    press = dict(kind="button", joints=names, target=3 * ti + tj, thr=0.005, travel=BTN_TRAVEL, tip_top=[face, y, z], push=[-1, 0, 0],
                 pre=BTN_PRE + BTN_DEEP, deep=BTN_DEEP, hand_up=[0, 0, 1.0], width=2 * r, pitch=BTN_PITCH)  # fmt: skip
    return prims, press


def add_prims(spec: mujoco.MjSpec, prims: list) -> dict:
    """The primitives as bodies/geoms of `spec` (static ones in the world); -> dict(joint name -> body name)."""
    bodies = {}
    for p in prims:
        if p["shape"] == "box":
            kw = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=p["size"])
        else:
            kw = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[p["size"][0], p["size"][1], 0])
        slide = p["slide"]
        if p.get("hinge"):  # a piano key: a hinge at the key's back end, no contact with other keys
            h = p["hinge"]
            b = spec.worldbody.add_body(name=p["body"], pos=p["pos"], quat=p["quat"], gravcomp=1.0)
            b.add_geom(name=f"tg_{p['name']}", mass=h["mass"], rgba=[0.9, 0.9, 0.9, 1] if p["mat"] == "lacquer_white" else [0.1, 0.1, 0.1, 1],
                       contype=0, conaffinity=1, condim=3, friction=[1.0, 0.01, 0.001], **kw)  # fmt: skip
            b.add_joint(name=f"tg_{p['name']}_slide", type=mujoco.mjtJoint.mjJNT_HINGE, axis=h["axis"], pos=h["pos"], range=h["range"], limited=True,
                        stiffness=h["stiffness"], damping=h["damping"], armature=h["armature"], springref=h["springref"])  # fmt: skip
            bodies[p["name"]] = p["body"]
            continue
        if p["body"] is None and p["name"] == "panel":  # a body of its own: the buttons pass through it (an exclude)
            b = spec.worldbody.add_body(name="tg_board")
            b.add_geom(name="tg_panel", pos=p["pos"], quat=p["quat"], rgba=[0.5, 0.5, 0.55, 1], **ROOM, **kw)
            continue
        if p["body"] is None:
            spec.worldbody.add_geom(name=f"tg_{p['name']}", pos=p["pos"], quat=p["quat"], rgba=[0.7, 0.6, 0.45, 1], **ROOM, **kw)
            continue
        if p["name"] not in bodies:  # the body at the primitive's pose, its geom at the body's origin
            b = spec.worldbody.add_body(name=p["body"], pos=p["pos"], quat=p["quat"], gravcomp=1.0)  # weightless: the spring alone sets the rest
            ax = np.asarray(slide["axis"], float)  # the slide axis is given in the geom's frame; the body's frame is the geom's
            b.add_geom(name=f"tg_{p['name']}", mass=slide["mass"], rgba=[0.9, 0.2, 0.2, 1] if p["mat"] == "plastic_red" else [0.95, 0.95, 0.9, 1],
                       **PRESS_FIX, **kw)  # fmt: skip
            b.add_joint(name=f"tg_{p['name']}_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=ax, range=slide["range"], limited=True,
                        stiffness=slide["stiffness"], damping=slide["damping"], springref=0.0)  # fmt: skip
            bodies[p["name"]] = p["body"]
            if any(q["name"] == "panel" for q in prims):
                spec.add_exclude(name=f"ex_{p['name']}", bodyname1="tg_board", bodyname2=p["body"])
    return bodies


def press_info(press: dict, e: dict) -> dict:
    """What simple_bench reads of a press episode: the palm pose at the deepest point, the stance."""
    push = np.asarray(press["push"], float)
    if HAND == "dex1":
        away = press["hand_up"] if press["kind"] == "piano" else push
        Rh = hand_rot_dex1(push, away, DEX1_DOWN_DEG if press["kind"] == "piano" else 0.0)
    else:
        Rh = hand_rot(push, press["hand_up"], press.get("pitch_deg", 0.0), press.get("roll_deg", 0.0))
    tip_deep = np.asarray(press["tip_top"], float) + push * press["deep"]
    palm = tip_deep - Rh @ TIP_OFF
    return dict(R=Rh, palm=palm, tip_deep=tip_deep)


# -- ShelfPick (the user's 11-30 spec; every number a parameter) ---------------------------------------------------------
SHELF = dict(rows=3, cols=3, cell_w=0.28, cell_d=0.32, board_t=0.02, panel_t=0.02, lip=0.04, grasp_z=(0.40, 0.75, 1.05))


def shelf(e: dict, P: dict | None = None) -> tuple[list, dict]:
    """A shelf with rows x cols cells: side panels and dividers to the floor, a back panel, a board under each row and one on
    top, each board's front edge with a lip hanging `lip` down. The row's clear opening at the front (floor to the lip's lower
    edge) is e['opening']; the target row's floor (the board's top) is e['row_floor'], the other rows stacked from it by
    opening + lip + board. The front is e['front'], the front plane's middle is e['centre']; u along the row, v inward."""
    P = dict(SHELF, **(P or {}), **e.get("shelf_params", {}))  # the open shelf (round 4): dict(cols=1, cell_w=0.86, lip=0.0)
    f, c = np.array(e["front"], float), np.array(e["centre"], float)
    uvec, ang = np.array([-f[1], f[0]]), math.atan2(f[1], f[0])
    nr, nc, cw, cd, bt, pt, lip = P["rows"], P["cols"], P["cell_w"], P["cell_d"], P["board_t"], P["panel_t"], P["lip"]
    lip = e.get("lip", lip)  # the sweep's episodes carry their own (0 = no lip)
    O, k = e["opening"], e["row"]
    floors = [e["row_floor"] + (j - k) * (O + lip + bt) for j in range(nr)]
    W = nc * cw + (nc + 1) * pt
    ztop = floors[-1] + O + lip + bt
    prims = []

    def box(name, u, v, z0, z1, du, dv):  # u, v: centre; du, dv: full sizes; z0..z1 the extent
        p = c + uvec * u - f * v
        prims.append(dict(name=name, shape="box", pos=[*p, (z0 + z1) / 2], quat=rotz_quat(ang), size=[dv / 2, du / 2, (z1 - z0) / 2],
                          mat="wood", body=None, slide=None))  # fmt: skip

    for i in range(nc + 1):
        u = (i - nc / 2) * (cw + pt)
        box(f"side{i}", u, (cd + pt) / 2, 0.0, ztop, pt, cd + pt)
    box("back", 0.0, cd + pt / 2, 0.0, ztop, W, pt)
    for j in range(nr + 1):
        z_top = floors[j] if j < nr else floors[-1] + O + lip + bt  # board j's top; j = nr is the cap
        box(f"board{j}", 0.0, cd / 2, z_top - bt, z_top, W, cd)
        z_lip = z_top - bt - lip  # the lip under this board's front edge
        if j > 0 and lip > 0:
            box(f"lip{j}", 0.0, pt / 2, z_lip, z_top - bt, W, pt)
    ci = e["col"]
    uc = (ci - (nc - 1) / 2) * (cw + pt)
    info = dict(kind="shelf", floors=floors, ztop=ztop, cell_u=uc, row=k, width=W, opening=O, lip_bottom=floors[k] + O)  # lip_bottom: the front opening's top
    return prims, info
