"""selfbench_20261127: which SimReady objects SIMPLE's right Dex3 hand can pick up, tested on the hand alone in MuJoCo.

    PY=<the sim venv's python>     # third_party/GR00T-WholeBodyControl/.venv_sim (MuJoCo 3.11, as the episodes)
    $PY -I sb_dex3.py clouds   <out> --objects <simready root>         # 1. rest pose + cloud per object
    <GraspGenX venv python> sb_graspgen.py <out>/cloud ...                # 2. GraspGen-X grasps (unitree_g1 hand)
    $PY -I sb_dex3.py validate <out> --objects <simready root> --workers 3  # 3. every candidate in physics
    $PY -I sb_dex3.py summary  <out>                                      # 4. per object: held, yaw coverage

The objects: every converted SimReady asset (<root>/mj/<asset>/: CoACD pieces col_*.obj, the surface all.obj, mass in
meta.json, volume x 400 kg/m^3 clipped 0.03-0.40 kg) whose footprint is at most 12 cm and narrow side at most 9 cm.

The hand: SIMPLE's G1 (data/robots/g1_sonic/g1_29dof_with_hand.xml), its right wrist-yaw subtree (palm, thumb 0-2,
index 0-1, middle 0-1, the motors and their torque limits), with SIMPLE's hand contacts (solimp 0.9/0.99/0.0001, solref
0.005) and solver (implicitfast, elliptic cone, impratio 10, noslip 2), at the episodes' 200 Hz. The wrist is a free
body welded to a mocap carrier (a mocap body's own geoms carry no load; weld solref 0.01, solimp 0.9999, sag < 1 mm:
grasp_cache.py, 2026-10-10). The finger law is the ScaleBFM runtime's: tau = KP (q_cmd - q) - KD dq, KP 5 (thumb)
2.5 (index, middle), KD 1, clipped to each motor's range. The object: its CoACD pieces with SIMPLE's object contacts
(condim 4, friction 0.8/0.05/0.005, solref 0.005/2), its own mass, normal gravity; on a table top at z 0.

One trial is what an episode does at the hand, from SIMPLE's runtime (simple_bench.py, pick.py): the palm link (the
wrist-yaw frame + PALM) at GraspGen-X's pregrasp (PRE back against the palm's normal) with the fingers at the open
posture; a straight entry to the grasp in ENTRY_S; the close ramp over CLOSE_S toward the closed posture driven SQUEEZE
past it; SETTLE_S; lift LIFT_M at the runtime's 0.1 m/s; hold HOLD_S. Held: the object rose >= RISE_MIN and the thumb and
the index or middle finger touch it. Then a shake (SHAKE_S of +-SHAKE_AMP at SHAKE_HZ along x, then y) records whether it
stays (`firm`), for ranking only. Knocked: the object moved more than KNOCK_M during the entry.

Candidates: GraspGen-X's grasps that the runtime would take at some object yaw (pick.py graspgen_grasp: the fingers'
cosine with the robot's ahead >= AHEAD, the palm's roll in ROLL, the palm link >= CLEAR above the table), at most
N_TRY per object, spread over the fingers' heading in the object (12 bins of 30 deg, best score first in each).
Yaw coverage: the share of 72 object yaws (the robot ahead fixed) at which some held grasp passes the runtime's filter,
i.e. the chance an episode with a random object yaw has a validated grasp to take.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROBOT = Path(os.environ.get("SIMPLE_ROOT", "/workspace/code/locomanipulation/third_party/SIMPLE")) / "data/robots/g1_sonic"
DT = 0.005
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")  # GraspGen-X / runtime order
KP, KD = np.array([5.0, 5.0, 5.0, 2.5, 2.5, 2.5, 2.5]), 1.0  # runtime.py DEX3_KP, DEX3_KD
PALM = np.array([0.0415, 0.0, 0.0])  # pick.py: the palm link in the wrist-yaw frame (its 3 mm y offset left out)
PRE = 0.08  # pick.py: GraspGen-X's pregrasp, back against the palm's normal (the palm link's y)
AHEAD, ROLL, CLEAR = 0.7, (-30.0, 110.0), 0.06  # pick.py's filter
SQUEEZE, CLOSE_S = 0.6, 0.5  # simple_bench.py defaults
ENTRY_S, SETTLE_S, LIFT_M, LIFT_V, HOLD_S = 0.8, 0.2, 0.10, 0.1, 1.0
SHAKE_S, SHAKE_AMP, SHAKE_HZ = 1.5, 0.02, 1.5
RISE_MIN, KNOCK_M, START_PEN = 0.05, 0.01, 0.003
WELD_SOLREF, WELD_SOLIMP = 0.01, [0.9999, 0.9999, 0.001, 0.5, 2.0]
N_TRY = 48
YAWS = np.radians(np.arange(0, 360, 5))
MAX_FOOT, MAX_NARROW = 0.12, 0.09


def minjerk(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (10 - 15 * u + 6 * u * u)


def objects(root: Path) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(root / "mj" / "*" / "meta.json"))):
        m = json.load(open(f))
        sx, sy, _ = m["size_m"]
        if max(sx, sy) <= MAX_FOOT and min(sx, sy) <= MAX_NARROW and m.get("pieces"):
            m["dir"] = os.path.dirname(f)
            out.append(m)
    return out


class Hand:
    """SIMPLE's right Dex3 on a mocap carrier, one object, a table top."""

    def __init__(self, obj: dict):
        src = mujoco.MjSpec.from_file(str(ROBOT / "g1_29dof_with_hand.xml"))
        src.meshdir = str(ROBOT / "meshes")
        for g in src.geoms:  # SIMPLE: the hands' contacts are made stiffer (episodes.py robot_spec)
            if "hand" in (g.name or g.meshname):
                g.solimp[:3] = [0.9, 0.99, 0.0001]
                g.solref[:2] = [0.005, 1]
        spec = mujoco.MjSpec()
        spec.meshdir = str(ROBOT / "meshes")
        spec.option.timestep = DT
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        spec.option.noslip_iterations = 2
        spec.copy_during_attach = True
        w = spec.worldbody
        w.add_body(name="carrier", mocap=True)
        wrist = w.add_frame().attach_body(src.body("right_wrist_yaw_link"), "h_", "")
        wrist.pos, wrist.quat = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        wrist.add_freejoint()
        spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="carrier",
                          name2="h_right_wrist_yaw_link", solref=[WELD_SOLREF, 1.0], solimp=WELD_SOLIMP)  # fmt: skip
        for a in list(spec.actuators):
            if "right_hand" not in a.name:
                spec.delete(a)
        for s in list(spec.sensors):
            spec.delete(s)
        for j in list(spec.joints):
            if "wrist_yaw" in j.name:
                spec.delete(j)
        w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.4, 0.02], pos=[0, 0, -0.02],
                   friction=[1.0, 0.005, 0.0001])  # fmt: skip
        ob = w.add_body(name="obj")
        ob.add_freejoint()
        mass = float(obj["mass"]) / len(obj["pieces"])
        for i, p in enumerate(obj["pieces"]):
            spec.add_mesh(name=f"obj_col{i}", file=os.path.join(obj["dir"], p))
            ob.add_geom(name=f"obj_col{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"obj_col{i}", condim=4,
                        friction=[0.8, 0.05, 0.005], solref=[0.005, 2], mass=mass)  # fmt: skip
        self.m = m = spec.compile()
        self.d = mujoco.MjData(m)
        self.obj = m.body("obj").id
        self.wrist = m.body("h_right_wrist_yaw_link").id
        self.o_adr = m.jnt_qposadr[m.body_jntadr[self.obj]]
        self.w_adr = m.jnt_qposadr[m.body_jntadr[self.wrist]]
        jn = [f"h_right_hand_{f}_joint" for f in FINGERS]
        self.f_q = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn])
        self.f_v = np.array([m.jnt_dofadr[m.joint(n).id] for n in jn])
        self.act = np.array([next(a for a in range(m.nu) if m.actuator_trnid[a, 0] == m.joint(n).id) for n in jn])
        self.lim = m.actuator_ctrlrange[self.act, 1]
        self.group = {}  # hand body -> thumb / index / middle / palm
        for b in range(m.nbody):
            n = m.body(b).name
            if n.startswith("h_"):
                self.group[b] = next((k for k in ("thumb", "index", "middle") if k in n), "palm")
        self.obj_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.obj}
        self.table = m.geom("table").id
        verts = np.concatenate([trimesh.load(os.path.join(obj["dir"], p), force="mesh").vertices for p in obj["pieces"]])
        self.settle(float(verts[:, 2].min()))

    def settle(self, zmin: float) -> None:
        """The object upright on the table (its lowest point 2 mm up), the hand away, 1 s."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.mocap_pos[0] = [5.0, 5.0, 5.0]
        d.qpos[self.w_adr : self.w_adr + 3] = [5.0, 5.0, 5.0]
        d.qpos[self.o_adr : self.o_adr + 3] = [0.0, 0.0, 0.002 - zmin]
        p0 = d.qpos[self.o_adr : self.o_adr + 3].copy()
        for _ in range(int(1.0 / DT)):
            mujoco.mj_step(m, d)
        self.rest_p = d.xpos[self.obj].copy()
        self.rest_q = d.xquat[self.obj].copy()
        self.rest_R = d.xmat[self.obj].reshape(3, 3).copy()
        self.settle_moved = float(np.linalg.norm(self.rest_p[:2] - p0[:2]))
        self.settle_tilt_deg = float(np.degrees(np.arccos(np.clip(self.rest_R[2, 2], -1, 1))))

    def _touch(self) -> tuple[set, bool, float]:
        m, d = self.m, self.d
        groups, table, deepest = set(), False, 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            h = b1 if b1 in self.group else b2 if b2 in self.group else None
            if h is None:
                continue
            other = c.geom2 if b1 == h else c.geom1
            if other in self.obj_geoms:
                groups.add(self.group[h])
            elif other == self.table:
                table = True
            deepest = min(deepest, float(c.dist))
        return groups, table, deepest

    def _carrier(self, T_wp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = T_wp[:3, :3]
        return T_wp[:3, 3] - R @ PALM, Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]

    def trial(self, T_op: np.ndarray, f_open: np.ndarray, f_close: np.ndarray, shake: bool = True) -> dict:
        """One grasp (palm pose in the object's frame) as an episode does it at the hand."""
        m, d = self.m, self.d
        T_wo = np.eye(4)
        T_wo[:3, :3], T_wo[:3, 3] = self.rest_R, self.rest_p
        T_g = T_wo @ T_op
        T_pre = T_g.copy()
        T_pre[:3, 3] -= PRE * T_g[:3, 1]
        mujoco.mj_resetData(m, d)
        pos, quat = self._carrier(T_pre)
        d.mocap_pos[0], d.mocap_quat[0] = pos, quat
        d.qpos[self.w_adr : self.w_adr + 3], d.qpos[self.w_adr + 3 : self.w_adr + 7] = pos, quat
        d.qpos[self.o_adr : self.o_adr + 3], d.qpos[self.o_adr + 3 : self.o_adr + 7] = self.rest_p, self.rest_q
        d.qpos[self.f_q] = f_open
        mujoco.mj_forward(m, d)
        _, _, deepest = self._touch()
        if deepest < -START_PEN:
            return dict(held=False, why="pregrasp in collision")
        p_pre, p_g = pos.copy(), self._carrier(T_g)[0]
        target = f_open.copy()
        driven = f_close + SQUEEZE * (f_close - f_open)
        lift_s = LIFT_M / LIFT_V
        rec: dict = {}
        t, phase, t0 = 0.0, "entry", 0.0
        o0 = d.xpos[self.obj].copy()
        while True:
            el = t - t0
            if phase == "entry":
                d.mocap_pos[0] = p_pre + minjerk(el / ENTRY_S) * (p_g - p_pre)
                if el >= ENTRY_S:
                    moved = float(np.linalg.norm(d.xpos[self.obj] - o0))
                    rec["entry_moved_m"] = round(moved, 4)
                    if moved > KNOCK_M:
                        rec.update(held=False, why="knocked in the entry")
                        return rec
                    phase, t0 = "close", t
            elif phase == "close":
                target = f_open + min(1.0, el / CLOSE_S) * (driven - f_open)
                if el >= CLOSE_S + SETTLE_S:
                    g, _, _ = self._touch()
                    rec["touch_close"] = sorted(g)
                    z0 = float(d.xpos[self.obj][2])
                    phase, t0 = "lift", t
            elif phase == "lift":
                d.mocap_pos[0] = p_g + [0.0, 0.0, LIFT_M * minjerk(el / lift_s)]
                if el >= lift_s + HOLD_S:
                    g, _, _ = self._touch()
                    rise = float(d.xpos[self.obj][2]) - z0
                    held = rise >= RISE_MIN and "thumb" in g and bool(g & {"index", "middle"})
                    rec.update(rise_m=round(rise, 4), touch_hold=sorted(g), held=bool(held))
                    if not held:
                        rec["why"] = "not lifted" if rise < RISE_MIN else "lost the opposing fingers"
                        return rec
                    if not shake:
                        return rec
                    rel0 = d.xmat[self.wrist].reshape(3, 3).T @ (d.xpos[self.obj] - d.xpos[self.wrist])
                    phase, t0 = "shake", t
            elif phase == "shake":
                ax, u = (0, el) if el < SHAKE_S else (1, el - SHAKE_S)
                off = np.zeros(3)
                off[ax] = SHAKE_AMP * np.sin(2 * np.pi * SHAKE_HZ * u) * min(1.0, u / 0.3)
                d.mocap_pos[0] = p_g + [0.0, 0.0, LIFT_M] + off
                if el >= 2 * SHAKE_S:
                    g, _, _ = self._touch()
                    rel = d.xmat[self.wrist].reshape(3, 3).T @ (d.xpos[self.obj] - d.xpos[self.wrist])
                    slip = float(np.linalg.norm(rel - rel0))
                    rec.update(slip_m=round(slip, 4), firm=bool("thumb" in g and g & {"index", "middle"} and slip < 0.02))
                    return rec
            tau = KP * (target - d.qpos[self.f_q]) - KD * d.qvel[self.f_v]
            d.ctrl[self.act] = np.clip(tau, -self.lim, self.lim)
            mujoco.mj_step(m, d)
            t += DT


def runtime_ok(R_wp: np.ndarray, palm_z: float) -> bool:
    """pick.py graspgen_grasp's filter with the robot looking along +x: fingers ahead, palm roll, clearance."""
    roll = np.degrees(np.arctan2(-R_wp[2, 1], R_wp[1, 1]))
    return bool(R_wp[0, 0] >= AHEAD and ROLL[0] <= roll <= ROLL[1] and palm_z >= CLEAR)


def yaw_ok(R_wo: np.ndarray, T_op: np.ndarray, palm_z: float) -> np.ndarray:
    """At which of the YAWS (the object turned about z) the runtime would take this grasp."""
    out = np.zeros(len(YAWS), bool)
    for k, y in enumerate(YAWS):
        Rz = Rotation.from_euler("z", y).as_matrix()
        out[k] = runtime_ok(Rz @ R_wo @ T_op[:3, :3], palm_z)
    return out


def cmd_clouds(a) -> None:
    out = Path(a.out) / "cloud"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for o in objects(Path(a.objects)):
        h = Hand(o)
        mesh = trimesh.load(os.path.join(o["dir"], "all.obj"), force="mesh")
        pts, _ = trimesh.sample.sample_surface(mesh, 4000, seed=0)
        pts = pts @ h.rest_R.T + h.rest_p
        pts = pts[pts[:, 2] > 0.004]  # what stands on the table is not seen
        np.savez_compressed(out / f"{o['asset']}.npz", pts=pts.astype(np.float32), R_o=h.rest_R, p_o=h.rest_p)
        r = dict(asset=o["asset"], type=o["type"], group=o["group"], mass=round(o["mass"], 3),
                 size=[round(v, 3) for v in o["size_m"]], settle_moved_m=round(h.settle_moved, 4),
                 settle_tilt_deg=round(h.settle_tilt_deg, 1), points=len(pts))  # fmt: skip
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump(rows, open(Path(a.out) / "objects.json", "w"), indent=1)


def candidates(R_wo: np.ndarray, p_wo: np.ndarray, z: dict) -> list[int]:
    """Indices of GraspGen-X's grasps the runtime would take at some yaw, N_TRY at most, spread over 12 heading bins."""
    bins: dict[int, list[int]] = {}
    for i, T in enumerate(z["T_op"]):
        palm_z = float((R_wo @ T[:3, 3] + p_wo)[2])
        if palm_z < CLEAR or not yaw_ok(R_wo, T, palm_z).any():
            continue
        x = R_wo @ T[:3, 0]
        bins.setdefault(int((np.degrees(np.arctan2(x[1], x[0])) % 360) // 30), []).append(i)  # already best first
    out, k = [], 0
    while len(out) < N_TRY and any(k < len(v) for v in bins.values()):
        for b in sorted(bins):
            if k < len(bins[b]) and len(out) < N_TRY:
                out.append(bins[b][k])
        k += 1
    return out


def validate_one(job: tuple) -> dict:
    asset, root, out = job
    dst = Path(out) / "valid" / f"{asset}.json"
    if dst.exists():
        return json.load(open(dst))
    o = next(x for x in objects(Path(root)) if x["asset"] == asset)
    gf = Path(out) / "cloud" / f"grasp_{asset}.npz"
    if not gf.exists():
        return dict(asset=asset, error="no grasps")
    z = dict(np.load(gf))
    h = Hand(o)
    t0 = time.time()
    idx = candidates(h.rest_R, h.rest_p, z)
    trials = []
    for i in idx:
        r = h.trial(z["T_op"][i], z["f_open"], z["f_close"])
        palm_z = float((h.rest_R @ z["T_op"][i][:3, 3] + h.rest_p)[2])
        r.update(i=int(i), score=round(float(z["score"][i]), 3),
                 yaws=np.flatnonzero(yaw_ok(h.rest_R, z["T_op"][i], palm_z)).tolist())  # fmt: skip
        trials.append(r)
    res = dict(asset=asset, grasps=int(len(z["score"])), tried=len(idx), trials=trials,
               settle_tilt_deg=round(h.settle_tilt_deg, 1), wall_s=round(time.time() - t0, 1))  # fmt: skip
    (Path(out) / "valid").mkdir(exist_ok=True)
    tmp = dst.with_suffix(f".{os.getpid()}.tmp")
    json.dump(res, open(tmp, "w"))
    os.replace(tmp, dst)
    return res


def cmd_validate(a) -> None:
    jobs = [(o["asset"], a.objects, a.out) for o in objects(Path(a.objects))]
    if a.limit:
        jobs = jobs[: a.limit]
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(validate_one, jobs):
            tr = r.get("trials", [])
            print(json.dumps(dict(asset=r["asset"], tried=r.get("tried"), held=sum(t["held"] for t in tr),
                                  firm=sum(bool(t.get("firm")) for t in tr), wall_s=r.get("wall_s"),
                                  error=r.get("error"))), flush=True)  # fmt: skip


def cmd_summary(a) -> None:
    rows = []
    for f in sorted(glob.glob(str(Path(a.out) / "valid" / "*.json"))):
        r = json.load(open(f))
        tr = r.get("trials", [])
        cov = np.zeros(len(YAWS), bool)
        cov_firm = np.zeros(len(YAWS), bool)
        for t in tr:
            if t["held"]:
                cov[t["yaws"]] = True
                if t.get("firm"):
                    cov_firm[t["yaws"]] = True
        why: dict[str, int] = {}
        for t in tr:
            if not t["held"]:
                why[t["why"]] = why.get(t["why"], 0) + 1
        rows.append(dict(asset=r["asset"], tried=r.get("tried", 0), held=sum(t["held"] for t in tr),
                         firm=sum(bool(t.get("firm")) for t in tr), coverage=round(float(cov.mean()), 3),
                         coverage_firm=round(float(cov_firm.mean()), 3), tilt=r.get("settle_tilt_deg"), why=why))  # fmt: skip
    json.dump(rows, open(Path(a.out) / "summary.json", "w"), indent=1)
    for r in sorted(rows, key=lambda r: -r["coverage"]):
        print(json.dumps(r))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("clouds", "validate", "summary"))
    ap.add_argument("out")
    ap.add_argument("--objects", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dict(clouds=cmd_clouds, validate=cmd_validate, summary=cmd_summary)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
