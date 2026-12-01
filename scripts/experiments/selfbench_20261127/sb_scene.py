"""selfbench_20261127: an episode's MuJoCo scene (the benchmark's physics), and the check that its objects rest where placed.

    PY=<the sim venv's python>
    $PY -I sb_scene.py settle <episodes.jsonl> <out dir> --mjroom <dir> --objects <simready root> --floors <dir> [--limit N]
    $PY -I sb_scene.py build  <episodes.jsonl> <episode id> <scene dir> --mjroom ... --objects ... --floors ...

The scene: SIMPLE's robot (episodes.py robot_spec: G1 with Dex3, its solver and hand contacts, head camera; `settle` leaves
it out), its ground plane moved to the room's floor height; the room's parts from sb_mjroom.py as static geoms (world
coordinates), less the decor the episode clears ("remove"); for "doors open", the doors of the surface's furniture turned
to their open angle about their hinge (sb_mjroom: 90 % of the widest limit, as sb_isaac.open_doors draws them), locked
open (static, as the design says: opening doors is not part of the task). Room contacts are SIMPLE's table's (condim 6,
friction 2 / 0.04 / 0.0005, priority 10). The target and its distractors: their CoACD pieces (mj/<asset>/col_*.obj), their
own mass, SIMPLE's object contacts (condim 4, friction 0.8 / 0.05 / 0.005, solref 0.005 / 2), normal gravity, resting
as sb_place puts them (box centre over xy, turned by yaw, bottom 2 mm over the surface).
`settle`: per episode, the room and the objects alone for SETTLE_S; an object passes if it started at most PEN_MM inside
anything, then moved < MOVE_M and tilted < TILT_DEG. Each object's pose after it (MuJoCo body frame: the box centre) is
recorded: the episode's start state when the episode is kept (sb_select.py; 2026-11-28 user: physics decides).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
import episodes as EP  # noqa: E402

SETTLE_S, MOVE_M, TILT_DEG, PEN_MM = 1.0, 0.01, 5.0, 3.0
ROOM = dict(condim=6, friction=[2.0, 0.04, 0.0005], priority=10)
OBJ = dict(condim=4, friction=[0.8, 0.05, 0.005], solref=[0.005, 2])


def read_obj(path: Path) -> np.ndarray:
    return np.array([[float(x) for x in ln.split()[1:4]] for ln in open(path) if ln.startswith("v ")])


def write_obj(path: Path, v: np.ndarray, faces: list[str]) -> None:
    with open(path, "w") as fh:
        fh.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in v)
        fh.writelines(faces)


def rot(axis, deg: float) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


def door_open_pieces(room: Path, part: dict) -> list[Path]:
    """The door's pieces turned open about its hinge, written once under col_open/."""
    dst = room / "col_open" / part["name"]
    files = [dst / f for f in part["col"]["pieces"]]
    if all(f.exists() for f in files):
        return files
    dst.mkdir(parents=True, exist_ok=True)
    R, c = rot(part["door"]["axis"], part["door"]["open_deg"]), np.asarray(part["door"]["anchor"], float)
    for f in part["col"]["pieces"]:
        src = room / "col" / part["name"] / f
        write_obj(dst / f, (read_obj(src) - c) @ R.T + c, [ln for ln in open(src) if ln.startswith("f ")])
    return files


def plain_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 2
    spec.option.timestep = 0.005
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1],
                            friction=[1.0, 0.005, 0.0001])  # fmt: skip
    return spec


def object_rest(o: dict, surface_z: float, root: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    meta = json.load(open(root / "mj" / o["asset"] / "meta.json"))
    zmin = min(read_obj(root / "mj" / o["asset"] / p)[:, 2].min() for p in meta["pieces"])
    pos = np.array([o["xy"][0], o["xy"][1], surface_z + 0.002 - zmin])
    quat = np.array([math.cos(o["yaw"] / 2), 0.0, 0.0, math.sin(o["yaw"] / 2)])
    return pos, quat, meta


def build_spec(e: dict, a, robot: bool = True) -> tuple[mujoco.MjSpec, dict]:
    """With the robot, the whole scene is moved down by the room's floor height so that its floor lies at z 0, where
    Motor.reset stands the robot (feet 5 mm over z 0; the kitchen's floor is at 0.05 m): the room in a static body at
    -floor_z, the objects' poses lowered as much; info["z_shift"] says by how much (the Isaac films add it back).
    The objects rest at the episode's settled poses (sb_select.py "rest") when it has them, else as sb_place put them."""
    room = Path(a.mjroom) / e["room"]
    fz = float(np.load(Path(a.floors) / f"floor_{e['room']}.npz")["floor_z"])
    shift = -fz if robot else 0.0
    spec = EP.robot_spec() if robot else plain_spec()
    spec.geom("ground").pos = [0.0, 0.0, fz + shift]
    w = spec.worldbody.add_body(name="room", pos=[0.0, 0.0, shift]) if robot else spec.worldbody  # one static body
    furniture = "/World/" + e["surface"].split("/")[1]
    removed = set(e.get("remove", []))
    opened = 0
    for part in json.load(open(room / "parts.json"))["parts"]:
        if part["top"] in removed:
            continue
        files = [room / "col" / part["name"] / f for f in part["col"]["pieces"]]
        if part["kind"] == "door" and e.get("needs") == "doors open" and part["top"] == furniture:
            files = door_open_pieces(room, part)
            opened += 1
        for k, f in enumerate(files):
            nm = f"room_{part['name']}_{k}"
            spec.add_mesh(name=nm, file=str(f))
            w.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=nm, group=3, rgba=[0.6, 0.55, 0.5, 1], **ROOM)
    objs = {}
    for name, o in [("target", e["target"])] + [(f"d{k}", d) for k, d in enumerate(e["distractors"])]:
        pos, quat, meta = object_rest(o, o.get("z", e["surface_z"]), Path(a.objects))
        if e.get("rest", {}).get(name):  # the settled pose (the episode's start state)
            pos, quat = np.asarray(e["rest"][name]["pos"], float), np.asarray(e["rest"][name]["quat"], float)
        pos = pos + np.array([0.0, 0.0, shift])
        b = spec.worldbody.add_body(name=name, pos=pos, quat=quat)
        for i, p in enumerate(meta["pieces"]):
            nm = f"{name}_col{i}"
            spec.add_mesh(name=nm, file=str(Path(a.objects) / "mj" / o["asset"] / p))
            b.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=nm, mass=float(meta["mass"]) / len(meta["pieces"]),
                       rgba=[0.9, 0.3, 0.2, 1] if name == "target" else [0.3, 0.5, 0.9, 1], **OBJ)  # fmt: skip
        b.add_freejoint(name=f"{name}_joint")
        objs[name] = dict(body=name, asset=o["asset"], pos=pos.tolist(), quat=quat.tolist())
    info = dict(episode=e["id"], room=e["room"], floor_z=fz, z_shift=shift, start=dict(xy=e["start"]["xy"], yaw=e["start"]["yaw"]),
                target="target", objects=objs, doors_opened=opened, surface=e["surface"], surface_z=e["surface_z"] + shift)  # fmt: skip
    return spec, info


def cmd_build(a) -> None:
    e = next(json.loads(line) for line in open(a.episodes) if json.loads(line)["id"] == a.episode)
    spec, info = build_spec(e, a, robot=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info["dir"] = str(out)
    EP.write_scene(spec, out, dict(surfaces={}, objects={}, simple=info, selfbench=info))
    print(json.dumps(dict(scene=str(out), geoms=len(spec.geoms), meshes=len(spec.meshes))))


def cmd_settle(a) -> None:
    eps = [json.loads(line) for line in open(a.episodes)]
    if a.limit:
        eps = eps[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for e in eps:
        t0 = time.time()
        spec, info = build_spec(e, a, robot=False)
        m = spec.compile()
        t_compile = time.time() - t0
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        pen = {}
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            for b in (b1, b2):
                n = m.body(b).name
                if n in info["objects"]:
                    pen[n] = min(pen.get(n, 0.0), float(c.dist))
        p0 = {n: d.xpos[m.body(n).id].copy() for n in info["objects"]}
        t1 = time.time()
        for _ in range(int(SETTLE_S / m.opt.timestep)):
            mujoco.mj_step(m, d)
        t_sim = time.time() - t1
        res = {}
        for n in info["objects"]:
            b = m.body(n).id
            moved = float(np.linalg.norm(d.xpos[b] - p0[n]))
            tilt = float(np.degrees(np.arccos(np.clip(d.xmat[b].reshape(3, 3)[2, 2], -1, 1))))
            pen_mm = -1000 * pen.get(n, 0.0)
            res[n] = dict(moved_cm=round(100 * moved, 2), tilt_deg=round(tilt, 1), pen_mm=round(pen_mm, 1),
                          ok=bool(moved < MOVE_M and tilt < TILT_DEG and pen_mm <= PEN_MM),
                          pos=[round(float(v), 5) for v in d.xpos[b]], quat=[round(float(v), 6) for v in d.xquat[b]])  # fmt: skip
        r = dict(id=e["id"], band=e["band"], surface=e["surface"], doors=info["doors_opened"], geoms=m.ngeom,
                 compile_s=round(t_compile, 1), sim_rt=round(SETTLE_S / t_sim, 2), target_ok=res["target"]["ok"],
                 all_ok=all(v["ok"] for v in res.values()), objects=res)  # fmt: skip
        rows.append(r)
        print(json.dumps(r), flush=True)
    json.dump(rows, open(out / "settle.json", "w"), indent=1)
    by = {}
    for r in rows:
        by.setdefault(r["band"], [0, 0, 0])
        by[r["band"]][0] += 1
        by[r["band"]][1] += r["target_ok"]
        by[r["band"]][2] += r["all_ok"]
    print(json.dumps(dict(summary={k: dict(n=v[0], target_rests=v[1], all_rest=v[2]) for k, v in by.items()})))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "settle"))
    ap.add_argument("episodes")
    ap.add_argument("rest", nargs="+")
    ap.add_argument("--mjroom", required=True)
    ap.add_argument("--objects", required=True)
    ap.add_argument("--floors", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "build":
        a.episode, a.out = a.rest
        cmd_build(a)
    else:
        (a.out,) = a.rest
        cmd_settle(a)


if __name__ == "__main__":
    main()
