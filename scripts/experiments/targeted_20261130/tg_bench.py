"""targeted_20261130: the three controlled scenes seen through simple_eval_20261112/episodes.py's interface, so simple_bench.py runs
them as the tasks PianoPress and ButtonPress (and ShelfPick, held: its spec is being redesigned).

    TG_SPLIT      dev (default) or test: which episode files (outputs/targeted_20261130/episodes/<split>_<task>.jsonl)
    TG_BENCH_OUT  the working folder (default outputs/targeted_20261130/bench_<split>): scene/<name>/, rows
The test split is generated and never run before its pre-registration.

build(ep): the robot, the floor (z 0) and the fixture's primitives (tg_scene.py), written as simple_bench's scene directory; info
carries what simple_bench reads (dir, start, target body, objects, tables, lift), the stance heading (`stand`), and for a press
task `press`: the key / button slide joints, the target, thresholds, the palm pose at the deepest point of the press (the
tip 1.5 cm past the surface, the hand's y along the push) and the pregrasp distance (the tip 5 cm before the surface).
Success is not the lift: simple_bench's press check reads the slide joints (target >= thr, no other >= thr).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
sys.path.insert(0, str(HERE.parent / "selfbench_20261127"))
import episodes as _EP  # noqa: E402
import sb_scene as SS  # noqa: E402  (selfbench_20261127's: the objects' mass and contact settings, mesh reading)
import tg_scene as TS  # noqa: E402

SPLIT = os.environ.get("TG_SPLIT", "dev")
O = REPO / "outputs" / "targeted_20261130"
OUT = Path(os.environ.get("TG_BENCH_OUT", O / f"bench_{SPLIT}"))
SIMPLE = _EP.SIMPLE
HEAD_CAM = _EP.HEAD_CAM
PRESS_TASKS = ("PianoPress", "ButtonPress")
SIMREADY = REPO / "outputs" / "reachwm_20261030" / "simready"
LIFT = 0.05  # ShelfPick: SelfBench's success, the target 5 cm over where it rested


def episodes(task: str) -> list[dict]:
    out = []
    for line in open(os.environ.get("TG_EPFILE") or O / "episodes" / f"{SPLIT}_{task}.jsonl"):  # TG_EPFILE: the round-2 size sweep's dev-style file
        e = json.loads(line)
        out.append(dict(task=task, level=str(e["level"]), index=e["index"], instruction=e["instruction"], tg=e))
    return out


def build_shelf(ep: dict, out: Path) -> dict:
    e = ep["tg"]
    spec = TS.robot_spec()
    prims, sh = TS.shelf(e)
    TS.add_prims(spec, prims)
    objs = {}
    for name, o in [("target", e["target"])] + [(f"d{k}", d) for k, d in enumerate(e["distractors"])]:
        meta = json.load(open(SIMREADY / "mj" / o["asset"] / "meta.json"))
        r = e["rest"][name]
        b = spec.worldbody.add_body(name=name, pos=r["pos"], quat=r["quat"])
        for i, p in enumerate(meta["pieces"]):
            nm = f"{name}_col{i}"
            spec.add_mesh(name=nm, file=str(SIMREADY / "mj" / o["asset"] / p))
            b.add_geom(name=nm, type=__import__("mujoco").mjtGeom.mjGEOM_MESH, meshname=nm, mass=float(meta["mass"]) / len(meta["pieces"]),
                       rgba=[0.9, 0.3, 0.2, 1] if name == "target" else [0.3, 0.5, 0.9, 1], **SS.OBJ)  # fmt: skip
        b.add_freejoint(name=f"{name}_joint")
        objs[name] = dict(body=name, asset=o["asset"], pos=r["pos"], quat=r["quat"])
    f = e["front"]
    gr = None
    if e.get("grasp") == "dex1_side":  # round 4: the analytic side grasp: along the shelf's inward normal, the jaw centre at the target's mid-height
        r0 = e["rest"]["target"]
        meta = json.load(open(SIMREADY / "mj" / e["target"]["asset"] / "meta.json"))
        zs = np.concatenate([SS.read_obj(SIMREADY / "mj" / e["target"]["asset"] / p_)[:, 2] for p_ in meta["pieces"]])
        zmid = r0["pos"][2] + 0.5 * (zs.max() + zs.min())  # the body at rest is upright (yaw only)
        x_ = np.array([-f[0], -f[1], 0.0])
        y_ = np.array([f[1], -f[0], 0.0])  # the jaw closes across the shelf (+ the world x for front +y); z = x cross y comes out up
        R_ = np.stack([x_, y_, np.cross(x_, y_)], 1)
        jaw = np.array([r0["pos"][0], r0["pos"][1], zmid])
        palm = jaw - R_ @ np.array([0.1515 - 0.0415, 0.0, 0.0])
        gr = dict(R=R_.tolist(), palm=palm.tolist(), p_o=palm.tolist(), pre=0.10, approach=x_.tolist(), hand="dex1", jaw_centre=jaw.tolist())
    info = dict(dir=str(out), lift=0.0, target="target", objects=objs, **({} if gr is None else dict(dex1_grasp=gr)), start=dict(xy=e["start"]["xy"], yaw=e["start"]["yaw"]),
                tables={"world": dict(top=e["row_floor"], furniture="shelf")}, specs=prims, shelf=sh,
                stand=dict(yaw=math.atan2(-f[1], -f[0]), front=f, edge_m=e["target"]["edge_m"]), sb_id=e["id"])  # fmt: skip
    _EP.write_scene(spec, out, dict(surfaces={}, objects={}, simple=info, targeted=info))
    return info


def build(ep: dict, out: Path | None = None) -> dict:
    e = ep["tg"]
    out = out or OUT / "scene" / f"{ep['task']}_L{ep['level']}_e{ep['index']}"
    out.mkdir(parents=True, exist_ok=True)
    if ep["task"] == "ShelfPick":
        return build_shelf(ep, out)
    spec = TS.robot_spec()
    prims, press = (TS.piano if ep["task"] == "PianoPress" else TS.buttons)(e)
    TS.add_prims(spec, prims)
    pi = TS.press_info(press, e)
    f = e["front"]
    tgt = press["joints"][press["target"]]
    top = float(press["tip_top"][2]) if press["kind"] == "piano" else 0.0
    press.update(hand=TS.HAND, R=pi["R"].tolist(), palm=pi["palm"].tolist(), tip_deep=pi["tip_deep"].tolist(), p_o=pi["palm"].tolist(),
                 jnames=[f"tg_{k}_slide" for k in press["joints"]], tip_off=TS.TIP_OFF.tolist())  # fmt: skip
    if TS.HAND == "dex1":
        press["approach"] = press["push"]  # the Dex1 pushes along its x, not its y
    info = dict(dir=str(out), lift=0.0, target=tgt, objects=dict(target=dict(body=tgt, asset=press["kind"])), start=dict(xy=e["start"]["xy"], yaw=e["start"]["yaw"]),
                tables={"world": dict(top=top, furniture=press["kind"])}, press=press, specs=prims,
                stand=dict(yaw=math.atan2(-f[1], -f[0]), front=f, edge_m=0.05 if press["kind"] == "piano" else 0.0), sb_id=e["id"])  # fmt: skip
    _EP.write_scene(spec, out, dict(surfaces={}, objects={}, simple=info, targeted=info))
    return info


def pull_objects(m, d, info) -> None:  # no pseudo-gravity
    return None


def lifted(task: str, z0: float, z: float) -> bool:  # ShelfPick: SelfBench's success; not a press task's (simple_bench's press check)
    return task == "ShelfPick" and z - z0 >= LIFT
