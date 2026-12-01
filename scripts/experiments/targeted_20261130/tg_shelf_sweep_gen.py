"""targeted_20261130 round 2: the ShelfPick size sweep episodes (openings h+9/14/19/24 cm, lip 4 cm / none, 3 rows, 3 each; new seed, dev-style, written to episodes/sweep_ShelfPick.jsonl; a copy of tg_shelf_gen.py's draw). ShelfPick's episodes (the user's 11-30 spec), and each one's perfect-look files.

    $PY -I tg_shelf_gen.py [--out outputs/targeted_20261130/episodes]      (the sim venv's python: mujoco, trimesh, scipy)
-> {dev,test}_ShelfPick.jsonl; the grasp files <bench out>/cloud_truth/ShelfPick_L<row>_e<i>.npz, grasp_*.npz (dev only: the test
   files are written by the same call with TG_BENCH_OUT pointing at bench_test; nothing of the test split is run)

Episodes: 3 rows x {tight, loose}, dev 5 each (30), test 10 each (60); level = row (0 low / crouch, 1, 2), index within the row:
the tight ones first (dev 0-4, test 0-9), then the loose. Opening = the target's height + 9 cm (tight) or + 18 cm (loose), measured
at the front (floor to the lip's lower edge). The row's floor is the grasp height less half the object height (grasp heights
0.40 / 0.75 / 1.05 m). Target 15-22 cm deep (centre) in a random column, one or two distractors in the same cell with a gap of
3-6 cm, all from the Dex3-validated catalog (height 7-20 cm, footprint <= 11 cm) with grasps that pass pick.graspgen_candidates'
filter from the stance. Positions settled by MuJoCo for 1 s (moved < 1 cm, tilt < 5 deg), as sb_scene's settle.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent / "selfbench_20261127"), str(HERE.parent / "simple_eval_20261112")]
import sb_scene as SS  # noqa: E402
import tg_generate as TG  # noqa: E402
import tg_scene as TS  # noqa: E402

SB = REPO / "outputs" / "selfbench_20261127"
SR = REPO / "outputs" / "reachwm_20261030" / "simready"
SEEDS = dict(dev=20261130, test=20261201)
GRASP_Z = TS.SHELF["grasp_z"]
PER = dict(dev=5, test=10)
SHELF_CENTRE, FRONT = (2.12, 2.60), (0.0, 1.0)


def catalog() -> list:
    out = []
    for o in json.load(open(SB / "dex3" / "objects.json")):
        v = SB / "dex3" / "valid" / f"{o['asset']}.json"
        if not v.exists() or not (0.07 <= o["size"][2] <= 0.20 and max(o["size"][:2]) <= 0.11):
            continue
        if sum(bool(t["held"]) for t in json.load(open(v))["trials"]) >= 8:
            out.append(o)
    return out


def settle(e: dict) -> dict | None:
    """The episode's objects resting on the row floor: their poses after 1 s, or None if one moves / tilts."""
    spec = SS.plain_spec()
    prims, _ = TS.shelf(e)
    TS.add_prims(spec, prims)
    for nm, o in [("target", e["target"])] + [(f"d{k}", d) for k, d in enumerate(e["distractors"])]:
        meta = json.load(open(SR / "mj" / o["asset"] / "meta.json"))
        zmin = min(SS.read_obj(SR / "mj" / o["asset"] / p)[:, 2].min() for p in meta["pieces"])
        pos = np.array([o["xy"][0], o["xy"][1], e["row_floor"] + 0.002 - zmin])
        b = spec.worldbody.add_body(name=nm, pos=pos, quat=[math.cos(o["yaw"] / 2), 0, 0, math.sin(o["yaw"] / 2)])
        for i, p in enumerate(meta["pieces"]):
            spec.add_mesh(name=f"{nm}_c{i}", file=str(SR / "mj" / o["asset"] / p))
            b.add_geom(name=f"{nm}_g{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{nm}_c{i}", mass=float(meta["mass"]) / len(meta["pieces"]), **SS.OBJ)
        b.add_freejoint(name=f"{nm}_j")
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    p0 = {n: d.xpos[m.body(n).id].copy() for n in ["target"] + [f"d{k}" for k in range(len(e["distractors"]))]}
    for _ in range(int(1.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    rest = {}
    for n, p in p0.items():
        b = m.body(n).id
        tilt = math.degrees(math.acos(np.clip(d.xmat[b].reshape(3, 3)[2, 2], -1, 1)))
        if np.linalg.norm(d.xpos[b] - p) > 0.01 or tilt > 5.0:
            return None
        rest[n] = dict(pos=[round(float(v), 5) for v in d.xpos[b]], quat=[round(float(v), 6) for v in d.xquat[b]])
    return rest


def prep(e: dict, name: str, out: Path) -> int:
    """sb_prep's perfect look for the episode (pts, p_o; the validated grasps), and the count the stance's filter keeps."""
    dst = out / "cloud_truth"
    dst.mkdir(parents=True, exist_ok=True)
    asset = e["target"]["asset"]
    r = e["rest"]["target"]
    p = np.asarray(r["pos"], float)
    w, x, y, z = r["quat"]
    T_wb = np.eye(4)
    T_wb[:3, :3], T_wb[:3, 3] = Rotation.from_quat([x, y, z, w]).as_matrix(), p
    mesh = trimesh.load(SR / "mj" / asset / "all.obj", force="mesh")
    pts, _ = trimesh.sample.sample_surface(mesh, 3000, seed=0)
    pts = pts @ T_wb[:3, :3].T + p
    np.savez_compressed(dst / f"{name}.npz", pts=pts.astype(np.float32), p_o=p, R_o=np.eye(3))
    g = np.load(SB / "dex3" / "cloud" / f"grasp_{asset}.npz")
    held = [t for t in json.load(open(SB / "dex3" / "valid" / f"{asset}.json"))["trials"] if t["held"]]
    held.sort(key=lambda t: (not t.get("firm"), -t["score"]))
    T_wo = np.eye(4)
    T_wo[:3, 3] = p
    T_op = np.array([np.linalg.inv(T_wo) @ T_wb @ g["T_op"][t["i"]] for t in held])
    np.savez_compressed(dst / f"grasp_{name}.npz", T_op=T_op, score=np.array([t["score"] for t in held], np.float32), f_open=g["f_open"], f_close=g["f_close"])
    yaw = math.atan2(-FRONT[1], -FRONT[0])  # the stance's heading; pick.graspgen_candidates' filter
    ahead, left = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    support = np.percentile(pts[:, 2], 2)
    n = 0
    for T in T_op:
        Rw = (T_wo @ T)[:3, :3]
        roll = math.degrees(math.atan2(-Rw[2, 1], Rw[:, 1] @ left))
        n += bool(Rw[:, 0] @ ahead >= 0.7 and -30.0 <= roll <= 110.0 and (T_wo @ T)[2, 3] >= support + 0.06)
    return n


def sweep(out: Path, per: int = 3, extras=(0.09, 0.14, 0.19, 0.24), lips=(0.04, 0.0)) -> list:
    cat = catalog()
    rng = np.random.default_rng([20261202, 5])  # new seed: development episodes of the size sweep, not the test file
    f, c = np.array(FRONT), np.array(SHELF_CENTRE)
    uvec = np.array([-f[1], f[0]])
    eps, tries = [], 0
    bench = REPO / "outputs/targeted_20261130/bench_sweep"
    split = "sweep"
    for row in range(3):
        for ei, extra in enumerate(extras):
          for li, lp in enumerate(lips):
            for k in range(per):
                idx = (ei * len(lips) + li) * per + k
                while True:
                    tries += 1
                    o = cat[int(rng.integers(len(cat)))]
                    h = o["size"][2]
                    O = round(h + extra, 4)
                    nd = int(rng.integers(1, 3))
                    col = int(rng.integers(0, 3))
                    uc = (col - 1) * (0.28 + 0.02)
                    items = [dict(asset=o["asset"], type=o["type"], size=o["size"])]
                    for _ in range(nd):
                        q = cat[int(rng.integers(len(cat)))]
                        items.append(dict(asset=q["asset"], type=q["type"], size=q["size"]))
                    # a line of items across the cell, in a random order, gaps 3-6 cm; the target's place in it random
                    order = list(rng.permutation(len(items)))
                    widths = [max(it["size"][:2]) * 1.15 for it in items]
                    gaps = rng.uniform(0.03, 0.06, len(items) - 1)
                    total = sum(widths) + gaps.sum()
                    if total > 0.28 - 0.02:
                        continue
                    u0 = uc + rng.uniform(-(0.14 - total / 2 - 0.01), 0.14 - total / 2 - 0.01)
                    pos, u = {}, u0 - total / 2
                    for j, i_ in enumerate(order):
                        pos[i_] = u + widths[i_] / 2
                        u += widths[i_] + (gaps[j] if j < len(gaps) else 0.0)
                    dc = float(rng.uniform(0.15, 0.22))
                    if dc + max(items[0]["size"][:2]) / 2 > 0.31:
                        continue
                    row_floor = round(GRASP_Z[row] - h / 2, 4)
                    objs = []
                    for i_, it in enumerate(items):
                        v = dc if i_ == 0 else float(rng.uniform(0.12, 0.22))
                        if v + max(it["size"][:2]) / 2 > 0.31:
                            v = 0.31 - max(it["size"][:2]) / 2
                        xy = c + uvec * pos[i_] - f * v
                        objs.append(dict(asset=it["asset"], type=it["type"], size=it["size"], xy=xy.round(4).tolist(), yaw=round(float(rng.uniform(-math.pi, math.pi)), 4),
                                         edge_m=round(v, 3)))  # fmt: skip
                    e = dict(id=f"sp_{split}_{row}_{idx}", task="ShelfPick", level=row, index=idx, extra_m=extra, lip=lp, row=row, col=col, opening=O, row_floor=row_floor,
                             centre=list(SHELF_CENTRE), front=list(FRONT), target=objs[0], distractors=objs[1:], instruction=f"pick up the {objs[0]['type']}")  # fmt: skip
                    rest = settle(e)
                    if rest is None:
                        continue
                    e["rest"] = rest
                    n = prep(e, f"ShelfPick_L{row}_e{idx}", bench)
                    if n < 3:
                        continue
                    e["n_grasps"] = n
                    tip = np.array(objs[0]["xy"])
                    e["start"] = TG.start_for(rng, tip, f)
                    eps.append(e)
                    break
    print(split, len(eps), "episodes,", tries, "draws")
    return eps


def main() -> None:
    eps = sweep(REPO / "outputs/targeted_20261130/episodes")
    (REPO / "outputs/targeted_20261130/episodes/sweep_ShelfPick.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))


if __name__ == "__main__":
    main()
