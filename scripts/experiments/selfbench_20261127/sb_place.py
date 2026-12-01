"""selfbench_20261127: episodes of the self-built benchmark (placements and robot starts), from the detected surfaces.

    python3 sb_place.py --surfaces <dir> --objects <simready dir> --dex3 <sb_dex3 out> --out <episodes.jsonl> --n 60 --seed0 S [--report]

Per episode (default_rng(seed)): a height band (low / midlow / midhigh, in turn), a surface of that band from the curated list
(USABLE), a target object that fits the surface (height under the free height less 3 cm, footprint at most 12 cm, narrow
side at most 9 cm, in the Dex3 catalog of sb_dex3.py: stands upright, a validated grasp at >= COVER of its yaws), its place (inside the surface by its radius
plus 1 cm, off the occupied rectangles by 2 cm, its centre 6-22 cm in from the front edge), 1-3 distractors beside it
along the front edge, 3-6 cm apart edge to edge (2 cm back or forward at random), and a robot start on the room's free
floor (0.35 m from every obstacle, in the floor region in front of the surface) 1.2-2.5 m from the target, within 35 deg
of the surface's front direction, its heading at the target +- 30 deg, with a straight walk on free floor to the stand
0.45 m out from the front edge (no walking around furniture). The start must see the target: the target's top
within the head camera's view with margins (camera 1.25 m over the floor, pitched down 47.6 deg, 77.6 x 110 deg field;
elevation between -80 and -12 deg, azimuth within 45 deg), for the "one look" rule. A draw that fails any rule is redrawn
(at most 200 tries per episode, then the band is reported as short).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

BANDS = {"midlow": (0.30, 0.65), "midhigh": (0.65, 0.95)}  # 2026-11-28 (user): no low band -- ScaleBFM's hand cannot get
# down to the bookshelves' bottom shelf (0.14 m), 27 cm short on every development episode  # by surface height, m (user 2026-11-27:
# no high band -- the G1 head camera, pitched down 47.6 deg, cannot see a surface over about 1 m from any start)
USABLE = {  # curated: open surfaces only (no closed door or drawer in front); the fridge's doors are opened at build time
    "livingroom": {"model_bookshelf": (0.49, 0.70), "model_bookshelf_anti": (0.49, 0.70),
                   "model_BigTable": (0.50,), "model_SmallTable": (0.60,), "model_SmallTable_01": (0.60,), "model_TVCabinet": (0.48,)},
    "kitchen": {"model_largecabinet": (0.85,)}  # 2026-11-28 (user): no fridge -- its open doors stand in the walk to it,
}  # fmt: skip
NEEDS = {"model_fridge": "doors open"}  # by furniture; plus the bookshelves' bottom shelf, behind two lattice doors


def needs_of(name: str, z: float) -> str | None:
    if name.startswith("model_bookshelf") and z < 0.30:
        return "doors open"
    return NEEDS.get(name)


CAM_H, CAM_PITCH, ELEV, AZIM = 1.25, 47.6, (-80.0, -12.0), 45.0
ROBOT_R, COVER, TILT_MAX, SETTLE_MAX = 0.35, 0.75, 10.0, 0.01
FRONT = {"-x": (-1.0, 0.0), "+x": (1.0, 0.0), "-y": (0.0, -1.0), "+y": (0.0, 1.0)}


def objects(root: Path, dex3: Path) -> list:
    """The Dex3 catalog (sb_dex3.py summary): upright-stable objects with a validated grasp at >= COVER of their yaws."""
    cover = {r["asset"]: r["coverage"] for r in json.load(open(dex3 / "summary.json"))}
    out = []
    for b in json.load(open(dex3 / "objects.json")):
        if b["settle_tilt_deg"] > TILT_MAX or b["settle_moved_m"] > SETTLE_MAX or cover.get(b["asset"], 0.0) < COVER:
            continue
        meta = json.load(open(root / "mj" / b["asset"] / "meta.json"))
        sx, sy, sz = meta["size_m"]
        if max(sx, sy) <= 0.12 and min(sx, sy) <= 0.09:
            out.append(dict(asset=b["asset"], type=meta["type"], size=[sx, sy, sz], r=0.5 * math.hypot(sx, sy),
                            mass=meta["mass"]))  # fmt: skip
    return out


def surfaces(sdir: Path) -> dict:
    out = {b: [] for b in BANDS}
    for room, furn in USABLE.items():
        d = json.load(open(sdir / f"{room}.json"))
        floor = np.load(sdir / f"floor_{room}.npz")
        for s in d["surfaces"]:
            name = s["furniture"].split("/")[-1]
            if name not in furn or not any(abs(s["z"] - z) < 0.02 for z in furn[name]) or s["area_m2"] < 0.04:
                continue
            band = next(b for b, (lo, hi) in BANDS.items() if lo <= s["z"] < hi)
            s.update(room=room, name=name, needs=needs_of(name, s["z"]), floor=floor, room_mid=d["room_mid"])
            out[band].append(s)
    return out


def free_floor(fl) -> tuple:
    occ = fl["occupied"]
    clear = ndimage.distance_transform_edt(~occ) * float(fl["grid"])
    return clear >= ROBOT_R, float(fl["x0"]), float(fl["y0"]), float(fl["grid"])


def cell_of(xy, x0, y0, g, shape):
    i, j = int((xy[0] - x0) / g), int((xy[1] - y0) / g)
    return (i, j) if 0 <= i < shape[0] and 0 <= j < shape[1] else None


def prepare(s) -> None:
    """Per surface, once: its mask, the free floor, and for every cell its local front -- of the four directions, the
    one whose patch edge is nearest among those with free floor 0.5 m past the edge -- and that edge distance (m)."""
    if "cells_front" in s:
        return
    m = s["mask"]
    mask = np.zeros(m["shape"], bool).ravel()
    mask[m["cells"]] = True
    mask = mask.reshape(m["shape"])
    free, fx0, fy0, g = free_floor(s["floor"])
    lab, _ = ndimage.label(free)
    # the room's own floor: the free region nearest the middle of the room's bounding box (not a strip behind a wall or
    # beyond a glass partition, which can be the larger region)
    fi, fj = np.nonzero(free)
    mi, mj = (s["room_mid"][0] - fx0) / g, (s["room_mid"][1] - fy0) / g
    k0 = int(np.argmin((fi - mi) ** 2 + (fj - mj) ** 2))
    room_label = int(lab[fi[k0], fj[k0]])
    lab = np.where(lab == room_label, lab, 0)
    run = {}  # cells to the patch edge going each way
    for name, (dx, dy) in FRONT.items():
        r = np.zeros(mask.shape, int)
        it_i = range(mask.shape[0]) if dx <= 0 else range(mask.shape[0] - 1, -1, -1)
        it_j = range(mask.shape[1]) if dy <= 0 else range(mask.shape[1] - 1, -1, -1)
        if dx:
            prev = np.zeros(mask.shape[1], int)
            for i in it_i:
                prev = np.where(mask[i], prev + 1, 0)
                r[i] = prev
        else:
            prev = np.zeros(mask.shape[0], int)
            for j in it_j:
                prev = np.where(mask[:, j], prev + 1, 0)
                r[:, j] = prev
        run[name] = r
    ii, jj = np.nonzero(mask)
    xs, ys = m["x0"] + ii * m["grid"], m["y0"] + jj * m["grid"]
    best_e = np.full(len(ii), np.inf)
    best_d = np.full(len(ii), -1)
    names = list(FRONT)
    for k, name in enumerate(names):
        e = run[name][ii, jj] * m["grid"]
        dx, dy = FRONT[name]
        for q in range(len(ii)):
            if e[q] >= best_e[q]:
                continue
            c = cell_of((xs[q] + dx * (e[q] + 0.5), ys[q] + dy * (e[q] + 0.5)), fx0, fy0, g, free.shape)
            if c is not None and lab[c] > 0:
                best_e[q], best_d[q] = e[q], k
    clear = np.zeros(mask.shape)
    clear.ravel()[m["cells"]] = np.asarray(m["clear_cm"], float) / 100
    s.update(_mask=mask, _clear=clear, _free=(free, lab, fx0, fy0, g), cells_front=(ii, jj, best_e, best_d))


def place_on(s, rng, r, h):
    """A point whose disc of radius r lies inside the patch with at least h + 3 cm free over all of it, 6-22 cm in from its
    local front edge -> (xy, n, edge, inside)."""
    prepare(s)
    m = s["mask"]
    inside = ndimage.distance_transform_edt(s["_mask"]) * m["grid"] >= r + 0.01
    rc = int(np.ceil(r / m["grid"]))
    yy, xx = np.mgrid[-rc : rc + 1, -rc : rc + 1]
    low = ndimage.minimum_filter(
        np.where(s["_mask"], s["_clear"], 0.0), footprint=xx**2 + yy**2 <= rc**2, mode="constant"
    )
    inside &= low >= h + 0.03
    ii, jj, e, d = s["cells_front"]
    ok = inside[ii, jj] & (d >= 0) & (e >= 0.06) & (e <= 0.22)
    if not ok.any():
        return None
    k = rng.choice(np.flatnonzero(ok))
    xy = np.array([m["x0"] + ii[k] * m["grid"], m["y0"] + jj[k] * m["grid"]])
    return xy, np.array(FRONT[list(FRONT)[d[k]]]), float(e[k]), inside


def ok_spot(s, xy, r, inside, placed) -> bool:
    m = s["mask"]
    i, j = int(round((xy[0] - m["x0"]) / m["grid"])), int(round((xy[1] - m["y0"]) / m["grid"]))
    if not (0 <= i < inside.shape[0] and 0 <= j < inside.shape[1]) or not inside[i, j]:
        return False
    return all(np.linalg.norm(xy - p) >= r + q for p, q in placed)


def near_rect(xy, rect, d) -> bool:
    x0, y0, x1, y1 = rect
    return math.hypot(max(x0 - xy[0], 0, xy[0] - x1), max(y0 - xy[1], 0, xy[1] - y1)) <= d


def visible(start, yaw, target_xyz) -> bool:
    d = np.asarray(target_xyz[:2]) - np.asarray(start)
    dist = float(np.linalg.norm(d))
    elev = math.degrees(math.atan2(target_xyz[2] - CAM_H, dist))
    az = math.degrees((math.atan2(d[1], d[0]) - yaw + math.pi) % (2 * math.pi) - math.pi)
    return ELEV[0] <= elev <= ELEV[1] and abs(az) <= AZIM


def episode(rng, band, surfs, objs) -> dict | None:
    for _ in range(200):
        s = surfs[band][rng.integers(len(surfs[band]))]
        fit = [o for o in objs if o["size"][2] <= min(s["clear_median"] - 0.03, 0.25)]
        if not fit:
            continue
        tgt = fit[rng.integers(len(fit))]
        got = place_on(s, rng, tgt["r"], tgt["size"][2])
        if got is None:
            continue
        xy, n, edge, inside = got
        placed = [(xy, tgt["r"])]
        tang = np.array([-n[1], n[0]])
        dis = []
        for _k in range(int(rng.integers(1, 4))):
            for _try in range(8):
                o = fit[rng.integers(len(fit))]
                side = 1 if rng.random() < 0.5 else -1
                gap = rng.uniform(0.03, 0.06)
                p = xy + side * tang * (tgt["r"] + gap + o["r"]) + n * rng.uniform(-0.02, 0.02)
                if ok_spot(s, p, o["r"], inside, placed):
                    placed.append((p, o["r"]))
                    dis.append(
                        dict(
                            asset=o["asset"],
                            xy=p.round(4).tolist(),
                            yaw=float(rng.uniform(-math.pi, math.pi)),
                            gap_m=round(gap, 3),
                            size=[round(v, 4) for v in o["size"]],
                        )
                    )
                    break
        if not dis:
            continue
        free, lab, fx0, fy0, g = s["_free"]
        front_cell = cell_of(xy + n * (edge + 0.5), fx0, fy0, g, free.shape)
        if front_cell is None or lab[front_cell] == 0:
            continue
        top = np.r_[xy, s["z"] + tgt["size"][2]]
        for _t in range(40):
            dist, phi = rng.uniform(1.2, 2.5), math.radians(rng.uniform(-35, 35))
            dirv = np.array([n[0] * math.cos(phi) - n[1] * math.sin(phi), n[0] * math.sin(phi) + n[1] * math.cos(phi)])
            st = xy + dist * dirv
            c = cell_of(st, fx0, fy0, g, free.shape)
            if c is None or lab[c] != lab[front_cell]:
                continue
            stand = xy + n * (
                edge + 0.45
            )  # where the robot will stop: the walk there must be a straight line on free floor
            line = [cell_of(st + (stand - st) * u, fx0, fy0, g, free.shape) for u in np.linspace(0, 1, 40)]
            if any(q is None or not free[q] for q in line):
                continue
            yaw = math.atan2(xy[1] - st[1], xy[0] - st[0]) + math.radians(rng.uniform(-30, 30))
            if visible(st, yaw, top):
                return dict(band=band, room=s["room"], surface=s["id"], surface_z=s["z"], needs=s["needs"], front=[float(v) for v in n],
                            remove=[o["prim"] for o in s["occupied"] if near_rect(xy, o["rect"], 0.25)],
                            target=dict(asset=tgt["asset"], type=tgt["type"], xy=xy.round(4).tolist(), yaw=float(rng.uniform(-math.pi, math.pi)),
                                        size=[round(v, 4) for v in tgt["size"]], edge_m=round(float(edge), 3)),
                            distractors=dis, start=dict(xy=st.round(3).tolist(), yaw=round(yaw, 4), dist_m=round(float(dist), 3)))  # fmt: skip
    return None


def support_z(tris: np.ndarray, xy, r: float, z0: float) -> float:
    """The highest upward face under an object's footprint (its centre and 8 points at 0.6 r), from 3 cm below to 1 cm
    above the detected surface height z0; z0 if none. 2026-11-28: the fridge's detected height (a group's median) mixed
    its board, 0.738 m, with the lip in front, 0.752 m, and every object placed there dropped 1.4 cm in MuJoCo."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    nz = np.cross(b - a, c - a)[:, 2]
    keep = nz > 0
    a, b, c = a[keep], b[keep], c[keep]
    d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    pts = [np.asarray(xy, float)] + [np.asarray(xy) + 0.6 * r * np.array([math.cos(t), math.sin(t)]) for t in np.arange(8) * math.pi / 4]
    best = -np.inf
    for x, y in pts:
        with np.errstate(divide="ignore", invalid="ignore"):
            l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / d
            l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / d
        l3 = 1 - l1 - l2
        hit = (np.abs(d) > 1e-12) & (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        z = l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2]
        z = z[hit & (z > z0 - 0.03) & (z < z0 + 0.01)]
        if len(z):
            best = max(best, float(z.max()))
    return round(best, 4) if np.isfinite(best) else z0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--surfaces", type=Path, required=True)
    ap.add_argument("--objects", type=Path, required=True)
    ap.add_argument("--dex3", type=Path, required=True, help="sb_dex3.py output (objects.json, summary.json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed0", type=int, required=True)
    ap.add_argument("--mjroom", type=Path, help="sb_mjroom.py output: each object's support height from the raw mesh")
    a = ap.parse_args()
    raw: dict = {}
    objs, surfs = objects(a.objects, a.dex3), surfaces(a.surfaces)
    print(f"{len(objs)} objects; surfaces per band: " + ", ".join(f"{b} {len(v)}" for b, v in surfs.items()))
    short = {b: 0 for b in BANDS}
    with open(a.out, "w") as f:
        for i in range(a.n):
            band = list(BANDS)[i % len(BANDS)]
            seed = a.seed0 + i
            if not surfs[band]:
                short[band] += 1
                continue
            e = episode(np.random.default_rng(seed), band, surfs, objs)
            if e is None:
                short[band] += 1
                continue
            e.update(id=f"sb_{seed}", seed=seed)
            if a.mjroom:
                part = "World_" + e["surface"].split("/")[1]
                if part not in raw:
                    raw[part] = np.load(a.mjroom / e["room"] / "raw" / f"{part}.npy").astype(float)
                for o in [e["target"]] + e["distractors"]:
                    o["z"] = support_z(raw[part], o["xy"], 0.5 * math.hypot(*o["size"][:2]), e["surface_z"])
            f.write(json.dumps(e) + "\n")
    print("episodes written; short per band (no valid draw in 200 tries):", short)


if __name__ == "__main__":
    main()
