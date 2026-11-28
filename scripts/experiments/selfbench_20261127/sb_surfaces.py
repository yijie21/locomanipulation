"""selfbench_20261127: the placement surfaces of a clean room stage (read only; downloaded data parsed with pxr).

    /venv/main/bin/python -I sb_surfaces.py <clean.usd> <out.json> --room NAME --furniture /World/a,/World/b,...

For each furniture prim: every visible mesh under it in world coordinates; its upward faces (normal z > 0.95) grouped by
height (1 cm bins, groups within 1.5 cm merged, at least 0.03 m^2). On a 1 cm grid over each group: the points under one of
its faces, and over each the free height up to the furniture's own next face (vertical rays on the grid; faces within
COPLANAR above the surface count as the surface, as shelf boards carry an overlaid glass or trim layer 2 mm up). Points with at
least MIN_CLEAR free form patches; every connected patch of at least MIN_AREA is a surface. Per surface: height, bounding
rectangle, area, free height above (min, median), the front (the rectangle side whose outward normal points most toward the
room's middle: where a robot stands and reaches in from), the room's other objects resting on it (bottom within 3 cm of the
surface, footprint overlapping) as occupied rectangles, and the patch's cells on the grid (for the placement sampler).
"""

import argparse
import json

import numpy as np
import trimesh
from pxr import Usd, UsdGeom
from scipy import ndimage

MIN_CLEAR = 0.08  # m
COPLANAR = 0.01  # m
MIN_AREA = 0.02  # m^2
GRID = 0.01  # m
SIDES = {"-x": np.array([-1, 0]), "+x": np.array([1, 0]), "-y": np.array([0, -1]), "+y": np.array([0, 1])}


def meshes_under(prim) -> trimesh.Trimesh | None:
    verts, faces, n0 = [], [], 0
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        m = UsdGeom.Mesh(p)
        pts, cnt, idx = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
        if pts is None or cnt is None or idx is None or len(pts) == 0:
            continue
        T = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
        P = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ T
        verts.append(P[:, :3])
        idx = np.asarray(idx, int)
        k = 0
        for c in cnt:
            for j in range(1, c - 1):
                faces.append((n0 + idx[k], n0 + idx[k + j], n0 + idx[k + j + 1]))
            k += c
        n0 += len(P)
    if not verts:
        return None
    return trimesh.Trimesh(np.concatenate(verts), np.array(faces), process=False)


def raster(tris: np.ndarray, xs: np.ndarray, ys: np.ndarray, z_above: float | None, up: np.ndarray | None = None):
    """Vertical rays on the grid xs x ys against triangles (n, 3, 3). z_above None: the grid points under any triangle
    (bool). Else: the lowest triangle height above z_above at each grid point (inf where none); with `up` (bool array of
    the grid's shape) also whether that lowest triangle faces up -- the ray starts inside a solid (2026-11-28: a shelf's
    vertical dividers stand on the board, so the first face over their foot is their own top, 1.5 m up)."""
    cov = np.zeros((len(xs), len(ys)), bool)
    zb = np.full((len(xs), len(ys)), np.inf)
    for t in tris:
        a, b, c = t
        lo, hi = t[:, :2].min(0), t[:, :2].max(0)
        i0, i1 = np.searchsorted(xs, lo[0]), np.searchsorted(xs, hi[0], side="right")
        j0, j1 = np.searchsorted(ys, lo[1]), np.searchsorted(ys, hi[1], side="right")
        if i0 >= i1 or j0 >= j1:
            continue
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1], indexing="ij")
        l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d
        l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if not inside.any():
            continue
        if z_above is None:
            cov[i0:i1, j0:j1] |= inside
        else:
            z = l1 * a[2] + l2 * b[2] + l3 * c[2]
            sub = zb[i0:i1, j0:j1]
            ok = inside & (z > z_above) & (z < sub)
            sub[ok] = z[ok]
            if up is not None:
                up[i0:i1, j0:j1][ok] = float(np.cross(b - a, c - a)[2]) > 0
    return cov if z_above is None else zb


def bbox(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    return (None, None) if r.IsEmpty() else (np.array(r.GetMin()), np.array(r.GetMax()))


def patch(xs, ys, mask, clear, z, prim, room_mid, others) -> dict:
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    px, py = X[mask], Y[mask]
    rect = [
        float(px.min() - GRID / 2),
        float(py.min() - GRID / 2),
        float(px.max() + GRID / 2),
        float(py.max() + GRID / 2),
    ]
    c = clear[mask]
    c = c[np.isfinite(c)]
    to_mid = np.asarray(room_mid[:2]) - np.array([(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2])
    front = max(SIDES, key=lambda s: float(SIDES[s] @ to_mid))
    occ = []
    for name, (olo, ohi) in others.items():
        if abs(olo[2] - z) < 0.03 and olo[0] < rect[2] and ohi[0] > rect[0] and olo[1] < rect[3] and ohi[1] > rect[1]:
            occ.append(
                dict(
                    prim=name,
                    rect=[round(float(v), 3) for v in (olo[0], olo[1], ohi[0], ohi[1])],
                    top=round(float(ohi[2]), 3),
                )
            )
    return dict(furniture=prim.GetPath().pathString, z=round(z, 3), rect=[round(v, 3) for v in rect],
                area_m2=round(float(mask.sum() * GRID * GRID), 3), clear_min=round(float(c.min()), 3) if len(c) else None,
                clear_median=round(float(np.median(c)), 3) if len(c) else None, front=front, occupied=occ,
                mask=dict(x0=float(xs[0]), y0=float(ys[0]), grid=GRID, shape=list(mask.shape),
                          cells=np.flatnonzero(mask.ravel()).tolist(),
                          clear_cm=np.round(100 * np.minimum(clear[mask], 9.0)).astype(int).tolist()))  # fmt: skip


def surfaces_of(prim, room_mid, others) -> list:
    tm = meshes_under(prim)
    if tm is None:
        return []
    up = np.flatnonzero(tm.face_normals[:, 2] > 0.95)
    if len(up) == 0:
        return []
    zf = tm.triangles_center[up, 2]
    order = np.argsort(zf)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if zf[i] - zf[cur[-1]] < 0.015:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    allt = tm.triangles
    out = []
    for g in groups:
        fi = up[g]
        if float(tm.area_faces[fi].sum()) < 0.03:
            continue
        z = float(np.median(tm.triangles_center[fi, 2]))
        ft = tm.triangles[fi]
        lo, hi = ft[:, :, :2].reshape(-1, 2).min(0), ft[:, :, :2].reshape(-1, 2).max(0)
        xs, ys = np.arange(lo[0] + GRID / 2, hi[0], GRID), np.arange(lo[1] + GRID / 2, hi[1], GRID)
        if len(xs) < 3 or len(ys) < 3:
            continue
        on = raster(ft, xs, ys, None)
        near = (allt[:, :, 0].max(1) >= lo[0]) & (allt[:, :, 0].min(1) <= hi[0])
        near &= (
            (allt[:, :, 1].max(1) >= lo[1]) & (allt[:, :, 1].min(1) <= hi[1]) & (allt[:, :, 2].max(1) > z + COPLANAR)
        )
        solid = np.zeros((len(xs), len(ys)), bool)
        zb = raster(allt[near], xs, ys, z + COPLANAR, solid)
        clear = np.where(on, np.minimum(zb - z, 9.0), np.nan)
        clear[solid & on] = 0.0  # inside a solid standing on the surface (a divider, a side panel)
        free = on & (np.nan_to_num(clear, nan=-1.0) >= MIN_CLEAR)
        lab, nl = ndimage.label(free)
        for k in range(1, nl + 1):
            mask = lab == k
            if mask.sum() * GRID * GRID >= MIN_AREA:
                out.append(patch(xs, ys, mask, clear, z, prim, room_mid, others))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("usd")
    ap.add_argument("out")
    ap.add_argument("--room", required=True)
    ap.add_argument("--furniture", required=True, help="comma-separated prim paths")
    a = ap.parse_args()
    st = Usd.Stage.Open(a.usd)
    lo, hi = bbox(st.GetPseudoRoot())
    mid = (lo + hi) / 2
    names = a.furniture.split(",")
    others = {}
    for p in st.GetPrimAtPath("/World").GetChildren():
        if p.GetPath().pathString in names:
            continue
        olo, ohi = bbox(p)
        if olo is not None and max(ohi - olo) < 1.5:
            others[p.GetPath().pathString] = (olo, ohi)
    res = []
    for name in names:
        f = st.GetPrimAtPath(name)
        if not f.IsValid():
            print(json.dumps(dict(error=f"no prim {name}")), flush=True)
            continue
        for s in surfaces_of(f, mid, others):
            s["id"] = (
                f"{a.room}/{f.GetName()}/z{round(100 * s['z'])}_x{round(100 * s['rect'][0])}y{round(100 * s['rect'][1])}"
            )
            res.append(s)
            print(json.dumps({k: v for k, v in s.items() if k != "mask"}), flush=True)
    json.dump(dict(room=a.room, usd=a.usd, room_mid=[round(float(v), 3) for v in mid], surfaces=res), open(a.out, "w"))


if __name__ == "__main__":
    main()
