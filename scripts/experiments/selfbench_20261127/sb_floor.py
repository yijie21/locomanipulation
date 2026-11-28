"""selfbench_20261127: the floor a robot can stand on in a clean room stage (read only; pxr).

    /venv/main/bin/python -I sb_floor.py <clean.usd> <out.npz> [--grid 0.05] [--zlo 0.05] [--zhi 1.8]

Every visible mesh of the stage; each triangle that reaches into [zlo, zhi] over the floor marks the grid cells under its
xy bounding box as occupied (conservative: walls are vertical triangles, whose projection is a line, and a box keeps them).
The floor height is the lowest large upward patch. Saved: occupied (bool, x by y), x0, y0, grid, floor_z.
"""

import argparse

import numpy as np
from pxr import Usd, UsdGeom


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("usd")
    ap.add_argument("out")
    ap.add_argument("--grid", type=float, default=0.05)
    ap.add_argument("--zlo", type=float, default=0.05)
    ap.add_argument("--zhi", type=float, default=1.8)
    a = ap.parse_args()
    st = Usd.Stage.Open(a.usd)
    boxes = []  # per triangle: xmin, ymin, xmax, ymax, zmin, zmax
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        m = UsdGeom.Mesh(p)
        pts, cnt, idx = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
        if pts is None or cnt is None or idx is None or len(pts) == 0:
            continue
        T = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
        P = (np.c_[np.asarray(pts, float), np.ones(len(pts))] @ T)[:, :3]
        cnt, idx = np.asarray(cnt, int), np.asarray(idx, int)
        starts = np.r_[0, np.cumsum(cnt)[:-1]]
        for s, c in zip(starts, cnt):
            q = P[idx[s : s + c]]
            boxes.append((*q[:, :2].min(0), *q[:, :2].max(0), q[:, 2].min(), q[:, 2].max()))
    B = np.array(boxes)
    # the floor: below 1 m, the height carrying the most flat area (a room's floor outweighs every counter and table)
    flat = B[((B[:, 5] - B[:, 4]) < 0.005) & (B[:, 4] < 1.0)]
    zs = np.round(flat[:, 4], 2)
    area = (flat[:, 2] - flat[:, 0]) * (flat[:, 3] - flat[:, 1])
    vals, inv = np.unique(zs, return_inverse=True)
    floor_z = float(vals[np.argmax(np.bincount(inv, weights=area))]) if len(vals) else float(B[:, 4].min())
    keep = (B[:, 5] > floor_z + a.zlo) & (B[:, 4] < floor_z + a.zhi)
    B = B[keep]
    lo, hi = B[:, :2].min(0), B[:, 2:4].max(0)
    nx, ny = int(np.ceil((hi[0] - lo[0]) / a.grid)), int(np.ceil((hi[1] - lo[1]) / a.grid))
    occ = np.zeros((nx, ny), bool)
    i0 = np.clip(((B[:, 0] - lo[0]) / a.grid).astype(int), 0, nx - 1)
    i1 = np.clip(((B[:, 2] - lo[0]) / a.grid).astype(int), 0, nx - 1)
    j0 = np.clip(((B[:, 1] - lo[1]) / a.grid).astype(int), 0, ny - 1)
    j1 = np.clip(((B[:, 3] - lo[1]) / a.grid).astype(int), 0, ny - 1)
    for a0, a1, b0, b1 in zip(i0, i1, j0, j1):
        occ[a0 : a1 + 1, b0 : b1 + 1] = True
    np.savez_compressed(a.out, occupied=occ, x0=float(lo[0]), y0=float(lo[1]), grid=a.grid, floor_z=floor_z)
    print(f"{a.usd}: {len(B)} triangles in [{a.zlo}, {a.zhi}] m over the floor at {floor_z:.3f}; grid {nx} x {ny}, "
          f"occupied {occ.mean():.1%}")  # fmt: skip


if __name__ == "__main__":
    main()
