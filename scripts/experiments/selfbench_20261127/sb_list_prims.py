"""selfbench_20261127: the prims of a clean room stage down to a depth, with their world bounding boxes (read only).

    /venv/main/bin/python -I sb_list_prims.py <clean.usd> [--depth 3] [--min-size 0.2]

One line per prim: path, type, size (m), min and max corners. Prims smaller than --min-size on every axis are skipped.
"""

import argparse

from pxr import Usd, UsdGeom

ap = argparse.ArgumentParser()
ap.add_argument("usd")
ap.add_argument("--depth", type=int, default=3)
ap.add_argument("--min-size", type=float, default=0.2)
a = ap.parse_args()
st = Usd.Stage.Open(a.usd)
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
for p in Usd.PrimRange(st.GetPseudoRoot()):
    depth = len(p.GetPath().pathString.strip("/").split("/")) if p.GetPath().pathString != "/" else 0
    if depth == 0 or depth > a.depth:
        continue
    r = cache.ComputeWorldBound(p).ComputeAlignedRange()
    if r.IsEmpty():
        continue
    lo, hi = r.GetMin(), r.GetMax()
    sz = [hi[i] - lo[i] for i in range(3)]
    if max(sz) < a.min_size:
        continue
    print(f"{p.GetPath().pathString:70s} {p.GetTypeName():8s} size {sz[0]:5.2f} {sz[1]:5.2f} {sz[2]:5.2f}  "
          f"min {lo[0]:6.2f} {lo[1]:6.2f} {lo[2]:5.2f}  max {hi[0]:6.2f} {hi[1]:6.2f} {hi[2]:5.2f}")  # fmt: skip
