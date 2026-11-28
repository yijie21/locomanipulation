"""selfbench_20261127: a clean room stage's collision geometry for MuJoCo, part by part (the benchmark's physics; Isaac only
draws). Two phases, two interpreters:

    /venv/main/bin/python -I sb_mjroom.py export <clean.usd> <out dir>          # pxr: the parts' triangles
    /venv/main/bin/python -I sb_mjroom.py decompose <out dir> [--workers 3]     # components, hulls; concave ones queued
    /workspace/tools/coacd_venv/bin/python -I sb_mjroom.py coacd <out dir> [--workers 3]   # CoACD on the queued ones
    /venv/main/bin/python -I sb_mjroom.py hullfix <out dir>                     # hulls where CoACD timed out or failed
(the CoACD venv has no scipy / networkx, which trimesh's split and hulls need; it only runs CoACD and writes its pieces)

Parts (export): every top-level prim under /World is one part, except the moving bodies of its revolute joints (doors), each a
part of its own with its hinge (anchor, axis, limits, the open angle sb_isaac.open_doors uses: 90 % of the widest limit).
Kinds: `shell` (the room itself: walls, floor, ceiling), `decor` (small things: books, vases, plants, fruit; largest side
< DECOR_M or a decor name), `furniture`, `door`. Triangles in world coordinates at the closed pose; prismatic parts
(drawers) stay closed inside their furniture. sb_place's per-episode "remove" lists name top-level prims, i.e. parts.
Pieces (decompose): decor -> one convex hull for the whole part. Everything else is split into connected components (boards
are mostly separate components); a component that is convex, or watertight with hull volume <= HULL_RATIO x its own, or
smaller than SMALL_M, becomes its hull; any other goes to CoACD (threshold COACD_T, at most COACD_MAX hulls).
Out: <out>/parts.json and <out>/col/<part>/p<k>.obj (world coordinates; door pieces too, the builder turns them about the
hinge), with per part the counts by method and the wall time.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DECOR_M = 0.6
DECOR_NAMES = re.compile(r"plant|book|vase|watch|fruit|pepper|cup|bottle|bowl|plate|board|decor|ornament|clock|picture|pen", re.I)
# 2026-11-28: "bookshelf" and "cupboard" matched book / cup and were hulled whole as decor (a solid bookshelf)
FURNITURE_NAMES = re.compile(r"shelf|cupboard|cabinet|table|fridge|counter|sofa|chair|desk|wardrobe|oven|kitchen|floor|door|tv", re.I)
HULL_RATIO, SMALL_M = 1.2, 0.08
COACD_T, COACD_MAX = 0.02, 24


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", name.strip("/"))


def cmd_export(a) -> None:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    st = Usd.Stage.Open(a.usd)
    out = Path(a.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    doors = {}  # body1 path -> hinge
    for p in st.Traverse():
        if not p.IsA(UsdPhysics.RevoluteJoint):
            continue
        j = UsdPhysics.RevoluteJoint(p)
        b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
        if not b1:
            continue
        B0 = UsdGeom.Xformable(st.GetPrimAtPath(b0[0])).ComputeLocalToWorldTransform(0) if b0 else Gf.Matrix4d(1)
        anchor = B0.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()))
        axis_local = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}[str(j.GetAxisAttr().Get())]
        axis = B0.TransformDir(Gf.Rotation(j.GetLocalRot0Attr().Get()).TransformDir(axis_local)).GetNormalized()
        lo, hi = j.GetLowerLimitAttr().Get() or 0.0, j.GetUpperLimitAttr().Get() or 0.0
        doors[str(b1[0])] = dict(anchor=list(anchor), axis=list(axis), lo_deg=lo, hi_deg=hi,
                                 open_deg=0.9 * (lo if abs(lo) > abs(hi) else hi), joint=str(p.GetPath()))  # fmt: skip
    parts: dict[str, dict] = {}
    tris: dict[str, list] = {}
    for p in Usd.PrimRange(st.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        path = p.GetPath().pathString
        segs = path.split("/")
        if len(segs) < 3 or segs[1] != "World":
            continue
        top = "/".join(segs[:3])
        door = next((d for d in doors if path.startswith(d + "/") or path == d), None)
        key = door or top
        m = UsdGeom.Mesh(p)
        pts, cnt, idx = m.GetPointsAttr().Get(), m.GetFaceVertexCountsAttr().Get(), m.GetFaceVertexIndicesAttr().Get()
        if pts is None or cnt is None or idx is None or len(pts) == 0:
            continue
        T = np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
        P = (np.c_[np.asarray(pts, float), np.ones(len(pts))] @ T)[:, :3]
        idx, cnt = np.asarray(idx, int), np.asarray(cnt, int)
        starts = np.r_[0, np.cumsum(cnt)[:-1]]
        F = [(idx[s], idx[s + j], idx[s + j + 1]) for s, c in zip(starts, cnt) for j in range(1, c - 1)]
        tris.setdefault(key, []).append(P[np.array(F)] if F else np.zeros((0, 3, 3)))
        parts.setdefault(key, dict(prim=key, top=top, door=doors.get(key)))
    rows = []
    for key, part in parts.items():
        Tr = np.concatenate(tris[key])
        ext = Tr.reshape(-1, 3).max(0) - Tr.reshape(-1, 3).min(0)
        if part["door"]:
            kind = "door"
        elif "LivingRoom" in key or "Kitchen" in key or "room" in key.lower().split("/")[-1][:6]:
            kind = "shell"
        elif ext.max() < DECOR_M or (DECOR_NAMES.search(key.split("/")[-1]) and not FURNITURE_NAMES.search(key.split("/")[-1])):
            kind = "decor"
        else:
            kind = "furniture"
        name = safe(key)
        np.save(out / "raw" / f"{name}.npy", Tr.astype(np.float32))
        rows.append(dict(name=name, prim=key, top=part["top"], kind=kind, door=part["door"], faces=len(Tr),
                         extent=[round(float(v), 3) for v in ext]))  # fmt: skip
    json.dump(dict(usd=a.usd, parts=rows), open(out / "parts.json", "w"), indent=1)
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(json.dumps(dict(out=str(out), parts=len(rows), kinds=kinds, doors=len(doors),
                          faces=int(sum(r["faces"] for r in rows)))))  # fmt: skip


def write_obj(path: Path, v: np.ndarray, f: np.ndarray) -> None:
    with open(path, "w") as fh:
        fh.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in v)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)


def decompose_one(job) -> dict:
    import trimesh

    out, row = job
    out = Path(out)
    dst = out / "col" / row["name"]
    done = dst / "done.json"
    if done.exists():
        return json.load(open(done))
    t0 = time.time()
    Tr = np.load(out / "raw" / f"{row['name']}.npy").astype(float)
    m = trimesh.Trimesh(Tr.reshape(-1, 3), np.arange(len(Tr) * 3).reshape(-1, 3), process=True)
    hulls, how, todo = [], dict(hull=0, coacd=0, coacd_pieces=0, skipped=0), []
    if row["kind"] == "decor":
        hulls.append(m.convex_hull)
        how["hull"] += 1
    else:
        for c in m.split(only_watertight=False):
            if len(c.faces) < 4 or c.extents.min() < 1e-4 and c.extents.max() < 1e-3:
                how["skipped"] += 1
                continue
            try:
                easy = c.extents.max() < SMALL_M or trimesh.convex.is_convex(c) or (
                    c.is_watertight and c.volume > 1e-9 and c.convex_hull.volume / c.volume <= HULL_RATIO)
            except Exception:  # degenerate (flat) component: its hull
                easy = True
            if easy:
                try:
                    hulls.append(c.convex_hull)
                    how["hull"] += 1
                except Exception:
                    how["skipped"] += 1
                continue
            todo.append((np.asarray(c.vertices, float), np.asarray(c.faces, int)))
            how["coacd"] += 1
    dst.mkdir(parents=True, exist_ok=True)
    for j, (v, f) in enumerate(todo):
        np.savez(dst / f"todo_{j}.npz", v=v, f=f)
    files = []
    for k, h in enumerate(hulls):
        if len(h.vertices) < 4 or h.volume < 1e-9:
            # a flat hull (a single sheet): thicken it 2 mm along its thinnest axis so MuJoCo can build a convex mesh
            v = np.asarray(h.vertices if len(h.vertices) else [[0, 0, 0]], float)
            ax = int(np.argmin(np.ptp(v, axis=0))) if len(v) > 1 else 2
            off = np.zeros(3)
            off[ax] = 0.001
            v = np.r_[v - off, v + off]
            try:
                h = trimesh.Trimesh(v).convex_hull
            except Exception:
                how["skipped"] += 1
                continue
        f = dst / f"p{k}.obj"
        h.export(f)
        files.append(f.name)
    res = dict(name=row["name"], pieces=files, todo=[f"todo_{j}.npz" for j in range(len(todo))], **how,
               wall_s=round(time.time() - t0, 1))
    json.dump(res, open(done, "w"))
    return res


COACD_TIMEOUT_S = 120


def coacd_todo(out: str, name: str, todo: str) -> None:
    """CoACD on one queued component, in its own process (it can hang on small degenerate meshes): its pieces as
    c<j>_<i>.obj and <todo>.done.json with their names."""
    import coacd

    dst = Path(out) / "col" / name
    z = np.load(dst / todo)
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(z["v"], z["f"]), threshold=COACD_T, max_convex_hull=COACD_MAX, preprocess_mode="on")
    files = []
    for i, (v, f) in enumerate(parts):  # CoACD's pieces are convex hulls already
        fn = f"c{todo[5:-4]}_{i}.obj"
        write_obj(dst / fn, np.asarray(v, float), np.asarray(f, int))
        files.append(fn)
    json.dump(dict(pieces=files), open(dst / f"{todo}.done.json", "w"))


def cmd_coacd(a) -> None:
    """Every queued component in its own process, COACD_TIMEOUT_S each; a timeout or a failure leaves it for `hullfix`
    (its convex hull, /venv/main). One writer per part's done.json: this process."""
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor

    out = Path(a.out)
    meta = json.load(open(out / "parts.json"))
    jobs = []
    for r in meta["parts"]:
        d = json.load(open(out / "col" / r["name"] / "done.json"))
        jobs += [(r["name"], t) for t in d["todo"]]

    def run(job):
        name, todo = job
        t0 = time.time()
        try:
            subprocess.run([sys.executable, "-I", __file__, "coacd_todo", str(out), name, todo], timeout=COACD_TIMEOUT_S,
                           check=True, capture_output=True)  # fmt: skip
            return name, todo, json.load(open(out / "col" / name / f"{todo}.done.json"))["pieces"], round(time.time() - t0, 1)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError) as ex:
            return name, todo, None, type(ex).__name__

    with ThreadPoolExecutor(a.workers) as pool:
        for name, todo, files, info in pool.map(run, jobs):
            d = json.load(open(out / "col" / name / "done.json"))
            d["todo"].remove(todo)
            if files is None:
                d.setdefault("fallback", []).append(todo)
            else:
                d["pieces"] += files
                d["coacd_pieces"] += len(files)
            json.dump(d, open(out / "col" / name / "done.json", "w"))
            print(json.dumps(dict(name=name, todo=todo, pieces=None if files is None else len(files), info=info)), flush=True)
    for r in meta["parts"]:
        r["col"] = json.load(open(out / "col" / r["name"] / "done.json"))
    json.dump(meta, open(out / "parts.json", "w"), indent=1)
    print(json.dumps(dict(done=str(out), components=len(jobs), fallback=sum(len(r["col"].get("fallback", [])) for r in meta["parts"]))))


def cmd_hullfix(a) -> None:
    """The components CoACD gave up on: their convex hulls (conservative: a cubby becomes solid)."""
    import trimesh

    out = Path(a.out)
    meta = json.load(open(out / "parts.json"))
    n = 0
    for r in meta["parts"]:
        dst = out / "col" / r["name"]
        d = json.load(open(dst / "done.json"))
        for todo in list(d.get("fallback", [])):
            z = np.load(dst / todo)
            h = trimesh.Trimesh(z["v"], z["f"]).convex_hull
            fn = f"h{todo[5:-4]}.obj"
            h.export(dst / fn)
            d["pieces"].append(fn)
            d["fallback"].remove(todo)
            d["hull"] += 1
            d.setdefault("fallback_hulls", []).append(todo)
            n += 1
        json.dump(d, open(dst / "done.json", "w"))
        r["col"] = d
    json.dump(meta, open(out / "parts.json", "w"), indent=1)
    left = sum(len(r["col"]["todo"]) + len(r["col"].get("fallback", [])) for r in meta["parts"])
    print(json.dumps(dict(done=str(out), hulled=n, pieces=sum(len(r["col"]["pieces"]) for r in meta["parts"]), left=left)))


def cmd_decompose(a) -> None:
    out = Path(a.out)
    meta = json.load(open(out / "parts.json"))
    jobs = sorted(((str(out), r) for r in meta["parts"]), key=lambda j: -j[1]["faces"])
    res = {}
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(decompose_one, jobs):
            res[r["name"]] = r
            print(json.dumps({k: v for k, v in r.items() if k != "pieces"} | dict(pieces=len(r["pieces"]))), flush=True)
    for r in meta["parts"]:
        r["col"] = res[r["name"]]
    json.dump(meta, open(out / "parts.json", "w"), indent=1)
    tot = dict(parts=len(res), hull_pieces=sum(len(r["pieces"]) for r in res.values()),
               queued_for_coacd=sum(r["coacd"] for r in res.values()), wall_s=round(sum(r["wall_s"] for r in res.values()), 1))  # fmt: skip
    print(json.dumps(dict(done=str(out), **tot)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "decompose", "coacd", "coacd_todo", "hullfix"))
    ap.add_argument("a1")
    ap.add_argument("a2", nargs="?")
    ap.add_argument("a3", nargs="?")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "export":
        a.usd, a.out = a.a1, a.a2
        cmd_export(a)
    elif a.cmd == "coacd_todo":
        coacd_todo(a.a1, a.a2, a.a3)
    else:
        a.out = a.a1
        dict(decompose=cmd_decompose, coacd=cmd_coacd, hullfix=cmd_hullfix)[a.cmd](a)


if __name__ == "__main__":
    main()
