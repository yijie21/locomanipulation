"""targeted_20261130 round 4: the open-shelf ShelfPick sweep for the Dex1 gripper (user 11-30): three open levels, no dividers, no lip, outer side panels
and a back panel (0.9 m wide), grasp-point heights 0.40 / 0.75 / 1.05 m; the vertical clearance above the object +12 / +18 / +24 cm; 4 episodes per
(clearance, level) = 36, new seed 20261203, development only (episodes/sweep_ShelfDex1.jsonl, never the test file).

    $PY -I tg_shelf_dex1_gen.py
Objects: the Dex3-validated catalog entries 7-20 cm high whose narrower horizontal side is <= 6.5 cm (the Dex1 jaw opens to ~9.5 cm: slide
limits -0.02..0.0245 per finger from the closed 5.8 mm gap), turned so that side lies across the shelf (the jaw closes across it). Target centre 12-20 cm
from the board's front edge, 1-2 distractors on the same level with centre spacing >= 15 cm sideways. The grasp is analytic (tg_bench.build_shelf).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "selfbench_20261127"), str(HERE.parent / "simple_eval_20261112")]
import tg_generate as TG  # noqa: E402
import tg_shelf_gen as G  # noqa: E402

REPO = G.REPO
OPEN = dict(cols=1, cell_w=0.86, lip=0.0)
CLEAR = (0.12, 0.18, 0.24)


def catalog() -> list:
    out = []
    for o in json.load(open(G.SB / "dex3" / "objects.json")):
        sx, sy, h = o["size"]
        if 0.07 <= h <= 0.20 and min(sx, sy) <= 0.065 and max(sx, sy) <= 0.12:
            out.append(o)
    return out


SPLITS = dict(sweep=(CLEAR, 4, 20261203, "sweep_ShelfDex1"), dev=((0.12, 0.24), 5, 20261204, "dev_ShelfDex1"), test=((0.12, 0.24), 10, 20261205, "test_ShelfDex1"))


def main(split: str = "sweep") -> None:
    clears, per, seed, name = SPLITS[split]  # dev / test: tight +12 cm (indices 0..per-1 of a level) and loose +24 cm (per..2 per-1); test is generated, never run
    cat = catalog()
    rng = np.random.default_rng([seed, 7])
    f, c = np.array(G.FRONT), np.array(G.SHELF_CENTRE)
    uvec = np.array([-f[1], f[0]])
    eps = []
    for row in range(3):
        for ci, clear in enumerate(clears):
            for k in range(per):
                idx = ci * per + k
                while True:
                    o = cat[int(rng.integers(len(cat)))]
                    h = o["size"][2]
                    u0 = float(rng.uniform(-0.18, 0.18))
                    us = [u0]
                    for _ in range(int(rng.integers(1, 3))):
                        for _t in range(20):
                            u = float(rng.uniform(-0.38, 0.38))
                            if all(abs(u - v) >= 0.15 for v in us):
                                us.append(u)
                                break
                    items = [o] + [cat[int(rng.integers(len(cat)))] for _ in us[1:]]
                    if len(items) != len(us):
                        continue
                    objs = []
                    for i_, (it, u) in enumerate(zip(items, us)):
                        v = float(rng.uniform(0.12, 0.20))
                        yaw = (0.0 if it["size"][0] <= it["size"][1] else math.pi / 2) + float(rng.uniform(-0.1, 0.1))
                        xy = c + uvec * u - f * v
                        objs.append(dict(asset=it["asset"], type=it["type"], size=it["size"], xy=xy.round(4).tolist(), yaw=round(yaw, 4), edge_m=round(v, 3)))
                    e = dict(id=f"sd_{split}_{row}_{idx}", task="ShelfPick", level=row, index=idx, extra_m=clear, lip=0.0, row=row, col=0, opening=round(h + clear, 4),
                             row_floor=round(G.GRASP_Z[row] - h / 2, 4), centre=list(G.SHELF_CENTRE), front=list(G.FRONT), shelf_params=OPEN, grasp="dex1_side",
                             target=objs[0], distractors=objs[1:], instruction=f"pick up the {objs[0]['type']}")  # fmt: skip
                    rest = G.settle(e)
                    if rest is None:
                        continue
                    e["rest"] = rest
                    e["start"] = TG.start_for(rng, np.array(objs[0]["xy"]), f)
                    eps.append(e)
                    break
    out = REPO / f"outputs/targeted_20261130/episodes/{name}.jsonl"
    out.write_text("".join(json.dumps(e) + "\n" for e in eps))
    print(len(eps), "episodes ->", out)


if __name__ == "__main__":
    for sp in (sys.argv[1:] or ["sweep"]):
        main(sp)
