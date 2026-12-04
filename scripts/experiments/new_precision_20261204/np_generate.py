"""Generate deterministic test episode suites for the 3 new precision tasks:
  - test_PegBox.jsonl        : 40 episodes (10 per hole-diameter tier: Ø 60 / 46 / 34 / 26 mm)
  - test_BreakerToggle.jsonl : 30 episodes (10 per switch-pitch tier: 4.4 / 3.6 / 3.0 cm)
  - test_JengaPush.jsonl     : 30 episodes (10 per block-size tier: 30x22 / 26x19 / 24x17 mm)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from np_scene import BREAKER_N, BREAKER_Y, JENGA_CENTRE, PEGBOX_CENTRE, PEGBOX_COLS, PEGBOX_D, PEGBOX_ROWS, WALL_X

REPO = Path(__file__).resolve().parents[3]


def start_for(rng: np.random.Generator, tip_xy: np.ndarray, f: np.ndarray) -> dict:
    """Identical start sampling distribution to targeted_20261130/tg_generate.py."""
    d = float(rng.uniform(0.8, 1.2))
    phi = math.radians(float(rng.uniform(-20.0, 20.0)))
    dl = math.radians(float(rng.uniform(-20.0, 20.0)))
    a = math.atan2(f[1], f[0]) + phi
    xy = tip_xy + d * np.array([math.cos(a), math.sin(a)])
    face = math.atan2(tip_xy[1] - xy[1], tip_xy[0] - xy[0])
    return dict(xy=xy.round(4).tolist(), yaw=round(face + dl, 4), dist_m=round(d, 3), turn_deg=round(math.degrees(dl), 1))


def gen_pegbox(per_tier: int = 10, seed: int = 202612041) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    f = np.array([0.0, 1.0])
    for lv, (lz, rh) in enumerate(PEGBOX_ROWS):
        for k in range(per_tier):
            col = int(rng.integers(0, len(PEGBOX_COLS)))
            table_h = round(float(rng.uniform(0.70, 0.75)), 4)
            cx, cy = PEGBOX_CENTRE
            tip_xy = np.array([cx + PEGBOX_COLS[col], cy + PEGBOX_D / 2.0])
            e = dict(
                id=f"pb_test_{lv}_{k}",
                task="PegBox",
                level=lv,
                index=k,
                hole_diam_mm=round(rh * 2000.0, 1),
                clearance_mm=round((rh - 0.010) * 1000.0, 1),
                centre=[cx, cy],
                table_h=table_h,
                target=[lv, col],
                front=[0.0, 1.0],
                start=start_for(rng, tip_xy, f),
                tip_xy=tip_xy.round(4).tolist(),
                instruction=f"insert peg into row {lv + 1} (Ø{int(round(rh * 2000))}mm) col {col + 1}",
            )
            out.append(e)
    return out


def gen_breaker(per_tier: int = 10, seed: int = 202612042) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    f = np.array([1.0, 0.0])
    for lv, pitch in enumerate((0.044, 0.036, 0.030)):
        for k in range(per_tier):
            ti = int(rng.integers(0, BREAKER_N))
            zc = round(float(rng.uniform(0.95, 1.12)), 4)
            tgt_y = BREAKER_Y + ((BREAKER_N - 1) / 2.0 - ti) * pitch
            tip_xy = np.array([WALL_X + 0.080, tgt_y])
            e = dict(
                id=f"bt_test_{lv}_{k}",
                task="BreakerToggle",
                level=lv,
                index=k,
                pitch=pitch,
                pitch_mm=round(pitch * 1000.0, 1),
                panel_y=BREAKER_Y,
                panel_z=zc,
                target=ti,
                front=[1.0, 0.0],
                start=start_for(rng, tip_xy, f),
                tip_xy=tip_xy.round(4).tolist(),
                instruction=f"flip breaker {ti + 1} of {BREAKER_N} (pitch {pitch * 100:.1f} cm)",
            )
            out.append(e)
    return out


def gen_jenga(per_tier: int = 10, seed: int = 202612043) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    f = np.array([0.0, 1.0])
    # Giant Tabletop Jenga tiers (with Ø 10 mm slim peg hand -> ±15-20 mm horiz, ±9-13 mm vert clearance!)
    tiers = [
        (0.050, 0.036, (1,)),        # Level 0: 50x36 mm, center column (±20.0 mm horiz, ±13.0 mm vert)
        (0.045, 0.032, (0, 1, 2)),   # Level 1: 45x32 mm, any column    (±17.5 mm horiz, ±11.0 mm vert)
        (0.040, 0.028, (0, 1, 2)),   # Level 2: 40x28 mm, any column    (±15.0 mm horiz,  ±9.0 mm vert)
    ]
    for lv, (bw, bh, cols) in enumerate(tiers):
        for k in range(per_tier):
            lay = int(rng.choice([2, 4, 6]))  # even layers -> aligned along Y, cleanly pushable!
            col = int(rng.choice(cols))
            table_h = round(float(rng.uniform(0.72, 0.77)), 4)
            cx, cy = JENGA_CENTRE
            bl = 3.0 * bw + 0.001
            tip_xy = np.array([cx + (col - 1) * (bw + 0.0005), cy + bl / 2.0])
            e = dict(
                id=f"jp_test_{lv}_{k}",
                task="JengaPush",
                level=lv,
                index=k,
                block_w=bw,
                block_h=bh,
                n_layers=8,
                target_layer=lay,
                target_col=col,
                centre=[cx, cy],
                table_h=table_h,
                front=[0.0, 1.0],
                start=start_for(rng, tip_xy, f),
                tip_xy=tip_xy.round(4).tolist(),
                instruction=f"push Jenga layer {lay + 1} col {col + 1} ({bw * 1000:.0f}x{bh * 1000:.0f} mm)",
            )
            out.append(e)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "outputs/new_precision_20261204/episodes")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("PegBox", gen_pegbox(10)),
        ("BreakerToggle", gen_breaker(10)),
        ("JengaPush", gen_jenga(10)),
    ):
        p = a.out / f"test_{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"wrote {p} ({len(rows)} episodes)")


if __name__ == "__main__":
    main()
