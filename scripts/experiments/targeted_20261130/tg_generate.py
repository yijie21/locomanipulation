"""targeted_20261130: the episodes. Fixed seeds; dev and test sets are separate files, the test set is generated and never run
until pre-registered.

    python3 tg_generate.py [--out outputs/targeted_20261130/episodes]
-> {dev,test}_{PianoPress,ButtonPress,ShelfPick}.jsonl

A start is 0.8-1.2 m from the press point (the tip's place), up to 20 deg off the surface's normal to either side, heading toward
the point plus a uniform error of up to 20 deg. PianoPress: 8-12 keys, the target key and the press point's place along the key
(5-9 cm behind its front end) drawn; ButtonPress: 3 x 3 buttons, diameter 2 / 3 / 5 cm per level (an equal count each), panel
centre height 0.9-1.2 m, the target button drawn. Positions are in the living room's frame (floor z 0).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
PIANO_CENTRE = (2.12, 2.60)  # the table's front edge, middle; the front is +y
PANEL_Y = 1.20  # the button panel's centre along the west wall (the front is +x)
WALL_FACE_X = -0.34
SEEDS = dict(dev=20261130, test=20261201, test_dex1=20261206)  # test_dex1: the Dex1 ButtonPress test file (test_ButtonPress_dex1.jsonl), a new seed
COUNT = dict(dev=dict(PianoPress=30, ButtonPress=10), test=dict(PianoPress=60, ButtonPress=20))  # PianoPress: all, half per scale  # ButtonPress: per diameter


def start_for(rng, tip_xy: np.ndarray, f: np.ndarray) -> dict:
    d, phi, dl = rng.uniform(0.8, 1.2), math.radians(rng.uniform(-20, 20)), math.radians(rng.uniform(-20, 20))
    a = math.atan2(f[1], f[0]) + phi
    xy = tip_xy + d * np.array([math.cos(a), math.sin(a)])
    face = math.atan2(*(tip_xy - xy)[::-1])
    return dict(xy=xy.round(4).tolist(), yaw=round(face + dl, 4), dist_m=round(d, 3), turn_deg=round(math.degrees(dl), 1))


def piano(split: str, n: int) -> list:
    """RoboPianist's two octaves (tg_scene.piano), scale 1.5 (level 0) or 2 (level 1), n // 2 each; a random white key."""
    rng = np.random.default_rng([SEEDS[split], 11])
    out = []
    for lv, sc in enumerate((1.5, 2.0)):
        for k in range(n // 2):
            t = int(rng.integers(0, 14))
            e = dict(id=f"pp_{split}_{lv}_{k}", task="PianoPress", level=lv, index=k, scale=sc, target=t, centre=list(PIANO_CENTRE), front=[0.0, 1.0],
                     instruction=f"press white key {t + 1} of 14")  # fmt: skip
            pitch = (0.0225 + 0.001) * sc
            u = np.array([-1.0, 0.0])
            tip = np.array(PIANO_CENTRE) + u * (t - 6.5) * pitch - np.array([0, 1.0]) * (0.01 + 0.03 * sc)
            e["start"] = start_for(rng, tip, np.array([0.0, 1.0]))
            e["tip_xy"] = tip.round(4).tolist()
            out.append(e)
    return out


def buttons(split: str, per: int) -> list:
    rng = np.random.default_rng([SEEDS[split], 2])
    out = []
    for lv, diam in enumerate((0.02, 0.03, 0.05)):
        for k in range(per):
            ti, tj = int(rng.integers(0, 3)), int(rng.integers(0, 3))
            zc = round(float(rng.uniform(0.9, 1.2)), 4)
            e = dict(id=f"bp_{split}_{lv}_{k}", task="ButtonPress", level=lv, index=k, diameter=diam, panel_y=PANEL_Y, panel_z=zc, target=[ti, tj],
                     front=[1.0, 0.0], instruction=f"press button row {ti + 1} column {tj + 1}")  # fmt: skip
            tip = np.array([WALL_FACE_X + 0.02 + 0.012, PANEL_Y + (1 - tj) * 0.08])
            e["start"] = start_for(rng, tip, np.array([1.0, 0.0]))
            e["tip_xy"] = tip.round(4).tolist()
            out.append(e)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dex1-button-test", action="store_true", help="only write episodes/test_ButtonPress_dex1.jsonl (20 per diameter, seed 20261206)")
    ap.add_argument("--out", type=Path, default=REPO / "outputs/targeted_20261130/episodes")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.dex1_button_test:
        f = a.out / "test_ButtonPress_dex1.jsonl"
        assert not f.exists(), "never overwritten"
        f.write_text("".join(json.dumps(e) + "\n" for e in buttons("test_dex1", 20)))
        print(f)
        return
    for split in ("dev", "test"):
        for task, eps in (("PianoPress", piano(split, COUNT[split]["PianoPress"])), ("ButtonPress", buttons(split, COUNT[split]["ButtonPress"]))):
            f = a.out / f"{split}_{task}.jsonl"
            f.write_text("".join(json.dumps(e) + "\n" for e in eps))
            print(f, len(eps))


if __name__ == "__main__":
    main()
