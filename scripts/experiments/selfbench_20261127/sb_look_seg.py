"""selfbench_20261127: the robot's own look (second version of the SelfBench perception): SAM 3 finds the instruction's object
in the Isaac head-camera image (sb_look_isaac.py), its pixels' depth gives the target's points; written as simple_bench's
perception column reads them, for GraspGen-X (grasps_graspgen.py) to work out the Dex3 grasps on.

    cd <repo>; PYTHONPATH=src $PY sb_look_seg.py <look_isaac dir> <bench out>/<cloud dir> [--episodes <jsonl>]
-> <cloud dir>/<name>.npz: pts (the target's seen points, in the MuJoCo scene's frame: the floor at z 0), p_o (their
   median), R_o (identity); <cloud dir>/seg.jsonl: per episode the phrase, SAM 3's score, the mask's pixels and its IoU
   with Isaac's truth mask, the points' median against the target's true position (cm) -- records, never used by the robot.

The phrase is the object's type without its category words (food_beverage_bottledWater -> "bottled water"), or PHRASES. Points: the
mask eroded by one pixel (depth at a rim mixes two surfaces, as blind.py does), finite depth only, then those farther than
0.3 m from the median dropped. The camera: a pinhole with 110 deg across 1280 px, looking along its -z with +y up.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
CATEGORY = {"food", "beverage", "processed", "produce", "canned", "packaged", "cleaning", "consumable", "kitchenware",
            "medicine", "dishware", "decor", "stationery", "additive"}  # fmt: skip


# what the instruction calls the object where the type's own words would not do (fixed before any run, the same for every
# method: canned goods named as cans, the additive sprays by their look, word order, typos)
PHRASES = {
    "food_canned_beans": "can of beans", "food_canned_fruit": "can of fruit", "food_canned_peach": "can of peaches",
    "food_canned_soup": "can of soup", "food_can_pottedMeat": "small can", "food_can_tunaFish": "can of tuna",
    "food_processed_cannedFood": "can of food", "consumable_additive_dpf_cleaner": "spray can",
    "consumable_additive_egr_cleaner": "spray can", "food_processed_milk": "milk carton",
    "food_processed_yogurt": "yogurt container", "medicine": "medicine", "food_produce_apple_redDelicous": "apple",
    "food_produce_garlic_bulb": "garlic", "cleaning_barSoap": "soap bar", "cleaning_abrasivePowder": "canister",
    "food_beverage_bottledWater": "plastic bottle", "consumable_lubricant_grease_red_tacky": "spray can",
    "consumable_antifreeze_diesel_engine": "bottle",
}  # fmt: skip  (v3, 2026-11-28: only types the development (dev, pdev) episodes have; the 7 entries written earlier
# for test-only types dropped; small can, plastic bottle, spray can, bottle chosen on the pdev looks)
# 2026-11-28, chosen on the development looks (SAM 3 asked directly): milk carton, soap bar, yogurt container, canister and
# medicine found what milk, bar soap, yogurt cup, abrasive powder and medicine bottle did not (medicine picks a distractor
# on 2 of 4); SAM 3's best instance of the phrase is kept down to FLOOR (0.3 dropped 11 right masks scored 0.14-0.29)
FLOOR = 0.1


CONTAINERS = ("bottle", "jar", "box", "can", "cup", "carton", "bag", "tube")


def phrase(type_: str) -> str:
    """The instruction's name for the object, from its type alone (v3): category words dropped, camel case split; a canned
    good as "can of ..."; a container word written first ("cup paper") moved last ("paper cup"); PHRASES where the
    development looks showed SAM 3 needs another name."""
    if type_ in PHRASES:
        return PHRASES[type_]
    parts = type_.split("_")
    canned = any(w.lower() in ("canned", "can") for w in parts[:-1])
    words = [w for w in parts if w.lower() not in CATEGORY | {"can"}] or parts[-1:]
    words = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", w).lower() for w in words]
    if canned:
        return "can of " + " ".join(words)
    if len(words) > 1 and words[0] in CONTAINERS:
        words = words[1:] + words[:1]
    return " ".join(words)


def find_target(SEE, rgb, ph: str):
    """SAM 3's mask for the phrase, falling back only when nothing is found: (1) the phrase, (2) the phrase with a container
    word (when it has none), (3) its last word. -> (mask or None, score, the prompt used, the step)."""
    steps = [[ph]]
    if not any(c in ph.split() for c in CONTAINERS):
        steps.append([f"{ph} {c}" for c in CONTAINERS])
    if len(ph.split()) > 1:
        steps.append([ph.split()[-1]])
    for k, prompts in enumerate(steps, 1):
        mask, score, used = SEE.find(rgb, prompts, floor=FLOOR)
        if mask is not None:
            return mask, score, used, k
    return None, 0.0, None, 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("looks", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    import see as SEE

    a.out.mkdir(parents=True, exist_ok=True)
    recs = []
    for f in sorted(glob.glob(str(a.looks / "*.npz"))):
        name = Path(f).stem
        z = np.load(f, allow_pickle=True)
        e = json.loads(str(z["episode"]))
        rgb = np.asarray(Image.open(a.looks / f"{name}.png").convert("RGB"))
        depth = z["depth"]
        Hh, Ww = depth.shape
        ph = phrase(e["target"]["type"])
        mask, score, used, step = find_target(SEE, rgb, ph)
        rec = dict(name=name, id=e["id"], phrase=ph, used=used, step=step, score=round(float(score), 3))
        truth = z["truth_mask"]
        if mask is None:
            recs.append(dict(rec, found=False))
            print(json.dumps(recs[-1]), flush=True)
            continue
        rec.update(found=True, mask_px=int(mask.sum()),
                   iou=round(float((mask & truth).sum() / max(1, (mask | truth).sum())), 3))  # fmt: skip
        keep = binary_erosion(mask, iterations=1) & np.isfinite(depth) & (depth > 0.05) & (depth < 10)
        v, u = np.nonzero(keep)
        d = depth[v, u].astype(float)
        f_px = (Ww / 2) / np.tan(np.radians(float(z["hfov_deg"]) / 2))
        x, y = (u + 0.5 - Ww / 2) / f_px * d, -(v + 0.5 - Hh / 2) / f_px * d
        P = np.c_[x, y, -d, np.ones(len(d))] @ np.asarray(z["head_T"], float).T
        pts = P[:, :3] + [0.0, 0.0, float(z["z_shift"])]  # into the MuJoCo scene's frame (floor at z 0)
        pts = pts[np.linalg.norm(pts - np.median(pts, axis=0), axis=1) < 0.3]
        if len(pts) < 50:
            recs.append(dict(rec, found=False, why=f"{len(pts)} points"))
            print(json.dumps(recs[-1]), flush=True)
            continue
        p_o = np.median(pts, axis=0)
        true_p = np.asarray(e["rest"]["target"]["pos"], float) + [0.0, 0.0, float(z["z_shift"])]
        rec.update(points=len(pts), median_vs_true_cm=round(100 * float(np.linalg.norm((p_o - true_p)[:2])), 2))
        np.savez_compressed(a.out / f"{name}.npz", pts=pts.astype(np.float32), p_o=p_o, R_o=np.eye(3))
        recs.append(rec)
        print(json.dumps(rec), flush=True)
    with open(a.out / "seg.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in recs)
    ok = [r for r in recs if r.get("found")]
    print(json.dumps(dict(looks=len(recs), found=len(ok), iou_median=float(np.median([r["iou"] for r in ok])) if ok else None)))


if __name__ == "__main__":
    main()
