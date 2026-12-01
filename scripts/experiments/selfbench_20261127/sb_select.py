"""selfbench_20261127: the benchmark's episodes, chosen by physics and by the first look (user 2026-11-28: 120 test + 60
development, physics decides).

    python3 sb_select.py <candidates.jsonl> <settle.json> <look.jsonl> <out.jsonl> --per-band N

A candidate is kept when every object rests in MuJoCo (sb_scene.py settle: started <= 3 mm inside anything, then moved
< 1 cm and tilted < 5 deg in 1 s) and the head camera's first look shows the target (sb_render_look.py: in view, not cut
by the frame's edge, at most half hidden, >= MIN_PX pixels at 1280 x 720). Per band, the first N kept in seed order.
Each kept episode gets `rest`: every object's settled pose (MuJoCo body frame, the box centre; position, quaternion
w x y z) -- the episode's start for MuJoCo and Isaac alike -- and `look`: the first look's numbers.
"""

import argparse
import hashlib
import json

MIN_PX = 120

ap = argparse.ArgumentParser()
ap.add_argument("candidates")
ap.add_argument("settle")
ap.add_argument("look")
ap.add_argument("out")
ap.add_argument("--per-band", type=int, required=True)
a = ap.parse_args()
cands = [json.loads(line) for line in open(a.candidates)]
settle = {r["id"]: r for r in json.load(open(a.settle))}
look = {r["id"]: r for r in (json.loads(line) for line in open(a.look))}


def seen(r) -> bool:
    return bool(r["in_view"] and not r["clipped"] and (r["occluded"] is None or r["occluded"] <= 0.5) and r["visible_px"] >= MIN_PX)


kept, why = {}, {}
for e in sorted(cands, key=lambda e: e["seed"]):
    s, lk = settle.get(e["id"]), look.get(e["id"])
    reason = None
    if s is None:
        reason = "no settle row"
    elif not s["all_ok"]:
        reason = "objects do not rest"
    elif lk is None:
        reason = "no first look"
    elif not seen(lk):
        reason = "target not seen"
    if reason:
        why.setdefault(e["band"], {}).setdefault(reason, 0)
        why[e["band"]][reason] += 1
        continue
    if len(kept.setdefault(e["band"], [])) >= a.per_band:
        continue
    e["rest"] = {n: dict(pos=o["pos"], quat=o["quat"]) for n, o in s["objects"].items()}
    e["look"] = {k: lk[k] for k in ("visible_px", "box", "occluded", "doors_opened")}
    kept[e["band"]].append(e)
BANDS = [b for b in ("low", "midlow", "midhigh") if any(e["band"] == b for e in cands)]  # the bands drawn
with open(a.out, "w") as f:
    for band in BANDS:
        for e in kept.get(band, []):
            f.write(json.dumps(e) + "\n")
md5 = hashlib.md5(open(a.out, "rb").read()).hexdigest()
print(json.dumps(dict(out=a.out, md5=md5, kept={b: len(v) for b, v in kept.items()}, per_band=a.per_band,
                      candidates=len(cands), rejected=why)))  # fmt: skip
short = [b for b in BANDS if len(kept.get(b, [])) < a.per_band]
if short:
    raise SystemExit(f"short of {a.per_band} in {short}: draw more candidates")
