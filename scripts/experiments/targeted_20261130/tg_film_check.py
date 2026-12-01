"""targeted_20261130: checks and the list of the Isaac films (outputs/targeted_20261130/films_isaac/<task>_<ep>_<arm>/).
    python3 tg_film_check.py -> films_isaac/films.md (task, episode, arm, outcome, palm / tip errors, frame-difference test), contact sheets sheet_<task>.png
Frame-difference test per camera: a frame "changes" if its mean absolute pixel difference from the previous frame is > 0.05 grey levels; reported: the
share of changing frames and the longest still stretch (s)."""

import glob
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
F = REPO / "outputs/targeted_20261130" / os.environ.get("TG_FILMS", "films_isaac")
T = REPO / "outputs/targeted_20261130" / os.environ.get("TG_ROWS", "test_dex1")  # e.g. TG_FILMS=films_isaac_sonic TG_ROWS=test_stance/sonic


def row(task, arm, ep):
    for f in glob.glob(f"{T}/**/{task}_{arm}.jsonl", recursive=True):
        for line in open(f):
            r = json.loads(line)
            if r["ep"] == ep:
                return r


def diff(d, key, fps):
    fs = sorted(glob.glob(f"{d}/{key}/*.png"))
    prev, ch = None, []
    for f in fs:
        im = np.asarray(Image.open(f).convert("L").resize((240, 135)), np.float32)
        ch.append(0.0 if prev is None else float(np.abs(im - prev).mean()))
        prev = im
    c = np.array(ch[1:]) > 0.05
    run = best = 0
    for v in c:
        run = 0 if v else run + 1
        best = max(best, run)
    return len(fs), float(c.mean()), best / fps


lines = ["| task | ep | arm | success | palm err cm | tip lat / depth cm | changing frames third / head | longest still s third / head |", "|---|---|---|---|---|---|---|---|"]
for d in sorted(glob.glob(f"{F}/*_*_*")):
    b = os.path.basename(d)
    if not os.path.exists(f"{d}/film.json"):
        continue
    task, ep, arm = b.split("_")
    r = row(task, arm, int(ep))
    en = next((s for s in r["stages"] if s["stage"] == "entry"), {})
    tip = f"{en.get('tip_lat_cm')} / {en.get('tip_depth_cm')}" if "tip_lat_cm" in en else "-"
    fps = json.load(open(f"{d}/film.json"))["fps"]
    n3, c3, s3 = diff(d, "third", fps)
    nh, ch, sh = diff(d, "head", fps)
    lines.append(f"| {task} | {ep} | {arm} | {r['success_end']} (t {r['t_success']}) | {r['palm_cm']} | {tip} | {c3:.2f} / {ch:.2f} | {s3:.1f} / {sh:.1f} |")
(F / "films.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
for task in ("PianoPress", "ButtonPress", "ShelfPick"):
    ds = sorted(glob.glob(f"{F}/{task}_*_A"))[:1]
    for d in ds:
        n = len(glob.glob(f"{d}/third/*.png"))
        ims = [Image.open(f"{d}/third/{int(n * q):05d}.png").resize((480, 270)) for q in (0.15, 0.4, 0.6, 0.85)]
        hs = [Image.open(f"{d}/head/{int(n * q):05d}.png").resize((480, 270)) for q in (0.15, 0.4, 0.6, 0.85)]
        s = Image.new("RGB", (1920, 540))
        for j, (a, h) in enumerate(zip(ims, hs)):
            s.paste(a, (480 * j, 0))
            s.paste(h, (480 * j, 270))
        s.save(F / f"sheet_{task}.png")
