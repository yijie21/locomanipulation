"""targeted_latefirst_20261201, post-hoc (written after the result, not registered): what differs at the first and second
command between walk RDT (targeted_matchstart) and late RDT. Reads the rows' correct records (x0 layout: S[k0] 0:65,
S[k0-1] 65:130, S[k0-2] 130:195, jaw0 195:198, rot0 198:204, walked 204, chain 205; S = q 29, dq 29, gravity 3, w 3, z 1).
  cd <selfwm>; python3 scripts/experiments/targeted_latefirst_20261201/posthoc_state.py > outputs/targeted_latefirst_20261201/posthoc_state.txt
"""
import json

import numpy as np


def rows(p):
    return {(r["level"], r["index"]): r for r in map(json.loads, open(p))}


W = rows("outputs/targeted_matchstart_20261201/walk/PianoPress_RDT.jsonl")
L = rows("outputs/targeted_latefirst_20261201/late/PianoPress_RDT.jsonl")
ks = sorted(set(W) & set(L))
for st in ("pregrasp", "entry"):
    c = lambda r: next(s["correct"] for s in r["stages"] if s["stage"] == st)  # noqa: E731
    xw = np.array([c(W[k])["x0"] for k in ks]); xl = np.array([c(L[k])["x0"] for k in ks])  # noqa: E702
    pw = np.array([c(W[k])["p_cmd"] for k in ks]); pl = np.array([c(L[k])["p_cmd"] for k in ks])  # noqa: E702
    yw = np.array([c(W[k])["yaw"] for k in ks]); yl = np.array([c(L[k])["yaw"] for k in ks])  # noqa: E702
    gw = np.array([c(W[k])["goal_h13"] for k in ks]); gl = np.array([c(L[k])["goal_h13"] for k in ks])  # noqa: E702
    print(f"== {st} (n {len(ks)}), late - walk, median over episodes")
    print("  pelvis at command xy |d| cm %.2f, z cm %.2f, yaw deg %.2f" % (np.median(100*np.linalg.norm(pl[:, :2]-pw[:, :2], axis=1)), np.median(100*(pl[:, 2]-pw[:, 2])), np.median(np.degrees(yl-yw))))
    print("  goal (13 cm point) in the command's heading frame |d| cm %.2f, per axis cm %s" % (np.median(100*np.linalg.norm(gl-gw, axis=1)), np.round(np.median(100*(gl-gw), 0), 2).tolist()))
    print("  hand at command (jaw0) |d| cm %.2f, per axis cm %s" % (np.median(100*np.linalg.norm(xl[:, 195:198]-xw[:, 195:198], axis=1)), np.round(np.median(100*(xl[:, 195:198]-xw[:, 195:198]), 0), 2).tolist()))
    print("  joint angles |d| (29) median of per-episode max deg %.2f; joint speed |dq| max: walk %.3f, late %.3f rad/s (median of per-episode max)" % (
        np.median(np.degrees(np.abs(xl[:, :29]-xw[:, :29]).max(1))), np.median(np.abs(xw[:, 29:58]).max(1)), np.median(np.abs(xl[:, 29:58]).max(1))))
    J = np.degrees(np.median(xl[:, :29]-xw[:, :29], 0)); top = np.argsort(-np.abs(J))[:6]  # noqa: E702
    print("  largest median joint differences (index: deg)", {int(i): round(float(J[i]), 2) for i in top})
