"""Follow-up to uns_cov_diag.py (read only): joint speeds at the command, legs / waist / arms, SONIC's SIMPLE task reaches
against D_S's training segments (FDVEL velocities, x0 columns 29:58 of the row at the command)."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]; os.environ["LOCO_REPO"] = str(REPO)
sys.path[:0] = [str(REPO / "scripts" / "experiments" / "selfmodel_simpledata_20261126"), str(REPO / "src")]
import sd_range as SR  # noqa: E402
from locomani.primitives.g1_joints import MUJOCO_JOINT_NAMES, MUJOCO_TO_ISAACLAB  # noqa: E402
DT = SR.DT
JN = [MUJOCO_JOINT_NAMES[i] for i in MUJOCO_TO_ISAACLAB]
grp = {"legs": [i for i, n in enumerate(JN) if any(k in n for k in ("hip", "knee", "ankle"))],
       "waist": [i for i, n in enumerate(JN) if "waist" in n],
       "arms": [i for i, n in enumerate(JN) if any(k in n for k in ("shoulder", "elbow", "wrist"))]}
run, corr = sys.argv[1], sys.argv[2]
rj = json.load(open(f"{run}/range.json"))
DTr = DT.load(rj["train"]); tr = DT.splits(DTr)["train"]
Xt = np.asarray(DTr["x0"])[tr][:, 29:58]; ch_t = np.asarray(DTr["chain"])[tr].astype(int)
D = DT.load(",".join(sorted(glob.glob(f"{corr}/data/*.npz"))))
Xq = np.asarray(D["x0"])[:, 29:58]; ch = np.asarray(D["chain"]).astype(int)
rid = np.asarray(D["reset"]).astype(np.int64); tid = (rid // 1000) % 1000
TN = {0: "XMovePick", 1: "XMoveBendPick", 2: "BendPick", 3: "TabletopGrasp"}
print("joint speed at the command, rad/s, median over reaches of the group's RMS")
for c in (0, 1):
    for g, ix in grp.items():
        rt = np.sqrt((Xt[ch_t == c][:, ix] ** 2).mean(1)); rq = np.sqrt((Xq[ch == c][:, ix] ** 2).mean(1))
        line = f"  {'first' if c == 0 else 'entry'} {g:5s}: training median {np.median(rt):.3f} p99 {np.percentile(rt, 99):.3f} | task median {np.median(rq):.3f}, above training p99 {int((rq > np.percentile(rt, 99)).sum())} / {len(rq)}"
        if c == 0:
            line += " | per task " + ", ".join(f"{TN[t]} {np.median(rq[tid[ch == 0] == t]):.3f}" for t in TN)
        print(line)
print("training first reaches:", int((ch_t == 0).sum()), "entries:", int((ch_t == 1).sum()))
