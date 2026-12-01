"""walkflag_offline_20261201: D2's prediction of each executed correction command recomputed with the walked input
x0[204] flipped (walk 1 -> 0, match 0 -> 1). Reads rows only; no simulation.

  wf_offline.py <matchstart run dir> > <out>
<run dir>/{walk,match}/<task>_RDT.jsonl: every stage's "correct" record keeps the sent command's model input (x0, 278-D,
5 decimals) and command u. D2 is fed them as the simulation did (EndEnsemble mean of the five members; residual members read
target = u[1:4] and rot6 = u[4:10]). The tool point: v = R(pred_rot6)^T (pred_htip - pred_h13), recovered from the record,
then tip = pos + R(rot6) v. Heading frame of the command row throughout (the records' frame).
Prints per task and stage: reproduction (recomputed vs recorded pred_h13, max cm), the walk tail x0[-4:], |dpred tip| and
its z, the tip miss (land - pred) as run and flipped (3-D median, z median), and paired counts.
Run with the simulation's switches: REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 REACHWM_GOAL_REF=1
REACH_HAND_OFF=0.0415,0,0 (D2's x0 is 278-D under them).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(EXP / "reachwm_20261030")]
for _k in ("REACHWM_GOAL_REF", "REACHWM_APPROACH", "REACHWM_QFIX", "REACHWM_FDVEL"):
    assert os.environ.get(_k) == "1", f"{_k}=1 must be set (D2's input layout)"
assert os.environ.get("REACHWM_WALKED0", "0") == "0", "REACHWM_WALKED0 must be off (ScaleBFM's D2 reads the walked column)"

import torch  # noqa: E402

import data as DT  # noqa: E402
import train as TR  # noqa: E402

W = Path("/workspace/code/locomanipulation-selfwm/outputs")
MODEL = W / "selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1"
TEMPLATE = W / "selfmodel_simpledata_vastgpu_20261127/data3/data/all.npz"
TASKS = ("PianoPress", "ButtonPress", "ShelfPick")
COL = 204


def gram(r6):
    a, b = np.asarray(r6[:3], float), np.asarray(r6[3:6], float)
    c0 = a / np.linalg.norm(a)
    b = b - (c0 @ b) * c0
    c1 = b / np.linalg.norm(b)
    return np.c_[c0, c1, np.cross(c0, c1)]


def load():
    torch.set_num_threads(4)
    assert DT.X0_DIM == 278, DT.X0_DIM
    base = DT.load(str(TEMPLATE))
    return TR.load_model("E3_ensemble", 1.0, base, "cpu", root=MODEL.parent)


def predict(m, X0, U):
    X0, U = torch.tensor(np.asarray(X0, np.float32)), torch.tensor(np.asarray(U, np.float32))
    b = dict(x0=X0, u=U, target=U[:, 1:4], rot6=U[:, 4:10], side=U[:, 0])
    with torch.no_grad():
        o = m.predict(b)
    return o["pos"].numpy().astype(np.float64), o["rot6"].numpy().astype(np.float64)


def med(v):
    return "%.2f" % np.median(v) if len(v) else "-"


def main(run):
    m = load()
    print(f"model {MODEL}; x0 dim {DT.X0_DIM}; flipped column {COL}")
    for t in TASKS:
        for cond in ("walk", "match"):
            p = Path(run) / cond / f"{t}_RDT.jsonl"
            R = [json.loads(x) for x in open(p)]
            for st in ("pregrasp", "entry"):
                recs = []
                for r in R:
                    c = next((s.get("correct") for s in r["stages"] if s["stage"] == st), None)
                    if c and c.get("x0") and c.get("land_htip") and c.get("pred_htip"):
                        recs.append((r, c))
                if not recs:
                    print(f"== {t} {cond} {st}: no records")
                    continue
                X0 = np.array([c["x0"] for _, c in recs])
                U = np.array([c["u"] for _, c in recs])
                flag = sorted(set(np.round(X0[:, COL], 5).tolist()))
                tail_nz = int((np.abs(X0[:, -4:]) > 1e-9).any(1).sum())
                pos0, r60 = predict(m, X0, U)
                X1 = X0.copy()
                X1[:, COL] = 1.0 - X1[:, COL]
                pos1, r61 = predict(m, X1, U)
                rep = np.array([100 * np.linalg.norm(pos0[i] - np.asarray(c["pred_h13"])) for i, (_, c) in enumerate(recs)])
                tip_as, tip_fl, land = [], [], []
                for i, (_, c) in enumerate(recs):
                    v = gram(c["pred_rot6"]).T @ (np.asarray(c["pred_htip"]) - np.asarray(c["pred_h13"]))
                    tip_as.append(pos0[i] + gram(r60[i]) @ v)
                    tip_fl.append(pos1[i] + gram(r61[i]) @ v)
                    land.append(np.asarray(c["land_htip"], float))
                tip_as, tip_fl, land = map(np.array, (tip_as, tip_fl, land))
                rec_err = np.array([c["pred_err_tip_cm"] for _, c in recs], float)
                d = 100 * (tip_fl - tip_as)
                e_as, e_fl = 100 * np.linalg.norm(land - tip_as, axis=1), 100 * np.linalg.norm(land - tip_fl, axis=1)
                z_as, z_fl = 100 * (land - tip_as)[:, 2], 100 * (land - tip_fl)[:, 2]
                succ = np.array([bool(r["success_45"]) for r, _ in recs])
                print(f"== {t} {cond} {st}: n {len(recs)}, x0[{COL}] values {flag}, walk tail nonzero {tail_nz}")
                print(f"  reproduction: recomputed vs recorded pred_h13 max {rep.max():.4f} cm; tip miss recomputed vs recorded "
                      f"max {np.abs(e_as - rec_err).max():.4f} cm")
                print(f"  |dpred tip| (flipped - as run) median {med(np.linalg.norm(d, axis=1))} cm, max "
                      f"{np.linalg.norm(d, axis=1).max():.2f}; dz median {med(d[:, 2])}, dxy median {med(np.linalg.norm(d[:, :2], axis=1))}")
                print(f"  tip miss 3-D median: as run {med(e_as)}, flipped {med(e_fl)} cm; flipped smaller in "
                      f"{int((e_fl < e_as).sum())}/{len(recs)}")
                print(f"  tip z landed - predicted median: as run {med(z_as)}, flipped {med(z_fl)} cm")
                for lab, sel in (("success", succ), ("failure", ~succ)):
                    if sel.any():
                        print(f"    {lab:7s} n {int(sel.sum()):2d}: miss as run {med(e_as[sel])}, flipped {med(e_fl[sel])}; "
                              f"z as run {med(z_as[sel])}, flipped {med(z_fl[sel])}")


if __name__ == "__main__":
    main(sys.argv[1])
