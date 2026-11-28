"""selfmodel_simpledata_vastgpu_20261127: three offline diagnostics of model D (user 2026-11-27: has D learned its data
fully, and is there room on the model side?), read-only, after the training:

  1. fit: D's error on its own training resets against the held-out ones (val, test_iid), and the error of no model at
     all (direct: the hand left where the command put it, data.py err_cm) beside it
  2. by reach: data3 first reaches in place / walk first (task walk, d3 walk), chained; data3b by kind (entry,
     pre-grasp, relative) -- sd_eval.py's cells
  3. the learning curve: E3_ensemble at frac 0.1, 0.3, 0.6 and 1.0 (seed 0, nested by reset) on data3 val and test_iid,
     and a power law e = c N^-alpha through the four medians

The statistics are sd_eval.py's (imported): kept segments (not fallen or lost, end settled), medians and p90, 95 %
intervals from 1000 resamples of the resets. The training split is subsampled to at most --train-resets resets (seed 0).

    cd <repo copy>; REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 LOCO_REPO=<repo copy> \
        $PY sdv_diag.py --models <train>/models_D_s0 --data3 <all.npz> --data3b <all.npz> --json <out>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ["LOCO_REPO"])
sys.path[:0] = [str(REPO / "scripts/experiments/selfmodel_simpledata_20261126")]
import sd_eval as SE  # noqa: E402  (data, train on its path)

DT, TR = SE.DT, SE.TR
FRACS = (("D", 1.0), ("D_f0.6", 0.6), ("D_f0.3", 0.3), ("D_f0.1", 0.1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--data3", type=Path, required=True)
    ap.add_argument("--data3b", type=Path, required=True)
    ap.add_argument("--train-resets", type=int, default=6000)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    models = [(n, a.models, f) for n, f in FRACS if (TR.model_dir("E3_ensemble", f, a.models) / "model.pt").exists()]
    print(f"models {[(n, f) for n, _, f in models]}; device {dev}; FDVEL {DT.FDVEL}", flush=True)
    out = dict(models=[(n, f) for n, _, f in models], sections=[], curve={})
    for name, path in (("data3", a.data3), ("data3b", a.data3b)):
        D = DT.load(str(path))
        sp = DT.splits(D)
        n_train = {}
        for split in ("train", "val", "test_iid"):
            idx = SE.kept(D, sp[split])
            if split == "train":  # at most --train-resets of the training resets, every segment of each kept
                rs = np.asarray(D["reset"])[idx]
                u = np.unique(rs)
                pick = set(np.random.default_rng(0).choice(u, min(len(u), a.train_resets), replace=False).tolist())
                idx = idx[np.isin(rs, list(pick))]
            if len(idx) == 0:
                print(f"\n== {name} {split}: no kept segments")
                continue
            g = lambda k: np.asarray(D[k])[idx]  # noqa: E731
            cells = [("all", "all", np.ones(len(idx), bool), SE.A3)]
            if name == "data3":
                wt = g("walk_task") if "walk_task" in D else np.zeros(len(idx))
                cells += [("start", "in place", g("walked") == 0, ("first",)),
                          ("start", "walk first, task walk", (g("walked") == 1) & (wt == 1), ("first",)),
                          ("start", "walk first, d3 walk", (g("walked") == 1) & (wt == 0), ("first",))]  # fmt: skip
            else:
                kind = g("kind")
                cells += [("kind", "entry", kind == SE.KIND["entry"], SE.A3), ("kind", "pre-grasp", kind == SE.KIND["pre"], SE.A3),
                          ("kind", "relative", kind == SE.KIND["rel"], SE.A3)]  # fmt: skip
            sec = SE.section(f"{name} {split}", D, idx, cells, models, dev, rng)
            out["sections"].append(sec)
            c = next(c for c in sec["cells"] if c["group"] == "all" and c["cell"] == "all")
            if name == "data3" and split in ("val", "test_iid"):
                out["curve"][split] = {m: c["point"][m] for m, _ in FRACS if m in c["point"]}
                out["curve"][split + "_ci"] = {m: c["ci"][m] for m, _ in FRACS if m in c["ci"]}
            n_train[split] = c["point"]
        if "train" in n_train and "val" in n_train and "D" in n_train["val"]:
            tr, va = n_train["train"]["D"], n_train["val"]["D"]
            print(f"\n{name}: D on its training resets {tr:.3f} cm, on val {va:.3f} cm, val / train {va / tr:.2f}; "
                  f"no model (direct) {n_train['val']['direct']:.3f} cm on val", flush=True)  # fmt: skip
        D = None  # free the arrays before the next file
    # the learning curve: N = training resets at each frac (nested), a least-squares line in log-log through the medians
    for split in ("val", "test_iid"):
        cv = out["curve"].get(split, {})
        fs = [(f, cv[m]) for m, f in FRACS if m in cv]
        if len(fs) >= 2:
            x, y = np.log([f for f, _ in fs]), np.log([e for _, e in fs])
            alpha, logc = np.polyfit(x, y, 1)
            out["curve"][split + "_fit"] = dict(alpha=float(-alpha), at_2x=float(np.exp(logc + alpha * np.log(2.0))))
            print(f"learning curve {split}: " + ", ".join(f"frac {f}: {e:.3f} cm" for f, e in sorted(fs)) +
                  f"; e ~ N^-{-alpha:.3f}, twice the data -> {np.exp(logc + alpha * np.log(2.0)):.3f} cm (extrapolated)")  # fmt: skip
    if a.json:
        a.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
