"""selfmodel_sonic_offline_20261130 check B1: t3b_train.py E3_ensemble with x0's two history rows (S[k0-1], S[k0-2],
columns 65:195) replaced by copies of the row at the command, so the model keeps the start and its velocity (FDVEL's
backward difference is computed before) but nothing earlier. Everything else as t3b_train.py (data.load, splits, seed,
schedule, val, best state)."""
import argparse, os, sys
from pathlib import Path
import numpy as np
import torch
REPO = Path(os.environ.get("LOCO_REPO", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "scripts" / "experiments" / "reachwm_20261030"))
sys.path.insert(0, str(REPO / "scripts" / "experiments" / "selfmodel_train3b_20261125"))
import data as DT  # noqa: E402
import train as TR  # noqa: E402
import t3b_train as T3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", required=True); ap.add_argument("--out-root", required=True)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = DT.load(a.data)
x0 = np.asarray(D["x0"]).copy()
x0[:, 65:130] = x0[:, 0:65]; x0[:, 130:195] = x0[:, 0:65]
D["x0"] = x0.astype(np.float32)
print(f"history rows replaced by the command row: x0 {x0.shape}", flush=True)
GD = TR.M.tensors(D, dev, step=False)
print(f"{len(D['n_steps'])} segments, splits { {k: len(v) for k, v in DT.splits(D).items()} }", flush=True)
TR.train("E3_ensemble", D, GD, a.frac, a.seed, None, None, dev, Path(a.out_root), None, 1e-3)
