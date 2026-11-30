"""selfmodel_sonic_bigmodel_20261130: t3b_train.py E3_ensemble with each member's MLP width / depth and AdamW's weight decay
set from the command line (models.EndNet defaults 512 / 4, train.train's AdamW weight_decay 1e-5); everything else as
t3b_train.py (data.load, splits, seed, 30000 steps, batch 1024, cosine schedule, val every 2000 steps, best state)."""
import argparse, os, sys
from pathlib import Path
import torch
REPO = Path(os.environ.get("LOCO_REPO", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "scripts" / "experiments" / "reachwm_20261030"))
import data as DT  # noqa: E402
import train as TR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--width", type=int, default=512); ap.add_argument("--depth", type=int, default=4)
ap.add_argument("--wd", type=float, default=1e-5)
ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", required=True); ap.add_argument("--out-root", required=True)
a = ap.parse_args()
MOD = TR.M
init = MOD.EndNet.__init__
assert init.__defaults__ == (0, 512, 4), init.__defaults__
init.__defaults__ = (0, a.width, a.depth)
_AdamW = torch.optim.AdamW


class AdamWwd(_AdamW):
    def __init__(self, params, **kw):
        kw["weight_decay"] = a.wd
        super().__init__(params, **kw)


torch.optim.AdamW = AdamWwd
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = DT.load(a.data)
GD = MOD.tensors(D, dev, step=False)
print(f"width {a.width} depth {a.depth} weight decay {a.wd}; {len(D['n_steps'])} segments", flush=True)
TR.train("E3_ensemble", D, GD, a.frac, a.seed, None, None, dev, Path(a.out_root), None, 1e-3)
