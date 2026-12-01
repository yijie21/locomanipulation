"""selfmodel_sonic_regdata_20261201: t3b_train.py E3_ensemble (width 512, depth 4) with one change at a time:
  --wd W        AdamW weight decay (train.train's is 1e-5)
  --dropout P   nn.Dropout(P) after every hidden SiLU of each member's MLP (wm.mlp); validation runs in eval mode
  --mid M       the training split's mid-trajectory segments (the spec's third and fourth files, mid_data3 / mid_data3b):
                all (as D_S), none, or quarter (a fixed random 25 %, seed 0); the val split is left as it is
Everything else as t3b_train.py (data.load, splits, seed, 30000 steps, batch 1024, schedule, val every 2000 steps)."""
import argparse, os, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
REPO = Path(os.environ.get("LOCO_REPO", Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(REPO / "scripts" / "experiments" / "reachwm_20261030"))
import data as DT  # noqa: E402
import train as TR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--wd", type=float, default=1e-5); ap.add_argument("--dropout", type=float, default=0.0)
ap.add_argument("--mid", choices=["all", "none", "quarter"], default="all")
ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--data", required=True); ap.add_argument("--out-root", required=True)
a = ap.parse_args()
MOD = TR.M
if a.dropout > 0:
    WMM = MOD.WMM
    mlp0 = WMM.mlp

    def mlp(i, o, width=512, depth=4):
        layers, d = [], i
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU(), nn.Dropout(a.dropout)]
            d = width
        return nn.Sequential(*layers, nn.Linear(d, o))

    WMM.mlp = mlp
if a.wd != 1e-5:
    _AdamW = torch.optim.AdamW

    class AdamWwd(_AdamW):
        def __init__(self, params, **kw):
            kw["weight_decay"] = a.wd
            super().__init__(params, **kw)

    torch.optim.AdamW = AdamWwd
files = a.data.split(",")
counts = [len(np.load(f, allow_pickle=True)["n_steps"]) for f in files]
dev = "cuda" if torch.cuda.is_available() else "cpu"
D = DT.load(a.data)
assert len(D["n_steps"]) == sum(counts), (len(D["n_steps"]), counts)
is_mid = np.zeros(sum(counts), bool)
is_mid[sum(counts[:2]):] = True  # the spec's files 3 and 4 are the mid files
if a.mid != "all":
    keep_mid = np.zeros(len(is_mid), bool)
    if a.mid == "quarter":
        keep_mid[is_mid] = np.random.default_rng(0).random(int(is_mid.sum())) < 0.25
    drop = is_mid & ~keep_mid
    splits0 = DT.splits

    def splits(Dd, frac=1.0):
        out = splits0(Dd, frac)
        out["train"] = out["train"][~drop[out["train"]]]
        return out

    DT.splits = splits
    TR.DT.splits = splits
GD = MOD.tensors(D, dev, step=False)
sp = DT.splits(D, a.frac)
print(f"wd {a.wd} dropout {a.dropout} mid {a.mid}; segments {len(D['n_steps'])} (files {counts}); train {len(sp['train'])} "
      f"(mid {int(is_mid[sp['train']].sum())}), val {len(sp['val'])} (mid {int(is_mid[sp['val']].sum())})", flush=True)
TR.train("E3_ensemble", D, GD, a.frac, a.seed, None, None, dev, Path(a.out_root), None, 1e-3)
