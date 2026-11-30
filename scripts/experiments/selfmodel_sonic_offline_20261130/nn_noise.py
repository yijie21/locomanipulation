"""selfmodel_sonic_offline_20261130 check A (read only): how far apart the labels of two reaches lie whose inputs are
almost the same but which come from different resets (different histories) -- the part of the landing no model of
(start, command) can predict, extrapolated to zero input distance.

    cd <repo>; REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES=1 \
        $PY nn_noise.py --name <tag> --data <D's data spec> --out <json> [--n 20000]

Space: the model's inputs x0 (with the switches above) and the command u, each column standardized on the training split,
constant columns dropped, u's columns scaled by sqrt(n_x0 / n_u) so command and state weigh the same in total. Queries: up
to --n segments of the val split; reference: the training split; neighbour: the nearest training segment of another reset.
Label: the final acting-jaw point minus the command target, heading frame (data.py pos_f - target), cm.
Per chain (0 first reach, 1 chained) and all: the label difference |dy| in ten distance deciles (median, mean square), the
fit mean |dy|^2 = a + b d^2 on the lowest five deciles, floor RMS (3-D) = sqrt(a / 2), and its median equivalent for a
3-D Gaussian (0.888 x RMS).
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
import torch
REPO = Path(__file__).resolve().parents[3]
os.environ["LOCO_REPO"] = str(REPO)
sys.path.insert(0, str(REPO / "scripts" / "experiments" / "reachwm_20261030"))
import data as DT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=20000)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(0)
D = DT.load(a.data)
sp = DT.splits(D)
tr, va = sp["train"], sp["val"]
X = np.c_[np.asarray(D["x0"], np.float64), np.asarray(D["u"], np.float64)]
nx = np.asarray(D["x0"]).shape[1]
mu, sd = X[tr].mean(0), X[tr].std(0)
keep = sd > 1e-6
Z = (X - mu) / np.where(keep, sd, 1)
w = np.ones(X.shape[1]); w[nx:] = np.sqrt(keep[:nx].sum() / max(1, keep[nx:].sum()))
Z = (Z * w)[:, keep]
y = 100 * (np.asarray(D["pos_f"], np.float64) - np.asarray(D["target"], np.float64))
reset = np.asarray(D["reset"]).astype(np.int64)
chain = np.asarray(D["chain"]).astype(int)
q = np.sort(rng.choice(va, size=min(a.n, len(va)), replace=False))
T = torch.tensor(Z[tr], dtype=torch.float32, device=dev)
Q = torch.tensor(Z[q], dtype=torch.float32, device=dev)
rt, rq = torch.tensor(reset[tr], device=dev), torch.tensor(reset[q], device=dev)
tn = (T * T).sum(1)
best_d = torch.full((len(q),), float("inf"), device=dev); best_i = torch.zeros(len(q), dtype=torch.long, device=dev)
for s in range(0, len(q), 1024):
    qq = Q[s:s + 1024]; qn = (qq * qq).sum(1, keepdim=True)
    bd = torch.full((len(qq),), float("inf"), device=dev); bi = torch.zeros(len(qq), dtype=torch.long, device=dev)
    for t0 in range(0, len(T), 200_000):
        d2 = qn + tn[None, t0:t0 + 200_000] - 2 * qq @ T[t0:t0 + 200_000].T
        d2[rt[None, t0:t0 + 200_000] == rq[s:s + 1024, None]] = float("inf")
        v, i = d2.min(1)
        u = v < bd; bd[u], bi[u] = v[u], i[u] + t0
    best_d[s:s + 1024], best_i[s:s + 1024] = bd, bi
d = best_d.clamp_min(0).sqrt().cpu().numpy(); nn = tr[best_i.cpu().numpy()]
dy = np.linalg.norm(y[q] - y[nn], axis=1)
out = dict(name=a.name, data=a.data, n_train=int(len(tr)), n_query=int(len(q)), cols=int(keep.sum()), chains={})
print(f"{a.name}: train {len(tr)}, queries {len(q)}, {int(keep.sum())} columns; label |y| median {np.median(np.linalg.norm(y[q], axis=1)):.2f} cm")
for nm, m in (("all", np.ones(len(q), bool)), ("first reach", chain[q] == 0), ("chained", chain[q] > 0)):
    if m.sum() < 200:
        continue
    dd, ee = d[m], dy[m]
    edges = np.quantile(dd, np.linspace(0, 1, 11))
    rows = []
    for k in range(10):
        b = (dd >= edges[k]) & (dd <= edges[k + 1])
        rows.append(dict(d_med=float(np.median(dd[b])), dy_med=float(np.median(ee[b])), dy_ms=float((ee[b] ** 2).mean()), n=int(b.sum())))
    xs = np.array([r["d_med"] ** 2 for r in rows[:5]]); ys = np.array([r["dy_ms"] for r in rows[:5]])
    bfit, afit = np.polyfit(xs, ys, 1)
    floor_rms = float(np.sqrt(max(afit, 0) / 2))
    out["chains"][nm] = dict(n=int(m.sum()), deciles=rows, fit_a=float(afit), fit_b=float(bfit), floor_rms=floor_rms, floor_median_equiv=0.888 * floor_rms,
                             closest_decile_dy_med_over_sqrt2=rows[0]["dy_med"] / np.sqrt(2))
    print(f"  {nm:11s} n {int(m.sum()):6d}: deciles (d median: |dy| median) " + ", ".join(f"{r['d_med']:.1f}: {r['dy_med']:.2f}" for r in rows))
    print(f"  {'':11s} fit on the lowest five: a {afit:.3f} cm^2, b {bfit:.4f} -> floor RMS {floor_rms:.2f} cm, median equivalent {0.888 * floor_rms:.2f} cm;"
          f" closest decile |dy| / sqrt 2 {rows[0]['dy_med'] / np.sqrt(2):.2f} cm")
Path(a.out).write_text(json.dumps(out, indent=1))
