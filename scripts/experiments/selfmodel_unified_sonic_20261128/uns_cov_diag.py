"""selfmodel_unified_sonic_20261128, follow-up diagnosis (2026-11-30, read only): why only 30-42 % of SONIC's SIMPLE reaches
start inside D_S's data (scmp_range.py's "in range"), and what the uncovered starts differ in.

    cd <repo>; REACHWM_GOAL_REF=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 REACHWM_WALKED0=1 PYTHONPATH=src \
        CUDA_VISIBLE_DEVICES= $PY uns_cov_diag.py --range <run>/range.json --corr <run>/corr_RD --out <dir>

For every recorded task reach (the arm's corr records, as scmp_range.py reads them):
  1. the 39 range quantities against the training set's 0.5 / 99.5 % limits, per quantity: how many reaches fall outside,
     on which side, and the task's median against the training limits (joints named in the record's order, IsaacLab);
  2. the nearest training segment in the standardized x0 space (scmp_range.py's space: training mean / std, constant columns
     dropped), and each x0 column group's share of that squared distance (median over reaches), first reach and entry apart;
  3. the same shares for 2000 training segments to their nearest segment of another reset (what a covered start looks like).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(os.environ.get("LOCO_REPO", Path(__file__).resolve().parents[3]))
os.environ["LOCO_REPO"] = str(REPO)
sys.path[:0] = [str(REPO / "scripts" / "experiments" / "selfmodel_simpledata_20261126"), str(REPO / "src")]
import sd_range as SR  # noqa: E402

DT = SR.DT
from locomani.primitives.g1_joints import MUJOCO_JOINT_NAMES, MUJOCO_TO_ISAACLAB  # noqa: E402

JN = [MUJOCO_JOINT_NAMES[i].replace("_joint", "") for i in MUJOCO_TO_ISAACLAB]  # the record's (IsaacLab) order


def groups(ncol: int) -> dict:
    """x0 column groups (data.py: S[k0], S[k0-1], S[k0-2] of 65, jaw0 3, rot0 6, walked, chain; GOAL_REF 68; APPROACH 4)."""
    g = {}
    for r, nm in enumerate(("now", "prev1", "prev2")):
        b = 65 * r
        g[f"{nm} joint angles"] = range(b, b + 29)
        g[f"{nm} joint velocities"] = range(b + 29, b + 58)
        g[f"{nm} gravity dir"] = range(b + 58, b + 61)
        g[f"{nm} pelvis ang vel"] = range(b + 61, b + 64)
        g[f"{nm} pelvis height"] = range(b + 64, b + 65)
    g["hand point (jaw0)"] = range(195, 198)
    g["wrist rot (rot0)"] = range(198, 204)
    g["walked, chain"] = range(204, 206)
    g["plan joints (ref_q)"] = range(206, 235)
    g["plan - start joints"] = range(235, 264)
    g["plan pelvis / heading"] = range(264, 273)
    g["plan duration"] = range(273, 274)
    if ncol > 274:
        g["walk features"] = range(274, ncol)
    return g


def nearest(Q: torch.Tensor, T: torch.Tensor, chunk: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    best_d = torch.full((len(Q),), float("inf"))
    best_i = torch.zeros(len(Q), dtype=torch.long)
    qn = (Q * Q).sum(1, keepdim=True)
    for s in range(0, len(T), chunk):
        t = T[s : s + chunk]
        d = qn + (t * t).sum(1)[None] - 2 * Q @ t.T
        v, i = d.min(1)
        upd = v < best_d
        best_d[upd], best_i[upd] = v[upd], i[upd] + s
    return best_d.clamp_min(0).sqrt().numpy(), best_i.numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--range", type=Path, required=True)
    ap.add_argument("--corr", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    rng = np.random.default_rng(0)
    rj = json.loads(a.range.read_text())
    DTr = DT.load(rj["train"])
    tr = DT.splits(DTr)["train"]
    qt = SR.quantities(DTr, tr)
    lim = {g: (np.percentile(v, 0.5, axis=0), np.percentile(v, 99.5, axis=0)) for g, v in qt.items()}
    X = np.asarray(DTr["x0"])[tr].astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    keep = sd > 1e-6
    Z = (X - mu) / np.where(keep, sd, 1)
    T = torch.tensor(Z[:, keep], dtype=torch.float32)
    rtr = np.asarray(DTr["reset"])[tr]
    print(f"training {len(tr)} segments, x0 {X.shape[1]} columns ({int(keep.sum())} kept), nn p99 from range.json {rj['nn_p99']:.2f}", flush=True)
    G = groups(X.shape[1])
    kept_idx = np.where(keep)[0]
    gcols = {nm: [j for j, c in enumerate(kept_idx) if c in set(cols)] for nm, cols in G.items()}

    fs = sorted(glob.glob(str(a.corr / "data" / "*.npz")))
    D = DT.load(",".join(fs))
    n = len(np.asarray(D["x0"]))
    idx = np.arange(n)
    q = SR.quantities(D, idx)
    chain = np.asarray(D["chain"]).astype(int)
    # the task of every record from its reset id
    rid = np.asarray(D["reset"]).astype(np.int64)
    tid = (rid // 1000) % 1000  # scmp_correct: 1e6 * arm + 1000 * task index + 100 * level + index
    TN = {0: "XMovePick", 1: "XMoveBendPick", 2: "BendPick", 3: "TabletopGrasp"}
    task = np.array([TN.get(int(t), str(t)) for t in tid])
    out = {"n": int(n), "quantities": {}, "nn": {}}

    # 1. the 39 quantities
    lines = []
    names = {"joints": JN, "pelvis": ["pelvis height", "gravity x", "gravity y", "gravity z"],
             "hands": [f"{s} hand {c}" for s in ("left", "right") for c in ("fwd", "left", "z")]}
    for ch in (0, 1):
        m = chain == ch
        lines.append(f"-- {'first reach (pregrasp)' if ch == 0 else 'entry'}: {int(m.sum())} reaches")
        rows = []
        for g in ("joints", "pelvis", "hands"):
            v = q[g][m]
            lo, hi = lim[g]
            for k in range(v.shape[1]):
                below, above = int((v[:, k] < lo[k]).sum()), int((v[:, k] > hi[k]).sum())
                if below + above:
                    rows.append((below + above, f"{names[g][k]:28s} out {below + above:3d} (below {below}, above {above});"
                                 f" task median {np.median(v[:, k]):+.3f}, training 0.5-99.5 % [{lo[k]:+.3f}, {hi[k]:+.3f}],"
                                 f" training median {np.median(qt[g][:, k]):+.3f}"))
        for _, s in sorted(rows, reverse=True)[:14]:
            lines.append("  " + s)
    out["quantities"] = lines

    # 2. nearest training segment and the groups' shares
    Xq = np.asarray(D["x0"]).astype(np.float64)
    Zq = (Xq - mu) / np.where(keep, sd, 1)
    Qt = torch.tensor(Zq[:, keep], dtype=torch.float32)
    d, nn_i = nearest(Qt, T)
    diff2 = (Qt.numpy() - T[nn_i].numpy()) ** 2

    def shares(df2: np.ndarray) -> dict:
        tot = df2.sum(1, keepdims=True)
        return {nm: float(np.median(df2[:, c].sum(1) / tot[:, 0])) for nm, c in gcols.items() if c}

    for ch in (0, 1):
        for tname in ("all",) + tuple(TN.values()):
            m = (chain == ch) & ((task == tname) | (tname == "all"))
            if not m.any():
                continue
            sh = shares(diff2[m])
            top = sorted(sh.items(), key=lambda x: -x[1])[:6]
            out["nn"][f"{ch}_{tname}"] = dict(n=int(m.sum()), nn_median=float(np.median(d[m])), share=sh)
            print(f"{'first' if ch == 0 else 'entry'} {tname:14s} n {int(m.sum()):3d} nn median {np.median(d[m]):6.2f} | "
                  + ", ".join(f"{k} {v:.0%}" for k, v in top), flush=True)

    # 3. covered starts for reference: training segments to their nearest of another reset
    pick = rng.choice(len(tr), 2000, replace=False)
    Tp = T[pick]
    # the nearest of another reset: the 32 nearest, the first from another reset
    K = 32
    bd = torch.full((len(Tp), K), float("inf")); bi = torch.zeros((len(Tp), K), dtype=torch.long)
    qn = (Tp * Tp).sum(1, keepdim=True)
    for s0 in range(0, len(T), 200_000):
        t = T[s0 : s0 + 200_000]
        dm = qn + (t * t).sum(1)[None] - 2 * Tp @ t.T
        v, i = dm.topk(min(K, dm.shape[1]), dim=1, largest=False)
        cv, ci = torch.cat([bd, v], 1), torch.cat([bi, i + s0], 1)
        o = cv.argsort(1)[:, :K]
        bd, bi = cv.gather(1, o), ci.gather(1, o)
    bi_np = bi.numpy()
    ii = np.array([next((bi_np[j, k] for k in range(K) if rtr[bi_np[j, k]] != rtr[pick[j]]), bi_np[j, -1]) for j in range(len(pick))])
    dd = np.sqrt(((Tp.numpy() - T[ii].numpy()) ** 2).sum(1))
    sh = shares((Tp.numpy() - T[ii].numpy()) ** 2)
    top = sorted(sh.items(), key=lambda x: -x[1])[:6]
    out["nn"]["training"] = dict(n=2000, nn_median=float(np.median(dd)), share=sh)
    print(f"training (other reset) n 2000 nn median {np.median(dd):6.2f} | " + ", ".join(f"{k} {v:.0%}" for k, v in top), flush=True)
    for s in lines:
        print(s)
    (a.out / "cov_diag.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
