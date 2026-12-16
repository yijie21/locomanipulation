"""Train the failure-risk predictor on Monte Carlo labels (ported from coevodagger/train_risk_predictor.py).

Reads every `shard_*.pt` under `--mc-dir` (written by `collect`), keeps the rows of `--tasks` (default
`manifest.PILOT_TASKS`, decision Q22 A), splits by episode (20 % validation), and writes `risk_best.pt` (lowest
validation BCE) and `risk_metrics.json` to `--out-dir`.

    python -m locomani.locoman.train_risk --mc-dir OUT/mc_shards --out-dir OUT/risk [--device cuda]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .collect import job_key
from .risk import FailureRiskPredictor, summarize_action_chunk

SPLIT_SEED = 20261214


def split_episodes(samples, seed=SPLIT_SEED):
    """Train and validation rows, grouped by episode so no episode is on both sides."""
    keys = sorted(set(map(job_key, samples)))
    if len(keys) < 2:
        raise ValueError("Need at least two episodes for grouped validation")
    np.random.default_rng(seed).shuffle(keys)
    val = set(keys[: max(1, round(0.2 * len(keys)))])
    train_rows, val_rows = [], []
    for row in samples:
        (val_rows if job_key(row) in val else train_rows).append(row)
    return train_rows, val_rows


def auroc(labels, scores):
    """AUROC for fractional labels: each MC fraction adds failure and success mass at the same score."""
    _, idx = np.unique(scores, return_inverse=True)
    pos = np.bincount(idx, weights=labels)
    neg = np.bincount(idx, weights=1 - np.asarray(labels))
    pairs = pos.sum() * neg.sum()
    if not pairs:
        return None
    return float(pos @ (neg.cumsum() - 0.5 * neg) / pairs)


def tensor_dataset(rows):
    return TensorDataset(
        torch.stack([torch.as_tensor(r["vis_tokens"]) for r in rows]),
        torch.stack([torch.as_tensor(r["prop_hist"]) for r in rows]),
        torch.from_numpy(np.stack([summarize_action_chunk(r["action_chunk"]) for r in rows])),
        *(torch.tensor([r[k] for r in rows]) for k in ("stage", "total_stages", "tick_frac")),
        torch.tensor([r["y"] for r in rows], dtype=torch.float32),
    )


def load_samples(mc_dir, tasks):
    tasks = set(tasks)
    rows = [
        r
        for path in sorted(Path(mc_dir).glob("shard_*.pt"))
        for r in torch.load(path, map_location="cpu", weights_only=True)
    ]
    return [r for r in rows if r["task_id"] in tasks]


def train(rows, out_dir, *, epochs=20, batch_size=32, lr=3e-4, device="cpu", seed=SPLIT_SEED):
    """Fit, keep the checkpoint with the lowest validation BCE; returns the metrics dict."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    torch.manual_seed(seed)
    out_dir = Path(out_dir)
    train_rows, val_rows = split_episodes(rows, seed)
    loader = DataLoader(tensor_dataset(train_rows), batch_size=batch_size, shuffle=True)
    valid = DataLoader(tensor_dataset(val_rows), batch_size=batch_size)
    metrics = dict(
        seed=seed,
        train_samples=len(train_rows),
        val_samples=len(val_rows),
        train_episodes=sorted(set(map(job_key, train_rows))),
        val_episodes=sorted(set(map(job_key, val_rows))),
        epochs=[],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    model = FailureRiskPredictor().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            *x, y = [t.to(device) for t in batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(*(v.to(device) for v in batch[:-1])).cpu() for batch in valid])
        labels = valid.dataset.tensors[-1]
        bce = loss_fn(logits, labels).item()
        prob = logits.sigmoid().numpy()
        y = labels.numpy()
        bins = np.minimum((prob * 10).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=prob - y)).sum() / len(y)
        result = dict(
            epoch=epoch,
            train_bce=total / len(train_rows),
            val_bce=bce,
            brier=float(np.mean((prob - y) ** 2)),
            auroc=auroc(y, prob),
            ece=float(ece),
        )
        metrics["epochs"].append(result)
        print(result, flush=True)
        if bce < best:
            best = bce
            metrics["best"] = result
            torch.save(model.state_dict(), out_dir / "risk_best.pt")
        (out_dir / "risk_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mc-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", help="task ids to train on (default: manifest.PILOT_TASKS)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = p.parse_args(argv)
    if args.epochs <= 0:
        p.error("--epochs must be positive")
    tasks = args.tasks
    if tasks is None:
        from .manifest import PILOT_TASKS

        tasks = PILOT_TASKS
    rows = load_samples(args.mc_dir, tasks)
    if not rows:
        p.error(f"no MC samples for {list(tasks)} under {args.mc_dir}")
    train(
        rows,
        args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
