import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .manifest import job_key
from .risk_predictor import FailureRiskPredictor, summarize_action_chunk


def split_episodes(samples, seed=20261214):
    keys = sorted(set(map(job_key, samples)))
    if len(keys) < 2:
        raise ValueError("Need at least two failed episodes for grouped validation")
    np.random.default_rng(seed).shuffle(keys)
    val = set(keys[:max(1, round(.2 * len(keys)))])
    train_rows, val_rows = [], []
    for row in samples:
        (val_rows if job_key(row) in val else train_rows).append(row)
    return train_rows, val_rows


def auroc(labels, scores):
    # Each MC fraction contributes failure and success mass at the same score.
    _, idx = np.unique(scores, return_inverse=True)
    pos = np.bincount(idx, weights=labels)
    neg = np.bincount(idx, weights=1 - np.asarray(labels))
    pairs = pos.sum() * neg.sum()
    if not pairs:
        return None
    return float(pos @ (neg.cumsum() - .5 * neg) / pairs)


def dataset(rows):
    return TensorDataset(
        torch.stack([r["vis_tokens"] for r in rows]),
        torch.stack([r["prop_hist"] for r in rows]),
        torch.from_numpy(np.stack([summarize_action_chunk(r["action_chunk"]) for r in rows])),
        *(torch.tensor([r[k] for r in rows]) for k in ("stage", "total_stages", "tick_frac")),
        torch.tensor([r["y"] for r in rows], dtype=torch.float32))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mc-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=20261214)
    args = p.parse_args()
    assert args.epochs > 0
    torch.manual_seed(args.seed)
    rows = [r for path in sorted(args.mc_dir.glob("shard_*.pt"))
            for r in torch.load(path, map_location="cpu", weights_only=True)]
    train, val = split_episodes(rows, args.seed)
    loader = DataLoader(dataset(train), batch_size=args.batch_size, shuffle=True)
    valid = DataLoader(dataset(val), batch_size=args.batch_size)
    metrics = dict(seed=args.seed, train_samples=len(train), val_samples=len(val),
                   train_episodes=sorted(set(map(job_key, train))), val_episodes=sorted(set(map(job_key, val))),
                   epochs=[])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = FailureRiskPredictor().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    best = float("inf")
    for epoch in range(1, args.epochs+1):
        model.train()
        total = 0.
        for batch in loader:
            *x, y = [t.to(args.device) for t in batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(*x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(*(v.to(args.device) for v in batch[:-1])).cpu() for batch in valid])
        labels = valid.dataset.tensors[-1]
        bce = loss_fn(logits, labels).item()
        prob = logits.sigmoid().numpy()
        y = labels.numpy()
        bins = np.minimum((prob * 10).astype(int), 9)
        ece = np.abs(np.bincount(bins, weights=prob-y)).sum() / len(y)
        result = dict(epoch=epoch, train_bce=total/len(train), val_bce=bce,
                      brier=float(np.mean((prob-y)**2)), auroc=auroc(y, prob), ece=float(ece))
        metrics["epochs"].append(result)
        print(result, flush=True)
        if bce < best:
            best = bce
            metrics["best"] = result
            torch.save(model.state_dict(), args.out_dir / "risk_best.pt")
        (args.out_dir / "risk_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
