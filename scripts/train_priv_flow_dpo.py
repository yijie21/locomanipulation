"""Train anti-copycat hover-free reference teacher (SFT) and manifold-anchored Rectified Flow-DPO."""

from __future__ import annotations

import argparse
import json
import math
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_priv_flow_teacher import PrivFlowDiT, export_model

HIST_LAGS = (15, 10, 5, 0)
HORIZON = 40
ACTION_DIM = 78
OBS_DIM = 80


def compute_step_weights(obs: np.ndarray, ep_starts: np.ndarray, ep_lengths: np.ndarray, static_weight: float = 0.25) -> np.ndarray:
    """Downweight mid-episode quasi-static frames while keeping dynamic transitions and final 1s hold at 1.0."""
    weights = np.ones(len(obs), dtype=np.float32)
    for s0, length in zip(ep_starts, ep_lengths, strict=True):
        s0, length = int(s0), int(length)
        if length <= 60:
            continue
        ep = obs[s0 : s0 + length]
        v_body = np.linalg.norm(np.diff(ep[:, :29], axis=0), axis=1)
        # Protect final 50 ticks (1.0s post-release hold) at full weight 1.0.
        st_mask = v_body[:-50] < 0.008
        weights[s0 : s0 + len(st_mask)][st_mask] = float(static_weight)
    return weights


def apply_history_dropout(obs_norm: torch.Tensor, drop_prob: float) -> torch.Tensor:
    """Break copycat inertia by replacing past 3 history slots with current frame obs(t) with prob drop_prob."""
    if drop_prob <= 0.0:
        return obs_norm
    bs = obs_norm.shape[0]
    drop = torch.rand(bs, device=obs_norm.device) < drop_prob
    if not bool(drop.any()):
        return obs_norm
    out = obs_norm.clone().view(bs, 4, OBS_DIM)
    cur = out[drop, 3:4, :]
    out[drop, :3, :] = cur
    return out.view(bs, 4 * OBS_DIM)


def flow_dpo_loss(
    model: nn.Module,
    ref_model: nn.Module,
    obs_pos: torch.Tensor,
    act_pos: torch.Tensor,
    obs_neg: torch.Tensor,
    act_neg: torch.Tensor,
    *,
    beta: float = 15.0,
    sft_weight: float = 0.5,
    obs_sft: torch.Tensor | None = None,
    act_sft: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Manifold-anchored Rectified Flow-DPO loss with shared (t, z) and positive-winner SFT anchor."""
    bs = obs_pos.shape[0]
    device = obs_pos.device
    t = torch.rand(bs, device=device)
    z = torch.randn_like(act_pos)
    t3 = t[:, None, None]

    x_pos = torch.lerp(z, act_pos, t3)
    v_pos = act_pos - z
    x_neg = torch.lerp(z, act_neg, t3)
    v_neg = act_neg - z

    pred_pos = model(x_pos, t, obs_pos).float()
    pred_neg = model(x_neg, t, obs_neg).float()
    mse_pos_theta = ((pred_pos - v_pos.float()) ** 2).mean(dim=(1, 2))
    mse_neg_theta = ((pred_neg - v_neg.float()) ** 2).mean(dim=(1, 2))

    with torch.no_grad():
        ref_pos = ref_model(x_pos, t, obs_pos).float()
        ref_neg = ref_model(x_neg, t, obs_neg).float()
        mse_pos_ref = ((ref_pos - v_pos.float()) ** 2).mean(dim=(1, 2))
        mse_neg_ref = ((ref_neg - v_neg.float()) ** 2).mean(dim=(1, 2))

    diff = (mse_pos_theta - mse_pos_ref) - (mse_neg_theta - mse_neg_ref)
    loss_dpo = -F.logsigmoid(-beta * diff).mean()

    if obs_sft is not None and act_sft is not None:
        t_s = torch.rand(obs_sft.shape[0], device=device)
        z_s = torch.randn_like(act_sft)
        pred_s = model(torch.lerp(z_s, act_sft, t_s[:, None, None]), t_s, obs_sft).float()
        loss_sft = F.mse_loss(pred_s, (act_sft - z_s).float())
    else:
        loss_sft = mse_pos_theta.mean()

    loss_total = loss_dpo + float(sft_weight) * loss_sft
    metrics = dict(
        loss_total=float(loss_total.detach().item()),
        loss_dpo=float(loss_dpo.detach().item()),
        loss_sft=float(loss_sft.detach().item()),
        dpo_acc=float((diff < 0).float().mean().item()),
        margin=float((-diff).mean().item()),
        pos_mse=float(mse_pos_theta.mean().item()),
        neg_mse=float(mse_neg_theta.mean().item()),
    )
    return loss_total, metrics


def load_merged_sft_data(
    human_dataset: Path | None,
    winners_dirs: list[Path],
    *,
    task_filter: str | None = None,
    max_winner_sf: float = 0.25,
    max_winner_pause: float = 1.4,
    human_repeat: int = 2,
    static_weight: float = 0.25,
):
    obs_list, act_list, len_list = [], [], []
    n_human = 0
    if human_dataset is not None and human_dataset.exists():
        with np.load(human_dataset, allow_pickle=True) as d:
            starts, lengths = d["ep_starts"], d["ep_lengths"]
            h_obs, h_act = d["priv_obs"], d["actions"]
            tasks = d["ep_tasks"] if "ep_tasks" in d else None
            for i, (s0, length) in enumerate(zip(starts, lengths, strict=True)):
                if task_filter is not None and tasks is not None and str(tasks[i]) != task_filter:
                    continue
                s0, length = int(s0), int(length)
                for _ in range(human_repeat):
                    obs_list.append(np.asarray(h_obs[s0 : s0 + length], dtype=np.float32))
                    act_list.append(np.asarray(h_act[s0 : s0 + length], dtype=np.float32))
                    len_list.append(length)
                n_human += 1

    n_win = 0
    for wdir in winners_dirs:
        for fp in sorted(wdir.glob("*.npz")):
            if task_filter is not None and not fp.stem.startswith(f"{task_filter}_"):
                continue
            with np.load(fp) as w:
                if float(w["score"].item()) < 99.9:
                    continue
                if float(w["static_frac"].item()) > max_winner_sf:
                    continue
                if "max_pause_s" in w and float(w["max_pause_s"].item()) > max_winner_pause:
                    continue
                wo = np.asarray(w["priv_obs"], dtype=np.float32)
                wa = np.asarray(w["actions"], dtype=np.float32)
                if wo.ndim != 2 or wo.shape[1] != OBS_DIM or wa.shape != (len(wo), ACTION_DIM):
                    raise ValueError(f"Invalid winner shape in {fp}")
                obs_list.append(wo)
                act_list.append(wa)
                len_list.append(len(wo))
                n_win += 1

    if not obs_list:
        raise ValueError("No valid training episodes loaded for SFT")

    obs = np.concatenate(obs_list, axis=0)
    actions = np.concatenate(act_list, axis=0)
    lengths = np.asarray(len_list, dtype=np.int64)
    starts = lengths.cumsum() - lengths
    lo = np.repeat(starts, lengths)
    hi = np.repeat(starts + lengths - 1, lengths)
    weights = compute_step_weights(obs, starts, lengths, static_weight=static_weight)
    probs = weights / weights.sum()

    ticks = np.arange(len(obs))
    means, stds = [], []
    for lag in HIST_LAGS:
        frames = obs[np.maximum(ticks - lag, lo)]
        means.append(frames.mean(0, dtype=np.float64))
        stds.append(frames.std(0, dtype=np.float64))
    stats = [
        np.concatenate(means).astype(np.float32),
        np.concatenate(stds).clip(0.001).astype(np.float32),
        actions.mean(0, dtype=np.float64).astype(np.float32),
        actions.std(0, dtype=np.float64).clip(0.001).astype(np.float32),
    ]
    print(
        f"Loaded SFT data: human_eps={n_human} (x{human_repeat}), retimed_winners={n_win}, "
        f"total_eps={len(lengths)}, total_frames={len(obs)}, static_frac_downweighted={float((weights < 0.99).mean()):.3f}",
        flush=True,
    )
    return (obs, actions, lo, hi, probs), stats


def sample_sft_batch(data_tensors, probs_tensor, batch_size: int):
    obs, act, lo, hi = data_tensors
    ticks = torch.multinomial(probs_tensor, batch_size, replacement=True)
    history = torch.stack([(ticks - lag).maximum(lo[ticks]) for lag in HIST_LAGS], 1)
    chunk = ticks[:, None] + torch.arange(HORIZON, device=ticks.device)
    return obs[history].flatten(1), act[chunk.minimum(hi[ticks, None])]


def train_sft(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    (obs_np, act_np, lo_np, hi_np, probs_np), stats_np = load_merged_sft_data(
        args.human_dataset,
        args.winners_dirs,
        task_filter=args.task,
        max_winner_sf=args.max_winner_sf,
        max_winner_pause=args.max_winner_pause,
        human_repeat=args.human_repeat,
        static_weight=args.static_weight,
    )
    data = [torch.as_tensor(a, device=device) for a in (obs_np, act_np, lo_np, hi_np)]
    probs = torch.as_tensor(probs_np, dtype=torch.float32, device=device)
    om, osd, am, asd = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in stats_np]

    model = PrivFlowDiT().to(device)
    ema = deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(1, int(0.05 * args.max_steps))

    for step in range(args.max_steps):
        progress = max(0, step - warm) / max(1, args.max_steps - warm)
        opt.param_groups[0]["lr"] = args.lr * min(1, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * progress))
        obs, act = sample_sft_batch(data, probs, args.batch_size)
        obs = ((obs - om) / osd).clamp(-10, 10)
        obs = apply_history_dropout(obs, args.hist_drop_prob)
        if args.obs_noise > 0:
            obs = obs + args.obs_noise * torch.randn_like(obs)
        act = (act - am) / asd
        t = torch.rand(args.batch_size, device=device)
        z = torch.randn_like(act)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred = model(torch.lerp(z, act, t[:, None, None]), t, obs)
            loss = F.mse_loss(pred, act - z)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for target, param in zip(ema.parameters(), model.parameters(), strict=True):
                target.lerp_(param, 0.005)
        if (step + 1) % 500 == 0 or step == 0:
            print(f"[SFT] step={step + 1}/{args.max_steps} loss={loss.item():.5f}", flush=True)

    export_model(ema, [om, osd, am, asd], args.out_dir, ablation="none")


def train_dpo(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    meta = json.loads((args.ref_dir / "priv_flow_meta.json").read_text())
    om = torch.tensor(meta["obs_mean"], dtype=torch.float32, device=device)
    osd = torch.tensor(meta["obs_std"], dtype=torch.float32, device=device)
    am = torch.tensor(meta["act_mean"], dtype=torch.float32, device=device)
    asd = torch.tensor(meta["act_std"], dtype=torch.float32, device=device)

    ref_model = PrivFlowDiT().to(device)
    ref_model.load_state_dict(torch.load(args.ref_dir / "priv_flow.pt", map_location=device, weights_only=True))
    ref_model.eval().requires_grad_(False)

    model = deepcopy(ref_model).train().requires_grad_(True)
    ema = deepcopy(model).eval().requires_grad_(False)

    with np.load(args.pairs_npz) as pd:
        obs_pos = torch.as_tensor(pd["obs_pos"], dtype=torch.float32, device=device)
        act_pos = torch.as_tensor(pd["act_pos"], dtype=torch.float32, device=device)
        obs_neg = torch.as_tensor(pd["obs_neg"], dtype=torch.float32, device=device)
        act_neg = torch.as_tensor(pd["act_neg"], dtype=torch.float32, device=device)
        pair_w = (
            torch.as_tensor(pd["pair_weight"], dtype=torch.float32, device=device)
            if "pair_weight" in pd
            else torch.ones(len(obs_pos), dtype=torch.float32, device=device)
        )
    pair_probs = pair_w / pair_w.sum()
    print(f"Loaded {len(obs_pos)} Flow-DPO preference pairs from {args.pairs_npz}", flush=True)

    # Optional clean SFT anchor dataset to preserve full-trajectory fidelity alongside DPO pairs.
    sft_data = sft_probs = None
    if args.winners_dirs or args.human_dataset:
        (obs_np, act_np, lo_np, hi_np, probs_np), _ = load_merged_sft_data(
            args.human_dataset,
            args.winners_dirs,
            task_filter=args.task,
            max_winner_sf=args.max_winner_sf,
            max_winner_pause=args.max_winner_pause,
            human_repeat=args.human_repeat,
            static_weight=args.static_weight,
        )
        sft_data = [torch.as_tensor(a, device=device) for a in (obs_np, act_np, lo_np, hi_np)]
        sft_probs = torch.as_tensor(probs_np, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(1, int(0.08 * args.max_steps))

    for step in range(args.max_steps):
        progress = max(0, step - warm) / max(1, args.max_steps - warm)
        opt.param_groups[0]["lr"] = args.lr * min(1, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * progress))

        idx = torch.multinomial(pair_probs, args.batch_size, replacement=True)
        op = ((obs_pos[idx] - om) / osd).clamp(-10, 10)
        on = ((obs_neg[idx] - om) / osd).clamp(-10, 10)
        op = apply_history_dropout(op, args.hist_drop_prob)
        on = apply_history_dropout(on, args.hist_drop_prob)
        if args.obs_noise > 0:
            op = op + args.obs_noise * torch.randn_like(op)
            on = on + args.obs_noise * torch.randn_like(on)
        ap = (act_pos[idx] - am) / asd
        an = (act_neg[idx] - am) / asd

        obs_s = act_s = None
        if sft_data is not None:
            obs_s, act_s = sample_sft_batch(sft_data, sft_probs, args.batch_size)
            obs_s = ((obs_s - om) / osd).clamp(-10, 10)
            obs_s = apply_history_dropout(obs_s, args.hist_drop_prob)
            if args.obs_noise > 0:
                obs_s = obs_s + args.obs_noise * torch.randn_like(obs_s)
            act_s = (act_s - am) / asd

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, m = flow_dpo_loss(
                model,
                ref_model,
                op,
                ap,
                on,
                an,
                beta=args.beta,
                sft_weight=args.sft_weight,
                obs_sft=obs_s,
                act_sft=act_s,
            )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for target, param in zip(ema.parameters(), model.parameters(), strict=True):
                target.lerp_(param, 0.01)
        if (step + 1) % 200 == 0 or step == 0:
            print(
                f"[DPO] step={step + 1}/{args.max_steps} total={m['loss_total']:.4f} "
                f"dpo={m['loss_dpo']:.4f} sft={m['loss_sft']:.4f} acc={m['dpo_acc']:.3f} "
                f"margin={m['margin']:+.4f} pos={m['pos_mse']:.4f} neg={m['neg_mse']:.4f}",
                flush=True,
            )

    export_model(ema, [om, osd, am, asd], args.out_dir, ablation="none")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["sft", "dpo"], required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--task", default="R04")
    p.add_argument("--human-dataset", type=Path)
    p.add_argument("--winners-dirs", nargs="*", type=Path, default=[])
    p.add_argument("--human-repeat", type=int, default=2)
    p.add_argument("--max-winner-sf", type=float, default=0.25)
    p.add_argument("--max-winner-pause", type=float, default=1.4)
    p.add_argument("--static-weight", type=float, default=0.25)
    p.add_argument("--hist-drop-prob", type=float, default=0.5)
    p.add_argument("--obs-noise", type=float, default=0.015)
    p.add_argument("--max-steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    # DPO-specific args
    p.add_argument("--ref-dir", type=Path)
    p.add_argument("--pairs-npz", type=Path)
    p.add_argument("--beta", type=float, default=15.0)
    p.add_argument("--sft-weight", type=float, default=0.5)
    args = p.parse_args()

    if args.mode == "sft":
        train_sft(args)
    else:
        if args.ref_dir is None or args.pairs_npz is None:
            p.error("--ref-dir and --pairs-npz are required for --mode dpo")
        train_dpo(args)


if __name__ == "__main__":
    main()
