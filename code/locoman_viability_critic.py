"""50 Hz Zero-Oracle Dual-Head Whole-Body Viability Critic V_phi(o_t, p_{t-H:t}, a_{t:t+K}).

Predicts:
  - v_dyn  in [0, 1]: probability of maintaining dynamic bipedal balance (no fall over next 1.5s)
  - v_prog in [0, 1]: probability of breaking stance/manipulation stasis and making task progress

Trained jointly with binary cross-entropy on rollout trajectories + a same-state counterfactual
ranking margin loss on boundary-rewound (failed branch vs. SONIC-rescued branch) pairs.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

PROP_DIM = 118
PROP_HIST = 16       # 0.32s @ 50 Hz
ACT_CHUNK_LEN = 16   # 0.32s @ 50 Hz
ACT_FEAT_DIM = 134   # mean_token(64) + end_minus_start_token(64) + std_token_norm(2) + hand_start_end(4)
IMG_H = 64
IMG_W = 112


def preprocess_ego_thumb(ego_rgb: np.ndarray) -> np.ndarray:
    """Downsample 376x672x3 RGB to 3x64x112 float32 in [0, 1]."""
    small = cv2.resize(ego_rgb, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return (np.transpose(small, (2, 0, 1)).astype(np.float32) / 255.0)


def summarize_action_chunk(act_seq: np.ndarray) -> np.ndarray:
    """Summarize [K, 66] action chunk into 134-D compact representation."""
    arr = np.asarray(act_seq, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    tok = arr[:, :64]
    hands = arr[:, 64:66]
    mean_tok = tok.mean(axis=0)
    delta_tok = tok[-1] - tok[0]
    tok_norms = np.array([float(np.linalg.norm(mean_tok)), float(tok.std())], dtype=np.float32)
    hand_feat = np.array([hands[0, 0], hands[0, 1], hands[-1, 0], hands[-1, 1]], dtype=np.float32)
    return np.concatenate([mean_tok, delta_tok, tok_norms, hand_feat]).astype(np.float32)


class WholeBodyViabilityCritic(nn.Module):
    """Lightweight 50 Hz Zero-Oracle Dual-Head Viability Critic (<0.4 ms GPU inference)."""

    def __init__(self) -> None:
        super().__init__()
        self.vis_enc = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Linear(64 * 6, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.prop_enc = nn.Sequential(
            nn.Conv1d(PROP_DIM, 128, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.act_enc = nn.Sequential(
            nn.Linear(ACT_FEAT_DIM, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(128 * 2, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(128 * 3, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.head_dyn = nn.Linear(128, 1)
        self.head_prog = nn.Linear(128, 1)

    def forward(self, img: torch.Tensor, prop_seq: torch.Tensor, act_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # prop_seq: [B, T, PROP_DIM] -> [B, PROP_DIM, T]
        zv = self.vis_enc(img)
        zp = self.prop_enc(prop_seq.transpose(1, 2))
        za = self.act_enc(act_feat)
        zs = self.state_proj(torch.cat([zv, zp], dim=-1))
        # Multiplicative state-action interaction zs * za prevents state-independent action ranking
        h = self.trunk(torch.cat([zs, za, zs * za], dim=-1))
        return self.head_dyn(h).squeeze(-1), self.head_prog(h).squeeze(-1)

    @torch.no_grad()
    def predict_probs(
        self,
        ego_rgb: np.ndarray,
        prop_hist_16: np.ndarray,
        act_chunks_batch: list[np.ndarray],
        device: str | torch.device = "cuda:0",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate M candidate action chunks in one single batched 50 Hz forward pass (<0.4 ms)."""
        self.eval()
        M = len(act_chunks_batch)
        img_1 = torch.from_numpy(preprocess_ego_thumb(ego_rgb)).to(device)[None, ...].expand(M, -1, -1, -1)
        prop_1 = torch.from_numpy(np.asarray(prop_hist_16, dtype=np.float32)).to(device)[None, ...].expand(M, -1, -1)
        act_m = torch.from_numpy(np.stack([summarize_action_chunk(a) for a in act_chunks_batch])).to(device)
        ld, lp = self.forward(img_1, prop_1, act_m)
        return torch.sigmoid(ld).cpu().numpy(), torch.sigmoid(lp).cpu().numpy()


def train_viability_critic(
    dataset_npz: Path,
    out_ckpt: Path,
    device: str = "cuda:0",
    epochs: int = 28,
    batch_size: int = 128,
    lr: float = 4e-4,
) -> dict[str, float]:
    data = np.load(dataset_npz)
    imgs = torch.from_numpy(data["imgs"].astype(np.float32))
    props = torch.from_numpy(data["props"].astype(np.float32))
    acts = torch.from_numpy(data["acts"].astype(np.float32))
    y_dyn = torch.from_numpy(data["y_dyn"].astype(np.float32))
    y_prog = torch.from_numpy(data["y_prog"].astype(np.float32))

    has_pairs = "pair_imgs" in data and len(data["pair_imgs"]) > 0
    if has_pairs:
        p_imgs = torch.from_numpy(data["pair_imgs"].astype(np.float32)).to(device)
        p_props = torch.from_numpy(data["pair_props"].astype(np.float32)).to(device)
        p_act_pos = torch.from_numpy(data["pair_act_pos"].astype(np.float32)).to(device)
        p_act_neg = torch.from_numpy(data["pair_act_neg"].astype(np.float32)).to(device)
        p_is_dyn = torch.from_numpy(data["pair_is_dyn"].astype(np.float32)).to(device)

    N = len(imgs)
    perm = torch.randperm(N)
    n_val = max(32, int(0.15 * N))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_loader = DataLoader(
        TensorDataset(imgs[tr_idx], props[tr_idx], acts[tr_idx], y_dyn[tr_idx], y_prog[tr_idx]),
        batch_size=batch_size,
        shuffle=True,
    )

    model = WholeBodyViabilityCritic().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Class balance weights
    pos_d = float(y_dyn[tr_idx].mean().clamp(0.05, 0.95))
    pos_p = float(y_prog[tr_idx].mean().clamp(0.05, 0.95))
    pw_d = torch.tensor([(1.0 - pos_d) / pos_d], device=device)
    pw_p = torch.tensor([(1.0 - pos_p) / pos_p], device=device)

    for ep in range(epochs):
        model.train()
        for bi, bp, ba, bd, bpr in tr_loader:
            bi, bp, ba, bd, bpr = bi.to(device), bp.to(device), ba.to(device), bd.to(device), bpr.to(device)
            ld, lp = model(bi, bp, ba)
            loss_bce = F.binary_cross_entropy_with_logits(ld, bd, pos_weight=pw_d) + F.binary_cross_entropy_with_logits(lp, bpr, pos_weight=pw_p)

            loss_cf = torch.tensor(0.0, device=device)
            if has_pairs:
                # Sample up to 64 same-state counterfactual pairs per step
                k = min(64, len(p_imgs))
                cidx = torch.randint(0, len(p_imgs), (k,), device=device)
                ld_pos, lp_pos = model(p_imgs[cidx], p_props[cidx], p_act_pos[cidx])
                ld_neg, lp_neg = model(p_imgs[cidx], p_props[cidx], p_act_neg[cidx])
                vd_pos, vp_pos = torch.sigmoid(ld_pos), torch.sigmoid(lp_pos)
                vd_neg, vp_neg = torch.sigmoid(ld_neg), torch.sigmoid(lp_neg)
                margin_dyn = F.relu(0.30 - (vd_pos - vd_neg)) * p_is_dyn[cidx]
                margin_prog = F.relu(0.30 - (vp_pos - vp_neg)) * (1.0 - p_is_dyn[cidx])
                loss_cf = (margin_dyn + margin_prog).mean()

            loss = loss_bce + 1.5 * loss_cf
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        vi, vp_t, va, vd_t, vpr_t = (
            imgs[val_idx].to(device),
            props[val_idx].to(device),
            acts[val_idx].to(device),
            y_dyn[val_idx].to(device),
            y_prog[val_idx].to(device),
        )
        ld, lp = model(vi, vp_t, va)
        acc_dyn = float(((torch.sigmoid(ld) >= 0.5) == (vd_t >= 0.5)).float().mean().item())
        acc_prog = float(((torch.sigmoid(lp) >= 0.5) == (vpr_t >= 0.5)).float().mean().item())
        cf_rank_acc = 0.0
        if has_pairs:
            ld_pos, lp_pos = model(p_imgs, p_props, p_act_pos)
            ld_neg, lp_neg = model(p_imgs, p_props, p_act_neg)
            s_pos = p_is_dyn * ld_pos + (1.0 - p_is_dyn) * lp_pos
            s_neg = p_is_dyn * ld_neg + (1.0 - p_is_dyn) * lp_neg
            cf_rank_acc = float((s_pos > s_neg).float().mean().item())

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_ckpt)
    stats = {
        "n_samples": int(N),
        "n_cf_pairs": int(len(data["pair_imgs"])) if has_pairs else 0,
        "val_acc_dyn": round(acc_dyn, 4),
        "val_acc_prog": round(acc_prog, 4),
        "cf_pair_ranking_acc": round(cf_rank_acc, 4),
    }
    print(f"[ViabilityCritic] Saved {out_ckpt}: {stats}", flush=True)
    return stats
