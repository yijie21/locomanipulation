"""End-to-End Differentiable 50 Hz Bilinear Whole-Body Viability Critic V_phi & Latent CBF.

Supports:
  1. Cached visual-proprioceptive state embedding zs = Enc(o_t, p_{t-16:t}) for sub-millisecond
     multi-particle action-space gradient optimization.
  2. Differentiable 40-step (0.80s) 4-segment temporal pooling [0:10, 10:20, 20:30, 30:40] -> 264-D
     with multiplicative state-action interaction cat([zs, za, zs * za]).
  3. Riemannian Projected Adam Gradient Ascent in SONIC's 16-D Manipulation-Null Tangent Subspace T_perp.
  4. 50 Hz Differentiable Latent Control-Barrier Function (CBF) Projection without any external planner.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sonic_latent_manifold import CRITIC_HORIZON, SonicTangentManifold, fsq_project_ste

PROP_HIST = 16
PROP_DIM = 124
ACT_DIM = 66
ACT_FEAT_DIM = 4 * ACT_DIM  # 264-D differentiable 4-segment temporal summary over 40 steps (0.80s)


def preprocess_ego_thumb(ego_rgb_u8: np.ndarray) -> np.ndarray:
    """Resize 376x672 RGB -> 48x84 float32 in [0, 1], CHW [3, 48, 84]."""
    small = cv2.resize(ego_rgb_u8, (84, 48), interpolation=cv2.INTER_AREA)
    return (small.astype(np.float32) / 255.0).transpose(2, 0, 1)


def pad_or_trim_40_np(act_chunk: np.ndarray) -> np.ndarray:
    arr = np.asarray(act_chunk, dtype=np.float32)
    if len(arr) < CRITIC_HORIZON:
        pad = np.repeat(arr[-1:], CRITIC_HORIZON - len(arr), axis=0)
        arr = np.concatenate([arr, pad], axis=0)
    return arr[:CRITIC_HORIZON]


def summarize_action_chunk40_np(act_chunk: np.ndarray) -> np.ndarray:
    """NumPy equivalent of differentiable 4-segment 40-step summary -> [264]."""
    arr = pad_or_trim_40_np(act_chunk)
    s0 = arr[0:10].mean(axis=0)
    s1 = arr[10:20].mean(axis=0)
    s2 = arr[20:30].mean(axis=0)
    s3 = arr[30:40].mean(axis=0)
    return np.concatenate([s0, s1, s2, s3], axis=0).astype(np.float32)


def summarize_action_chunk40_torch(act_batch: torch.Tensor) -> torch.Tensor:
    """Pure differentiable PyTorch 4-segment summary: [B, >=40, 66] -> [B, 264]."""
    if act_batch.shape[1] < CRITIC_HORIZON:
        pad_n = CRITIC_HORIZON - act_batch.shape[1]
        act_batch = torch.cat([act_batch, act_batch[:, -1:, :].expand(-1, pad_n, -1)], dim=1)
    a40 = act_batch[:, :CRITIC_HORIZON, :]
    s0 = a40[:, 0:10, :].mean(dim=1)
    s1 = a40[:, 10:20, :].mean(dim=1)
    s2 = a40[:, 20:30, :].mean(dim=1)
    s3 = a40[:, 30:40, :].mean(dim=1)
    return torch.cat([s0, s1, s2, s3], dim=-1)


class DifferentiableViabilityCritic(nn.Module):
    """50 Hz Dual-Head Bilinear Whole-Body Viability Critic V_phi(o_t, p_{t-16:t}, a_{t:t+40})."""

    def __init__(self) -> None:
        super().__init__()
        self.vis_enc = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 3)),
            nn.Flatten(),
            nn.Linear(64 * 6, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.prop_enc = nn.Sequential(
            nn.Conv1d(PROP_DIM, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(96, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.state_proj = nn.Sequential(
            nn.Linear(128 + 96, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.act_enc = nn.Sequential(
            nn.Linear(ACT_FEAT_DIM, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
        )
        self.trunk = nn.Sequential(
            nn.Linear(192 * 3, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.head_dyn = nn.Linear(128, 1)
        self.head_prog = nn.Linear(128, 1)

    def encode_state_tensors(self, img_bchw: torch.Tensor, prop_btd: torch.Tensor) -> torch.Tensor:
        zv = self.vis_enc(img_bchw)
        zp = self.prop_enc(prop_btd.transpose(1, 2))
        return self.state_proj(torch.cat([zv, zp], dim=-1))

    @torch.no_grad()
    def encode_state_live(
        self,
        ego_rgb_u8: np.ndarray,
        prop_hist_16: np.ndarray,
        device: str | torch.device = 'cuda:0',
    ) -> torch.Tensor:
        self.eval()
        img_1 = torch.from_numpy(preprocess_ego_thumb(ego_rgb_u8)).to(device=device, dtype=torch.float32)[None, ...]
        prop_1 = torch.from_numpy(np.asarray(prop_hist_16, dtype=np.float32)).to(device=device, dtype=torch.float32)[None, ...]
        return self.encode_state_tensors(img_1, prop_1)  # [1, 192]

    def forward_from_zs_and_feat(self, zs: torch.Tensor, act_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if zs.shape[0] == 1 and act_feat.shape[0] > 1:
            zs = zs.expand(act_feat.shape[0], -1)
        za = self.act_enc(act_feat)
        h = self.trunk(torch.cat([zs, za, zs * za], dim=-1))
        return self.head_dyn(h).squeeze(-1), self.head_prog(h).squeeze(-1)

    def forward_from_zs_and_raw(self, zs: torch.Tensor, act_chunks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        act_feat = summarize_action_chunk40_torch(act_chunks)
        return self.forward_from_zs_and_feat(zs, act_feat)

    def forward(self, img: torch.Tensor, prop_hist: torch.Tensor, act_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zs = self.encode_state_tensors(img, prop_hist)
        return self.forward_from_zs_and_feat(zs, act_feat)

    @torch.no_grad()
    def predict_probs(
        self,
        ego_rgb_u8: np.ndarray,
        prop_hist_16: np.ndarray,
        act_chunks_batch: Sequence[np.ndarray],
        device: str | torch.device = 'cuda:0',
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.eval()
        zs = self.encode_state_live(ego_rgb_u8, prop_hist_16, device=device)
        act_m = torch.from_numpy(np.stack([summarize_action_chunk40_np(a) for a in act_chunks_batch], axis=0)).to(
            device=device, dtype=torch.float32
        )
        ld, lp = self.forward_from_zs_and_feat(zs, act_m)
        return torch.sigmoid(ld).cpu().numpy(), torch.sigmoid(lp).cpu().numpy()

    def optimize_tangent_steering(
        self,
        *,
        ego_rgb_u8: np.ndarray,
        prop_hist_16: np.ndarray,
        base_flow_chunks: torch.Tensor | np.ndarray,   # [M_flow, >=40, 66]
        manifold: SonicTangentManifold,
        prev_alphas: list[np.ndarray] | None = None,
        num_particles: int = 24,
        grad_steps: int = 18,
        lr: float = 0.14,
        r_target: float = 2.00,
        r_min: float = 1.65,
        r_max: float = 2.40,
        top_k_proposals: int = 4,
        seed: int = 0,
        device: str | torch.device = 'cuda:0',
    ) -> dict[str, any]:
        """Differentiable Riemannian Projected Adam Ascent on V_phi over continuous alpha in T_perp.
        Returns best continuous steered trajectory [H, 66] plus top-K diverse tangent proposals for Round-2 CF probing.
        """
        self.eval()
        zs = self.encode_state_live(ego_rgb_u8, prop_hist_16, device=device).detach()  # [1, 192]

        if isinstance(base_flow_chunks, np.ndarray):
            base_t = torch.from_numpy(base_flow_chunks).to(device=device, dtype=torch.float32)
        else:
            base_t = base_flow_chunks.detach().to(device=device, dtype=torch.float32)
        if base_t.ndim == 2:
            base_t = base_t[None, ...]
        base_h = manifold.pad_chunk_to_horizon(base_t, manifold.horizon)  # [M_flow, H, 66]
        m_flow = base_h.shape[0]
        # Tile flow chunks across num_particles
        rep_idx = torch.arange(num_particles, device=device) % m_flow
        particles_base = base_h[rep_idx]  # [P, H, 66]

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) + 1337)
        raw_init = torch.randn((num_particles, manifold.rank), generator=gen, device=device, dtype=torch.float32)
        spec_w = torch.linspace(1.30, 0.75, manifold.rank, device=device, dtype=torch.float32)[None, :]
        raw_init = raw_init * spec_w
        raw_norm = torch.norm(raw_init, dim=-1, keepdim=True).clamp_min(1e-6)
        rad_init = torch.linspace(r_min + 0.15, r_max - 0.15, num_particles, device=device, dtype=torch.float32)[:, None]
        alpha = nn.Parameter(raw_init / raw_norm * rad_init)

        prev_t = None
        if prev_alphas:
            pa = np.stack([a / (np.linalg.norm(a) + 1e-8) for a in prev_alphas], axis=0).astype(np.float32)
            prev_t = torch.from_numpy(pa).to(device=device)  # [K_prev, R]

        opt = torch.optim.Adam([alpha], lr=lr)
        for _ in range(grad_steps):
            opt.zero_grad()
            steered = manifold.synthesize_steered_batch_torch(particles_base, alpha)  # [P, H, 66]
            ld, lp = self.forward_from_zs_and_raw(zs, steered[:, :CRITIC_HORIZON, :])

            # Ascend log-odds (non-saturating gradient!) with dynamic safety barrier penalty
            norms = torch.norm(alpha, dim=-1)
            reg_sphere = 0.25 * (norms - r_target) ** 2
            dyn_hinge = 2.5 * F.relu(0.40 - ld)  # strongly keep dynamic balance > sigmoid(0.40)=0.60

            rep_pen = torch.zeros_like(ld)
            if prev_t is not None:
                a_unit = alpha / norms[:, None].clamp_min(1e-6)
                cos_sim = a_unit @ prev_t.T  # [P, K_prev]
                rep_pen = 1.8 * F.relu(cos_sim - 0.20).pow(2).sum(dim=-1)

            # Pairwise diversity repulsion across particles so top-K span distinct recovery basins!
            a_unit_all = alpha / norms[:, None].clamp_min(1e-6)
            gram = a_unit_all @ a_unit_all.T  # [P, P]
            eye_mask = 1.0 - torch.eye(num_particles, device=device)
            div_pen = 0.35 * (F.relu(gram * eye_mask - 0.45) ** 2).sum(dim=-1)

            obj = ld + 1.25 * lp - dyn_hinge - reg_sphere - rep_pen - div_pen
            loss = -obj.sum()
            loss.backward()
            opt.step()

            with torch.no_grad():
                n_cur = torch.norm(alpha.data, dim=-1, keepdim=True).clamp_min(1e-6)
                n_clamped = torch.clamp(n_cur, r_min, r_max)
                alpha.data.copy_(alpha.data / n_cur * n_clamped)

        with torch.no_grad():
            final_steered = manifold.synthesize_steered_batch_torch(particles_base, alpha)
            ld_f, lp_f = self.forward_from_zs_and_raw(zs, final_steered[:, :CRITIC_HORIZON, :])
            vd_f = torch.sigmoid(ld_f)
            vp_f = torch.sigmoid(lp_f)
            scores = vd_f * vp_f
            if prev_t is not None:
                a_unit = alpha / torch.norm(alpha, dim=-1, keepdim=True).clamp_min(1e-6)
                max_cos = (a_unit @ prev_t.T).max(dim=-1).values
                scores = scores * torch.where(max_cos > 0.45, torch.full_like(scores, 0.65), torch.ones_like(scores))

            order = torch.argsort(scores, descending=True)
            # Greedily select top_k diverse directions (cosine < 0.45 between selected proposals)
            selected_idx: list[int] = []
            alpha_np = alpha.detach().cpu().numpy()
            for idx_t in order:
                ii = int(idx_t.item())
                u_cand = alpha_np[ii] / (np.linalg.norm(alpha_np[ii]) + 1e-8)
                if all(float(np.dot(u_cand, alpha_np[jj] / (np.linalg.norm(alpha_np[jj]) + 1e-8))) < 0.45 for jj in selected_idx):
                    selected_idx.append(ii)
                    if len(selected_idx) >= top_k_proposals:
                        break
            if not selected_idx:
                selected_idx = [int(order[0].item())]

            best_i = selected_idx[0]
            return {
                'best_chunk': final_steered[best_i].cpu().numpy(),
                'best_alpha': alpha_np[best_i],
                'best_v_dyn': float(vd_f[best_i].item()),
                'best_v_prog': float(vp_f[best_i].item()),
                'top_chunks': [final_steered[i].cpu().numpy() for i in selected_idx],
                'top_alphas': [alpha_np[i] for i in selected_idx],
                'top_scores': [float(scores[i].item()) for i in selected_idx],
            }

    def project_50hz_latent_cbf(
        self,
        *,
        ego_rgb_u8: np.ndarray,
        prop_hist_16: np.ndarray,
        rem_chunk: np.ndarray,            # [T_rem, 66]
        manifold: SonicTangentManifold,
        gamma_cbf: float = 0.68,
        grad_steps: int = 10,
        device: str | torch.device = 'cuda:0',
    ) -> dict[str, any]:
        """50 Hz Differentiable Latent Control-Barrier Projection (zero external planner!).
        Minimally projects remaining latent chunk in T_perp + equilibrium attractor z_eq until v_dyn >= gamma_cbf.
        """
        self.eval()
        zs = self.encode_state_live(ego_rgb_u8, prop_hist_16, device=device).detach()
        base_40 = torch.from_numpy(pad_or_trim_40_np(rem_chunk)).to(device=device, dtype=torch.float32)[None, ...]  # [1, 40, 66]
        scaled_psi, z_eq = manifold.to_torch(device)
        psi_40 = scaled_psi[:, :CRITIC_HORIZON, :]  # [R, 40, 64]

        delta_alpha = nn.Parameter(torch.zeros((1, manifold.rank), device=device, dtype=torch.float32))
        beta_logit = nn.Parameter(torch.tensor([-0.6], device=device, dtype=torch.float32))  # sigmoid(-0.6) ~ 0.35
        opt = torch.optim.Adam([delta_alpha, beta_logit], lr=0.18)

        for _ in range(grad_steps):
            opt.zero_grad()
            beta = torch.sigmoid(beta_logit)[0] * 0.85  # in [0, 0.85]
            delta_tok = torch.einsum('br,rtd->btd', delta_alpha, psi_40)
            blended_tok = (1.0 - beta) * base_40[:, :, :64] + beta * z_eq[None, None, :] + delta_tok
            proj_tok = fsq_project_ste(blended_tok)
            cand_40 = torch.cat([proj_tok, base_40[:, :, 64:66]], dim=-1)

            ld, _ = self.forward_from_zs_and_raw(zs, cand_40)
            vd = torch.sigmoid(ld)[0]
            if float(vd.item()) >= gamma_cbf and float(torch.norm(delta_alpha).item()) > 0.05:
                break
            min_norm_cost = 0.08 * delta_alpha.pow(2).sum() + 0.15 * beta.pow(2)
            loss = -ld[0] + min_norm_cost
            loss.backward()
            opt.step()
            with torch.no_grad():
                n_a = torch.norm(delta_alpha.data).clamp_min(1e-6)
                if n_a > 2.4:
                    delta_alpha.data.mul_(2.4 / n_a)

        with torch.no_grad():
            beta = torch.sigmoid(beta_logit)[0] * 0.85
            delta_tok = torch.einsum('br,rtd->btd', delta_alpha, psi_40)
            proj_tok = fsq_project_ste((1.0 - beta) * base_40[:, :, :64] + beta * z_eq[None, None, :] + delta_tok)
            cand_40 = torch.cat([proj_tok, base_40[:, :, 64:66]], dim=-1)
            ld_f, lp_f = self.forward_from_zs_and_raw(zs, cand_40)
            return {
                'cbf_chunk': cand_40[0, :24].cpu().numpy(),  # 0.48s smooth CBF stabilization horizon
                'v_dyn_after': float(torch.sigmoid(ld_f[0]).item()),
                'v_prog_after': float(torch.sigmoid(lp_f[0]).item()),
                'beta_eq': float(beta.item()),
                'alpha_norm': float(torch.norm(delta_alpha).item()),
            }


def train_differentiable_critic(
    dataset_npz: Path,
    out_ckpt: Path,
    device: str = 'cuda:0',
    epochs: int = 34,
    batch_size: int = 128,
    lr: float = 4e-4,
    seed: int = 42,
) -> dict[str, float]:
    torch.manual_seed(seed)
    data = np.load(dataset_npz)
    imgs = torch.from_numpy(data['imgs'].astype(np.float32))
    props = torch.from_numpy(data['props'].astype(np.float32))
    acts = torch.from_numpy(data['acts'].astype(np.float32))
    y_dyn = torch.from_numpy(data['y_dyn'].astype(np.float32))
    y_prog = torch.from_numpy(data['y_prog'].astype(np.float32))

    has_pairs = 'pair_imgs' in data and len(data['pair_imgs']) > 0
    if has_pairs:
        p_imgs = torch.from_numpy(data['pair_imgs'].astype(np.float32)).to(device)
        p_props = torch.from_numpy(data['pair_props'].astype(np.float32)).to(device)
        p_act_pos = torch.from_numpy(data['pair_act_pos'].astype(np.float32)).to(device)
        p_act_neg = torch.from_numpy(data['pair_act_neg'].astype(np.float32)).to(device)
        p_is_dyn = torch.from_numpy(data['pair_is_dyn'].astype(np.float32)).to(device)

    n_total = len(imgs)
    perm = torch.randperm(n_total)
    n_val = max(32, int(0.15 * n_total))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    tr_loader = DataLoader(
        TensorDataset(imgs[tr_idx], props[tr_idx], acts[tr_idx], y_dyn[tr_idx], y_prog[tr_idx]),
        batch_size=batch_size,
        shuffle=True,
    )

    model = DifferentiableViabilityCritic().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)

    pos_d = float(y_dyn[tr_idx].mean().clamp(0.05, 0.95))
    pos_p = float(y_prog[tr_idx].mean().clamp(0.05, 0.95))
    pw_d = torch.tensor([(1.0 - pos_d) / pos_d], device=device)
    pw_p = torch.tensor([(1.0 - pos_p) / pos_p], device=device)

    for _ in range(epochs):
        model.train()
        for bi, bp, ba, bd, bpr in tr_loader:
            bi, bp, ba, bd, bpr = bi.to(device), bp.to(device), ba.to(device), bd.to(device), bpr.to(device)
            ld, lp = model(bi, bp, ba)
            loss_bce = (
                F.binary_cross_entropy_with_logits(ld, bd, pos_weight=pw_d)
                + F.binary_cross_entropy_with_logits(lp, bpr, pos_weight=pw_p)
            )
            loss_cf = torch.tensor(0.0, device=device)
            if has_pairs:
                k = min(64, len(p_imgs))
                cidx = torch.randint(0, len(p_imgs), (k,), device=device)
                ld_pos, lp_pos = model(p_imgs[cidx], p_props[cidx], p_act_pos[cidx])
                ld_neg, lp_neg = model(p_imgs[cidx], p_props[cidx], p_act_neg[cidx])
                # Logit-space Bradley-Terry + probability margin so gradient field is smooth everywhere!
                bt_dyn = F.softplus(-(ld_pos - ld_neg)) * p_is_dyn[cidx]
                bt_prog = F.softplus(-(lp_pos - lp_neg)) * (1.0 - p_is_dyn[cidx])
                m_dyn = F.relu(0.32 - (torch.sigmoid(ld_pos) - torch.sigmoid(ld_neg))) * p_is_dyn[cidx]
                m_prog = F.relu(0.32 - (torch.sigmoid(lp_pos) - torch.sigmoid(lp_neg))) * (1.0 - p_is_dyn[cidx])
                loss_cf = (0.5 * (bt_dyn + bt_prog) + (m_dyn + m_prog)).mean()

            loss = loss_bce + 1.6 * loss_cf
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
        'n_samples': int(n_total),
        'n_cf_pairs': int(len(data['pair_imgs'])) if has_pairs else 0,
        'val_acc_dyn': round(acc_dyn, 4),
        'val_acc_prog': round(acc_prog, 4),
        'cf_pair_ranking_acc': round(cf_rank_acc, 4),
    }
    print(f'[DifferentiableViabilityCritic] Saved {out_ckpt}: {stats}', flush=True)
    return stats
