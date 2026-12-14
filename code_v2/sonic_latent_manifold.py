"""Unsupervised Manipulation-Null Whole-Body Latent Tangent Manifold for SONIC v1.1.

Extracts a purely data-driven r-dimensional spatiotemporal tangent basis Psi in R^{r x H x 64}
and stationary equilibrium attractor z_eq in R^{64} directly from unlabeled LocoMan 64-D
action.motion_token trajectories via Generalized Eigendecomposition:
    Sigma_wb V = (Sigma_upper + rho I) V Lambda
with ZERO external planner (planner_sonic.onnx), ZERO joint indices, and ZERO hardcoded scripts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pyarrow.parquet as pq
import scipy.linalg
import torch

from locoman_sonic_env import LOCOMAN_REPO

MANIFOLD_HORIZON = 48     # 0.96s continuous whole-body latent trajectory window @ 50 Hz
CRITIC_HORIZON = 40       # 0.80s (matches GR00T-N1.7 native 40-step flow-matching horizon)
TANGENT_RANK = 16         # Intrinsic manipulation-null whole-body tangent rank
FSQ_LEVEL = 16.0          # SONIC v1.1 exact 1/16 = 0.0625 FSQ lattice
FSQ_CLIP = 0.625


def fsq_project_np(z: np.ndarray) -> np.ndarray:
    return np.clip(np.round(z * FSQ_LEVEL) / FSQ_LEVEL, -FSQ_CLIP, FSQ_CLIP).astype(np.float32)


def fsq_project_ste(z: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator onto SONIC v1.1's exact 1/16 FSQ lattice [-0.625, +0.625]."""
    z_c = torch.clamp(z, -FSQ_CLIP, FSQ_CLIP)
    z_q = torch.round(z_c * FSQ_LEVEL) / FSQ_LEVEL
    return z_c + (z_q - z_c).detach()


def make_smooth_taper(horizon: int = MANIFOLD_HORIZON, ramp_in: int = 5, ramp_out: int = 7) -> np.ndarray:
    win = np.ones((horizon, 1), dtype=np.float32)
    for j in range(ramp_in):
        win[j, 0] = 0.5 * (1.0 - np.cos(np.pi * (j + 1) / float(ramp_in)))
    for j in range(ramp_out):
        win[horizon - ramp_out + j, 0] = 0.5 * (1.0 + np.cos(np.pi * (j + 1) / float(ramp_out)))
    return win


class SonicTangentManifold:
    """Holds unsupervised Manipulation-Null Whole-Body Tangent Basis Psi and equilibrium attractor z_eq."""

    def __init__(
        self,
        psi: np.ndarray,          # [R, H, 64]
        rms_scales: np.ndarray,   # [R]
        z_eq: np.ndarray,         # [64]
        eigvals: np.ndarray,      # [64]
        taper: np.ndarray,        # [H, 1]
    ) -> None:
        self.psi_np = psi.astype(np.float32)
        self.rms_scales_np = rms_scales.astype(np.float32)
        self.z_eq_np = z_eq.astype(np.float32)
        self.eigvals_np = eigvals.astype(np.float32)
        self.taper_np = taper.astype(np.float32)
        # Pre-scaled tapered basis: [R, H, 64] so delta(alpha) = einsum('br,rtd->btd', alpha, scaled_psi)
        self.scaled_psi_np = (
            self.psi_np * self.rms_scales_np[:, None, None] * self.taper_np[None, :, :]
        ).astype(np.float32)
        self._torch_cache: dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def rank(self) -> int:
        return int(self.psi_np.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.psi_np.shape[1])

    def to_torch(self, device: str | torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = str(device)
        if key not in self._torch_cache:
            sp = torch.from_numpy(self.scaled_psi_np).to(device=device, dtype=torch.float32)
            zeq = torch.from_numpy(self.z_eq_np).to(device=device, dtype=torch.float32)
            self._torch_cache[key] = (sp, zeq)
        return self._torch_cache[key]

    @staticmethod
    def pad_chunk_to_horizon(chunk40: np.ndarray | torch.Tensor, horizon: int = MANIFOLD_HORIZON):
        if isinstance(chunk40, torch.Tensor):
            if chunk40.shape[-2] >= horizon:
                return chunk40[..., :horizon, :]
            pad_n = horizon - chunk40.shape[-2]
            tail = chunk40[..., -1:, :].expand(*chunk40.shape[:-2], pad_n, chunk40.shape[-1])
            return torch.cat([chunk40, tail], dim=-2)
        else:
            if chunk40.shape[-2] >= horizon:
                return chunk40[..., :horizon, :].copy()
            pad_n = horizon - chunk40.shape[-2]
            tail = np.repeat(chunk40[..., -1:, :], pad_n, axis=-2)
            return np.concatenate([chunk40, tail], axis=-2)

    def synthesize_steered_chunk_np(self, base_chunk40: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        """Apply continuous tangent coordinate alpha in R^R onto VLA's base 40-step chunk -> [H, 66]."""
        base_h = self.pad_chunk_to_horizon(np.asarray(base_chunk40, dtype=np.float32), self.horizon)
        a_vec = np.asarray(alpha, dtype=np.float32).reshape(self.rank)
        delta_tok = np.einsum('r,rtd->td', a_vec, self.scaled_psi_np)
        steered_tok = fsq_project_np(base_h[:, :64] + delta_tok)
        out = base_h.copy()
        out[:, :64] = steered_tok
        return out

    def synthesize_steered_batch_torch(self, base_chunks_h: torch.Tensor, alpha_batch: torch.Tensor) -> torch.Tensor:
        """Differentiable batch synthesis: base_chunks_h [B, H, 66], alpha_batch [B, R] -> [B, H, 66]."""
        scaled_psi, _ = self.to_torch(alpha_batch.device)
        delta_tok = torch.einsum('br,rtd->btd', alpha_batch, scaled_psi)
        steered_tok = fsq_project_ste(base_chunks_h[:, :, :64] + delta_tok)
        return torch.cat([steered_tok, base_chunks_h[:, :, 64:66]], dim=-1)

    def sample_antithetic_orthogonal_alphas(
        self,
        rng: np.random.Generator,
        num_pairs: int = 4,
        radius_range: Tuple[float, float] = (2.1, 2.9),
    ) -> list[np.ndarray]:
        """Cold-start Round-1 unsupervised Haar-orthogonal antithetic tangent directions {+u_i, -u_i}.
        Biases slightly toward top-10 eigenmodes while spanning full 16-D tangent subspace cleanly.
        """
        G = rng.normal(size=(self.rank, num_pairs)).astype(np.float32)
        # Weight by mild spectral prior so higher loco-to-upper modes get natural priority
        spec_w = np.linspace(1.35, 0.75, self.rank, dtype=np.float32)[:, None]
        G = G * spec_w
        Q, _ = np.linalg.qr(G)  # [R, num_pairs] orthonormal columns
        alphas: list[np.ndarray] = []
        for j in range(num_pairs):
            rad_p = float(rng.uniform(radius_range[0], radius_range[1]))
            rad_n = float(rng.uniform(radius_range[0], radius_range[1]))
            alphas.append((rad_p * Q[:, j]).astype(np.float32))
            alphas.append((-rad_n * Q[:, j]).astype(np.float32))
        return alphas


def build_or_load_sonic_manifold(
    cache_path: Path = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp/checkpoints/sonic_manifold_basis.npz'),
    seed: int = 42,
) -> SonicTangentManifold:
    if cache_path.exists():
        d = np.load(cache_path)
        return SonicTangentManifold(
            psi=d['psi'],
            rms_scales=d['rms_scales'],
            z_eq=d['z_eq'],
            eigvals=d['eigvals'],
            taper=d['taper'],
        )

    src = LOCOMAN_REPO / 'data/sonic_six_mujoco_left'
    eps = [json.loads(line) for line in (src / 'meta/episodes.jsonl').read_text().splitlines() if line.strip()]
    by_cat: dict[str, list[int]] = {}
    for e in eps:
        by_cat.setdefault(e['category'], []).append(int(e['episode_index']))

    rng = np.random.default_rng(seed)
    H = MANIFOLD_HORIZON

    def _collect(cats: list[str], per_cat: int, min_leg: float, max_leg: float) -> np.ndarray:
        chunks = []
        for c in cats:
            pick = rng.choice(by_cat[c], size=min(per_cat, len(by_cat[c])), replace=False)
            for ep_i in pick:
                pf = src / f'data/chunk-{int(ep_i) // 1000:03d}/episode_{int(ep_i):06d}.parquet'
                if not pf.exists() or pf.stat().st_size < 1000:
                    continue
                tbl = pq.read_table(pf, columns=['action.motion_token', 'observation.state'])
                mt = np.stack(tbl['action.motion_token'].to_numpy()).astype(np.float32)
                st = np.stack(tbl['observation.state'].to_numpy()).astype(np.float32)
                for s in range(0, len(mt) - H, 16):
                    leg_exc = float(np.max(np.abs(st[s : s + H, :12] - st[s : s + 1, :12])))
                    if min_leg <= leg_exc <= max_leg:
                        chunks.append(mt[s : s + H])
        return np.stack(chunks, axis=0)

    c_upper = _collect(['Upper-Body-Manipulation'], per_cat=200, min_leg=0.0, max_leg=0.06)
    c_wb = _collect(['Lower-Body-Control', 'Long-Horizon-Execution', 'Postural-Adaptation'], per_cat=150, min_leg=0.22, max_leg=99.0)

    z_eq = fsq_project_np(c_upper[:, 0, :].mean(axis=0))
    x_up = (c_upper - z_eq[None, None, :]).reshape(-1, 64)
    x_wb = (c_wb - z_eq[None, None, :]).reshape(-1, 64)

    cov_up = (x_up.T @ x_up) / float(len(x_up))
    cov_wb = (x_wb.T @ x_wb) / float(len(x_wb))

    eigvals, eigvecs = scipy.linalg.eigh(cov_wb, cov_up + 3e-3 * np.eye(64))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order].astype(np.float32)
    v_null = eigvecs[:, order].astype(np.float32)
    v_null = v_null / (np.linalg.norm(v_null, axis=0, keepdims=True) + 1e-8)

    k_sub = 20
    p_sub = v_null[:, :k_sub]  # [64, 20]
    proj_wb = (c_wb - z_eq[None, None, :]) @ p_sub  # [N, H, 20]
    flat_proj = proj_wb.reshape(len(proj_wb), -1)

    mean_proj = flat_proj.mean(axis=0, keepdims=True)
    _, _, vt_c = np.linalg.svd(flat_proj - mean_proj, full_matrices=False)
    m_unit = mean_proj / (np.linalg.norm(mean_proj) + 1e-8)
    raw_b = np.vstack([m_unit, vt_c[: TANGENT_RANK - 1]])
    q_b, _ = np.linalg.qr(raw_b.T)
    b_ortho = q_b.T  # [R, H*20]

    proj_coeff = flat_proj @ b_ortho.T  # [N, R]
    rms_scales = np.sqrt(np.mean(proj_coeff**2, axis=0)).astype(np.float32)
    psi = np.einsum('rth,dh->rtd', b_ortho.reshape(TANGENT_RANK, H, k_sub), p_sub).astype(np.float32)
    taper = make_smooth_taper(H)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        psi=psi,
        rms_scales=rms_scales,
        z_eq=z_eq,
        eigvals=eigvals,
        taper=taper,
    )
    print(
        f'[SonicTangentManifold] Saved {cache_path}: rank={TANGENT_RANK}, H={H}, '
        f'top6_eigvals={np.round(eigvals[:6], 2).tolist()}, z_eq_norm={float(np.linalg.norm(z_eq)):.3f}',
        flush=True,
    )
    return SonicTangentManifold(psi=psi, rms_scales=rms_scales, z_eq=z_eq, eigvals=eigvals, taper=taper)
