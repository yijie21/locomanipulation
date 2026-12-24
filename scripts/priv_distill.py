"""Privileged flow-matching velocity distillation and auxiliary 3D geometry head for GR00T training.

Training-only module: attaches aligned privileged observation sidecars to GR00T shards,
adds isomorphic teacher velocity-field distillation from a frozen PrivFlowDiT, and adds a
lightweight auxiliary 3D scene-geometry head on VLM visual tokens (stripped on export for
zero inference overhead).
"""

from __future__ import annotations

import json
import logging
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

PRIV_OBS_DIM = 80
PRIV_HIST_LAGS = (15, 10, 5, 0)
PRIV_HIST_DIM = PRIV_OBS_DIM * len(PRIV_HIST_LAGS)
PRIV_GEOM_SLICE = slice(PRIV_HIST_DIM - 34, PRIV_HIST_DIM)  # current frame priv_obs[46:80]
PRIV_ACTION_DIM = 78
AUX_3D_PREFIX = "action_head.aux_3d_head."


def parse_sidecar_spec(spec: str) -> tuple[str, Path]:
    dataset_path, sep, sidecar_path = spec.rpartition(":")
    if not sep or not dataset_path or not sidecar_path:
        raise ValueError(f"Expected DATASET_PATH:SIDECAR_NPZ, got {spec!r}")
    return str(Path(dataset_path).resolve()), Path(sidecar_path)


class PrivSidecarIndex:
    """In-memory frame-aligned privileged observation lookup for one LeRobot dataset."""

    def __init__(
        self,
        priv_obs: np.ndarray,
        ep_raw_starts: np.ndarray,
        ep_takeover: np.ndarray,
        ep_lengths: np.ndarray,
    ):
        if priv_obs.ndim != 2 or priv_obs.shape[1] != PRIV_OBS_DIM:
            raise ValueError(f"Expected priv_obs shape (N, {PRIV_OBS_DIM}), got {priv_obs.shape}")
        if not (len(ep_raw_starts) == len(ep_takeover) == len(ep_lengths)):
            raise ValueError("Mismatched episode metadata array lengths in priv sidecar")
        self.priv_obs = np.ascontiguousarray(priv_obs, dtype=np.float32)
        self.ep_raw_starts = np.asarray(ep_raw_starts, dtype=np.int64)
        self.ep_takeover = np.asarray(ep_takeover, dtype=np.int64)
        self.ep_lengths = np.asarray(ep_lengths, dtype=np.int64)
        self._verified = False

    @classmethod
    def load(cls, path: Path) -> PrivSidecarIndex:
        with np.load(path) as data:
            return cls(
                priv_obs=data["priv_obs"],
                ep_raw_starts=data["ep_raw_starts"],
                ep_takeover=data["ep_takeover"],
                ep_lengths=data["ep_lengths"],
            )

    def validate_episode_lengths(self, expected_lengths: np.ndarray | list[int]) -> None:
        if self._verified:
            return
        expected = np.asarray(expected_lengths, dtype=np.int64)
        if not np.array_equal(self.ep_lengths, expected):
            raise ValueError(
                f"Sidecar episode lengths mismatch: sidecar has {len(self.ep_lengths)} eps "
                f"(sum={int(self.ep_lengths.sum())}), dataset has {len(expected)} eps "
                f"(sum={int(expected.sum())})"
            )
        self._verified = True

    def get_hist(self, ep_idx: int, step_index: int) -> np.ndarray:
        raw_lo = int(self.ep_raw_starts[ep_idx])
        cur = raw_lo + int(self.ep_takeover[ep_idx]) + int(step_index)
        idx = [max(raw_lo, cur - lag) for lag in PRIV_HIST_LAGS]
        return self.priv_obs[idx].reshape(PRIV_HIST_DIM).copy()


def build_sharded_get_shard_with_priv(sidecar_map: dict[str, PrivSidecarIndex]):
    """Return a replacement for ShardedSingleStepDataset.get_shard attaching priv_obs_hist."""

    def get_shard_with_priv(self, idx: int) -> list[dict[str, Any]]:
        sidecar = sidecar_map.get(str(Path(self.dataset_path).resolve()))
        if sidecar is not None:
            sidecar.validate_episode_lengths(self.episode_loader.episode_lengths)
        episodes = self.sharded_episodes[idx]
        datapoints = []
        zeros = None if sidecar is not None else np.zeros(PRIV_HIST_DIM, dtype=np.float32)
        for ep_idx, step_indices in episodes:
            episode_data = self.episode_loader[ep_idx]
            ep_int = int(ep_idx)
            for step_index in step_indices:
                dp = self.get_datapoint(episode_data, step_index)
                if sidecar is not None:
                    dp["priv_obs_hist"] = sidecar.get_hist(ep_int, int(step_index))
                    dp["priv_valid"] = np.float32(1.0)
                else:
                    dp["priv_obs_hist"] = zeros.copy()
                    dp["priv_valid"] = np.float32(0.0)
                datapoints.append(dp)
        return datapoints

    return get_shard_with_priv


def extract_action_affine(
    processor,
    embodiment_tag: str = "unitree_g1_sonic",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extract exact affine map x_gr = ((x_raw - mid) / scale) * valid for the 78D action."""
    sap = processor.state_action_processor
    ac_cfg = sap.modality_configs[embodiment_tag]["action"]
    norm_params = sap.norm_params[embodiment_tag]["action"]
    mean_std_keys = set(getattr(ac_cfg, "mean_std_embedding_keys", None) or ())

    mids, scales, valids = [], [], []
    for key in ac_cfg.modality_keys:
        p = norm_params[key]
        if key in mean_std_keys:
            mean = np.asarray(p["mean"], dtype=np.float32)
            std = np.asarray(p["std"], dtype=np.float32)
            valid = std != 0
            safe_scale = np.where(valid, std, 1.0).astype(np.float32)
            mids.append(mean)
            scales.append(safe_scale)
            valids.append(valid.astype(np.float32))
        else:
            lo = np.asarray(p["min"], dtype=np.float32)
            hi = np.asarray(p["max"], dtype=np.float32)
            valid = ~np.isclose(hi, lo)
            mid = (0.5 * (hi + lo)).astype(np.float32)
            scale = np.where(valid, 0.5 * (hi - lo), 1.0).astype(np.float32)
            mids.append(mid)
            scales.append(scale)
            valids.append(valid.astype(np.float32))

    mid_all = np.concatenate(mids, axis=0)
    scale_all = np.concatenate(scales, axis=0)
    valid_all = np.concatenate(valids, axis=0)
    if mid_all.shape != (PRIV_ACTION_DIM,):
        raise ValueError(f"Expected {PRIV_ACTION_DIM}D action stats, got {mid_all.shape}")
    return mid_all, scale_all, valid_all, bool(sap.clip_outliers)


class Aux3DHead(nn.Module):
    """Training-only 3D scene geometry head on pooled VLM visual tokens."""

    def __init__(self, in_dim: int, out_dim: int = 34, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_priv_flow_teacher(teacher_dir: Path) -> tuple[nn.Module, dict[str, Any]]:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from train_priv_flow_teacher import PrivFlowDiT

    meta = json.loads((teacher_dir / "priv_flow_meta.json").read_text())
    teacher = PrivFlowDiT()
    state = torch.load(teacher_dir / "priv_flow.pt", map_location="cpu", weights_only=True)
    teacher.load_state_dict(state)
    teacher.eval().requires_grad_(False)
    return teacher, meta


class PrivDistillController:
    """Holds frozen PrivFlowDiT teacher and affine converters (not registered on GR00T model)."""

    def __init__(
        self,
        teacher: nn.Module,
        meta: dict[str, Any],
        gr_mid: np.ndarray,
        gr_scale: np.ndarray,
        gr_valid: np.ndarray,
        clip_outliers: bool,
        distill_weight: float,
        aux3d_weight: float,
        logging_steps: int = 100,
        rank: int = 0,
    ):
        self.teacher = teacher.eval().requires_grad_(False)
        self.obs_mean = torch.tensor(meta["obs_mean"], dtype=torch.float32)
        self.obs_std = torch.tensor(meta["obs_std"], dtype=torch.float32)
        self.act_mean = torch.tensor(meta["act_mean"], dtype=torch.float32)
        self.act_std = torch.tensor(meta["act_std"], dtype=torch.float32)
        self.gr_mid = torch.tensor(gr_mid, dtype=torch.float32)
        self.gr_scale = torch.tensor(gr_scale, dtype=torch.float32)
        self.gr_valid = torch.tensor(gr_valid, dtype=torch.float32)
        self.clip_outliers = clip_outliers
        self.distill_weight = float(distill_weight)
        self.aux3d_weight = float(aux3d_weight)
        self.logging_steps = max(1, int(logging_steps))
        self.rank = int(rank)
        self._device: torch.device | None = None
        self._teacher_dtype: torch.dtype = torch.float32
        self._step = 0
        self._acc = {"fm": 0.0, "distill": 0.0, "aux3d": 0.0, "priv_frac": 0.0, "n": 0}

    def _ensure_device(self, device: torch.device) -> None:
        if self._device == device:
            return
        self._teacher_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.teacher.to(device=device, dtype=self._teacher_dtype).eval()
        for name in ("obs_mean", "obs_std", "act_mean", "act_std", "gr_mid", "gr_scale", "gr_valid"):
            setattr(self, name, getattr(self, name).to(device=device, dtype=torch.float32))
        self._device = device

    @torch.no_grad()
    def compute_teacher_velocity_gr(
        self,
        actions_gr_78: torch.Tensor,
        noise_78: torch.Tensor,
        t: torch.Tensor,
        priv_obs_hist: torch.Tensor,
    ) -> torch.Tensor:
        """Compute isomorphic teacher velocity target in GR00T normalized 78D action space.

        Uses the exact same Gaussian noise `noise_78` and continuous flow time `t` sampled by
        GR00T's action head, keeping PrivFlowDiT strictly in-distribution in its z-score space.
        """
        self._ensure_device(actions_gr_78.device)
        a_gr = actions_gr_78.float()
        z = noise_78.float()
        t_f = t.float()
        t_1d = t_f[:, 0, 0]

        a_raw = self.gr_mid + self.gr_scale * a_gr
        a_priv = (a_raw - self.act_mean) / self.act_std
        obs_norm = ((priv_obs_hist.float() - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
        x_t_priv = torch.lerp(z, a_priv, t_f)

        v_priv = self.teacher(
            x_t_priv.to(self._teacher_dtype),
            t_1d.to(self._teacher_dtype),
            obs_norm.to(self._teacher_dtype),
        ).float()
        a_hat_priv = x_t_priv + (1.0 - t_f) * v_priv
        a_hat_raw = self.act_mean + self.act_std * a_hat_priv
        a_hat_gr = (a_hat_raw - self.gr_mid) / self.gr_scale
        if self.clip_outliers:
            a_hat_gr = a_hat_gr.clamp(-1.0, 1.0)
        a_hat_gr = a_hat_gr * self.gr_valid
        return a_hat_gr - z

    def compute_aux3d_target(self, priv_obs_hist: torch.Tensor) -> torch.Tensor:
        self._ensure_device(priv_obs_hist.device)
        geom = priv_obs_hist[:, PRIV_GEOM_SLICE].float()
        return ((geom - self.obs_mean[PRIV_GEOM_SLICE]) / self.obs_std[PRIV_GEOM_SLICE]).clamp(-10.0, 10.0)

    @staticmethod
    def pool_visual_tokens(vl_embeds: torch.Tensor, backbone_output) -> torch.Tensor:
        attn_mask = backbone_output.backbone_attention_mask.bool()
        image_mask = getattr(backbone_output, "image_mask", None)
        if image_mask is not None:
            vis_mask = image_mask.bool() & attn_mask
            has_vis = vis_mask.any(dim=1, keepdim=True)
            mask = torch.where(has_vis, vis_mask, attn_mask)
        else:
            mask = attn_mask
        w = mask.float().unsqueeze(-1)
        return (vl_embeds.float() * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def record_step(self, loss_fm: float, loss_distill: float, loss_aux3d: float, priv_frac: float) -> None:
        self._step += 1
        self._acc["fm"] += loss_fm
        self._acc["distill"] += loss_distill
        self._acc["aux3d"] += loss_aux3d
        self._acc["priv_frac"] += priv_frac
        self._acc["n"] += 1
        if self.rank == 0 and self._step % self.logging_steps == 0:
            n = self._acc["n"]
            logger.info(
                "[PrivDistill] forward_step=%d loss_fm=%.5f loss_distill=%.5f loss_aux3d=%.5f priv_frac=%.3f",
                self._step,
                self._acc["fm"] / n,
                self._acc["distill"] / n,
                self._acc["aux3d"] / n,
                self._acc["priv_frac"] / n,
            )
            self._acc = {"fm": 0.0, "distill": 0.0, "aux3d": 0.0, "priv_frac": 0.0, "n": 0}


def install_priv_distillation(
    model,
    processor,
    teacher_dir: Path,
    *,
    distill_weight: float = 0.5,
    aux3d_weight: float = 0.25,
    logging_steps: int = 100,
    rank: int = 0,
) -> PrivDistillController:
    """Attach training-only Aux3DHead and isomorphic PrivFlowDiT velocity distillation to GR00T."""
    teacher, meta = load_priv_flow_teacher(teacher_dir)
    gr_mid, gr_scale, gr_valid, clip_outliers = extract_action_affine(processor)
    controller = PrivDistillController(
        teacher=teacher,
        meta=meta,
        gr_mid=gr_mid,
        gr_scale=gr_scale,
        gr_valid=gr_valid,
        clip_outliers=clip_outliers,
        distill_weight=distill_weight,
        aux3d_weight=aux3d_weight,
        logging_steps=logging_steps,
        rank=rank,
    )

    action_head = model.action_head
    if aux3d_weight > 0:
        action_head.aux_3d_head = Aux3DHead(action_head.config.backbone_embedding_dim, out_dim=34)

    def distilled_forward(self, backbone_output, action_input):
        self.set_frozen_modules_to_eval_mode()
        backbone_output = self.process_backbone_output(backbone_output)

        vl_embeds = backbone_output.backbone_features
        device = vl_embeds.device
        embodiment_id = action_input.embodiment_id

        assert action_input.state.shape[1] == self.config.state_history_length
        action_input.state = action_input.state.view(action_input.state.shape[0], 1, -1)
        state_features = self.state_encoder(action_input.state, embodiment_id)

        if self.training and self.state_dropout_prob > 0:
            do_dropout = (
                torch.rand(state_features.shape[0], device=state_features.device) < self.state_dropout_prob
            )
            state_features = state_features * (1 - do_dropout[:, None, None].to(dtype=state_features.dtype))

        actions = action_input.action
        noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype)
        t = self.sample_time(actions.shape[0], device=actions.device, dtype=actions.dtype)[:, None, None]
        noisy_trajectory = (1 - t) * noise + t * actions
        velocity = actions - noise

        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized, embodiment_id)
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            action_features = action_features + self.position_embedding(pos_ids).unsqueeze(0)

        sa_embs = torch.cat((state_features, action_features), dim=1)
        vl_attn_mask = backbone_output.backbone_attention_mask
        if self.config.use_alternate_vl_dit:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
                image_mask=backbone_output.image_mask,
                backbone_attention_mask=vl_attn_mask,
            )
        else:
            model_output, _ = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=vl_embeds,
                encoder_attention_mask=vl_attn_mask,
                timestep=t_discretized,
                return_all_hidden_states=True,
            )

        pred = self.action_decoder(model_output, embodiment_id)
        pred_actions = pred[:, -actions.shape[1] :]
        action_mask = action_input.action_mask
        prefix_weight = float(getattr(self.config, "action_prefix_loss_weight", 1.0))
        if prefix_weight != 1.0:
            prefix_frames = int(getattr(self.config, "action_prefix_loss_frames", 10))
            weights = torch.ones((1, pred_actions.shape[1], 1), device=action_mask.device, dtype=action_mask.dtype)
            weights[:, :prefix_frames] = prefix_weight
            action_mask = action_mask * weights
        action_loss = F.mse_loss(pred_actions, velocity, reduction="none") * action_mask
        loss_fm = action_loss.sum() / (action_mask.sum() + 1e-6)

        loss_total = loss_fm
        loss_distill_val = 0.0
        loss_aux3d_val = 0.0
        priv_frac = 0.0

        if "priv_obs_hist" in action_input and "priv_valid" in action_input:
            priv_obs_hist = action_input["priv_obs_hist"]
            sample_mask = (action_input["priv_valid"].float().view(-1) > 0.5).float()
            valid_count = sample_mask.sum()
            priv_frac = float((valid_count / max(1, sample_mask.numel())).item())

            if controller.distill_weight > 0 and float(valid_count.item()) > 0:
                v_teacher = controller.compute_teacher_velocity_gr(
                    actions[:, :, :PRIV_ACTION_DIM],
                    noise[:, :, :PRIV_ACTION_DIM],
                    t,
                    priv_obs_hist,
                )
                w_mask = action_mask[:, :, :PRIV_ACTION_DIM].float() * sample_mask[:, None, None]
                per_el = (
                    F.mse_loss(pred_actions[:, :, :PRIV_ACTION_DIM].float(), v_teacher, reduction="none") * w_mask
                )
                loss_distill = per_el.sum() / (w_mask.sum() + 1e-6)
                loss_total = loss_total + controller.distill_weight * loss_distill.to(loss_total.dtype)
                loss_distill_val = float(loss_distill.detach().item())

            if controller.aux3d_weight > 0:
                pooled = controller.pool_visual_tokens(vl_embeds, backbone_output)
                head_dtype = self.aux_3d_head.net[0].weight.dtype
                pred_geom = self.aux_3d_head(pooled.to(head_dtype)).float()
                target_geom = controller.compute_aux3d_target(priv_obs_hist)
                per_sample = F.smooth_l1_loss(pred_geom, target_geom, reduction="none").mean(dim=-1)
                # Always keep aux_3d_head in autograd graph across DDP ranks even if valid_count == 0.
                loss_aux3d = (per_sample * sample_mask).sum() / valid_count.clamp_min(1.0)
                loss_total = loss_total + controller.aux3d_weight * loss_aux3d.to(loss_total.dtype)
                loss_aux3d_val = float(loss_aux3d.detach().item())

            if self.training:
                controller.record_step(
                    float(loss_fm.detach().item()), loss_distill_val, loss_aux3d_val, priv_frac
                )

        return {
            "loss": loss_total,
            "action_loss": action_loss,
            "action_mask": action_mask,
            "backbone_features": vl_embeds,
            "state_features": state_features,
        }

    action_head.forward = types.MethodType(distilled_forward, action_head)
    return controller
