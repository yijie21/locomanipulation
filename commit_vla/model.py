"""Residual conditioning for the GR00T action head, including steerer inference."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .features import ABLATION_MODES, ACT_DIM, HIST_LEN, HORIZON, TRACK_DIM, VEL_DIM

EF_KEYS = ("vel_feat", "act_hist", "hist_mask", "track_err", "suffix_66", "suffix_mask", "age_norm")


class ExecutionFeedbackAdapter(nn.Module):
    def __init__(self, embed_dim=1536, ablation_mode="full", p_drop_vel=.25, p_drop_hist=.25,
                 p_drop_suffix=.50, hidden_dim=256, suffix_scale=1.0, use_track_err=True):
        super().__init__()
        if ablation_mode not in ABLATION_MODES or not all(
                0 <= p <= 1 for p in (p_drop_vel, p_drop_hist, p_drop_suffix)):
            raise ValueError("Invalid ablation mode or dropout probability")
        self.ablation_mode = ablation_mode
        self.p_drop_vel, self.p_drop_hist, self.p_drop_suffix = p_drop_vel, p_drop_hist, p_drop_suffix
        self.embed_dim, self.hidden_dim = embed_dim, hidden_dim
        self.suffix_scale = float(suffix_scale)
        self.use_track_err = bool(use_track_err)
        h = hidden_dim

        def mlp(width):
            return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, h), nn.SiLU(), nn.Linear(h, embed_dim))

        self.vel_mlp = mlp(VEL_DIM + TRACK_DIM)
        self.hist_conv = nn.Sequential(nn.Conv1d(ACT_DIM + 1, h, 3, padding=1), nn.SiLU(),
                                       nn.Conv1d(h, h, 3, padding=1), nn.SiLU())
        self.hist_proj = nn.Sequential(nn.LayerNorm(2*h), nn.Linear(2*h, embed_dim))
        self.suffix_mlp = mlp(ACT_DIM + 2)
        for branch in (self.vel_mlp, self.hist_proj, self.suffix_mlp):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)
        self.adv_head = nn.Sequential(nn.LayerNorm(embed_dim + h), nn.Linear(embed_dim + h, 128),
                                      nn.SiLU(), nn.Linear(128, 1))

    def forward(self, state_features, vel_feat, act_hist, hist_mask, track_err, suffix_66,
                suffix_mask, age_norm):
        b, mode = len(state_features), self.ablation_mode
        shapes = ((1, self.embed_dim), (VEL_DIM,), (HIST_LEN, ACT_DIM), (HIST_LEN,),
                  (TRACK_DIM,), (HORIZON, ACT_DIM), (HORIZON,))
        for x, shape in zip((state_features, vel_feat, act_hist, hist_mask, track_err,
                             suffix_66, suffix_mask), shapes):
            if x.shape != (b, *shape):
                raise ValueError(f"Expected {(b, *shape)}, got {x.shape}")

        def keep(prob):
            if self.training and prob:
                return (torch.rand(b, 1, device=state_features.device) >= prob).to(state_features)
            return 1.

        if mode == "shuffled_hist":
            if b > 1:
                vel_feat, act_hist, hist_mask, track_err = (
                    x.roll(1, 0) for x in (vel_feat, act_hist, hist_mask, track_err))
            else:
                vel_feat = -vel_feat
                act_hist = act_hist.flip(1)
                track_err = torch.zeros_like(track_err)
        full = mode in ("full", "shuffled_hist")
        state = torch.zeros_like(state_features[:, 0])
        action = state.new_zeros(b, HORIZON, self.embed_dim)
        pooled = state.new_zeros(b, self.hidden_dim)
        if full or mode in ("vel_only", "vel_suffix", "causal_fb"):
            trk = track_err if self.use_track_err else torch.zeros_like(track_err)
            state = self.vel_mlp(torch.cat((vel_feat, trk), -1)) * keep(self.p_drop_vel)
        if full or mode in ("hist_only", "causal_fb"):
            mask = hist_mask.unsqueeze(-1)
            x = torch.cat((act_hist * mask, mask), -1)
            hidden = self.hist_conv(x.transpose(1, 2)).transpose(1, 2) * mask
            mean = hidden.sum(1) / mask.sum(1).clamp_min(1)
            hist = self.hist_proj(torch.cat((mean, hidden[:, -1]), -1))
            state = state + hist * keep(self.p_drop_hist) * mask[:, -1]
        if full or mode in ("suffix_only", "vel_suffix"):
            valid = suffix_mask * keep(self.p_drop_suffix)
            age = age_norm.reshape(b, 1).expand_as(valid)
            x = torch.cat((suffix_66, suffix_mask[..., None], age[..., None]), -1)
            hidden = self.suffix_mlp[:-1](x)
            action = self.suffix_mlp[-1](hidden) * (self.suffix_scale * valid[..., None])
            pooled = (hidden * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        pred = self.adv_head(torch.cat((state_features[:, 0] + state, pooled), -1))
        return state[:, None], action, pred[:, 0]


def attach_execution_feedback_adapter(action_head, adapter):
    """Scope both hooks to one head call, spanning all ODE steps for inference."""
    if "ef_adapter" in action_head._modules:
        raise ValueError("Adapter already attached")
    action_head.ef_adapter = adapter
    active = ContextVar("active_ef_inputs", default=None)

    @contextmanager
    def conditioning(inputs):
        call = {"inputs": inputs}
        token = active.set(call)
        try:
            yield call
        finally:
            active.reset(token)

    def state_hook(module, args, output):
        call = active.get()
        if call is not None:
            inputs = call["inputs"]
            dtype = next(adapter.parameters()).dtype
            if len(inputs["vel_feat"]) == 1 and len(output) > 1:
                inputs = {k: inputs[k].expand(len(output), *inputs[k].shape[1:]) for k in EF_KEYS}
            delta, call["action"], call["adv"] = adapter(
                output.to(dtype), *(inputs[k].to(device=output.device, dtype=dtype) for k in EF_KEYS))
            return output + delta.to(output)

    def action_hook(module, args, output):
        call = active.get()
        if call is not None:
            return output + call["action"].to(output)

    def wrap(method):
        @wraps(method)
        def run(backbone_output, action_input, *args, **kwargs):
            if active.get() is not None or "vel_feat" not in action_input:
                return method(backbone_output, action_input, *args, **kwargs)
            with conditioning(action_input) as call:
                result = method(backbone_output, action_input, *args, **kwargs)
                result["pred_delta_adv"] = call["adv"]
                return result
        return run

    action_head.state_encoder.register_forward_hook(state_hook)
    action_head.action_encoder.register_forward_hook(action_hook)
    action_head.ef_context = conditioning
    action_head.forward = wrap(action_head.forward)
    if hasattr(action_head, "_encode_features"):
        action_head._encode_features = wrap(action_head._encode_features)
    if hasattr(action_head, "get_action"):
        action_head.get_action = wrap(action_head.get_action)


@torch.no_grad()
def sample_actions_with_ef(steerer, obs, ef_batch, init_noise=None):
    if steerer.ah.num_inference_timesteps != 4:
        raise ValueError("Expected four flow steps")
    with steerer.ah.ef_context(ef_batch) as call:
        chunks, _ = steerer.sample_flow_chunks(obs, init_noise=init_noise)
        return chunks[0], call["adv"].item()


@torch.no_grad()
def sample_actions_batch_with_ef(steerer, obs, ef_single, init_noise):
    k = len(init_noise)
    if not k or init_noise.shape != (k, HORIZON, steerer.ah.action_dim) or steerer.ah.num_inference_timesteps != 4:
        raise ValueError("Expected K noise particles and four flow steps")
    with steerer.ah.ef_context(ef_single) as call:
        chunks, _ = steerer.sample_flow_chunks(obs, num_particles=k, init_noise=init_noise)
        if chunks.shape != (k, HORIZON, ACT_DIM):
            raise ValueError(f"Invalid flow chunks {chunks.shape}")
        return chunks, call["adv"][0].item()


def save_ef_adapter(adapter, out_dir):
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    keys = ("embed_dim", "ablation_mode", "p_drop_vel", "p_drop_hist", "p_drop_suffix",
            "hidden_dim", "suffix_scale", "use_track_err")
    config = {k: vars(adapter)[k] for k in keys}
    (path / "ef_adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(adapter.state_dict(), path / "ef_adapter.safetensors")


def load_ef_adapter(out_dir, device):
    path = Path(out_dir)
    adapter = ExecutionFeedbackAdapter(**json.loads((path / "ef_adapter_config.json").read_text()))
    adapter.load_state_dict(load_file(path / "ef_adapter.safetensors"))
    return adapter.to(device).eval()
