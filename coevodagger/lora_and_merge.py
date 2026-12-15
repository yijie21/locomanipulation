import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, lora_alpha=32.):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scaling = lora_alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        update = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return self.base(x) + update.to(x.dtype) * self.scaling


def inject_vlm_lora(model, r=16, lora_alpha=32., target_suffixes=(
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")):
    backbone = model.backbone.model
    backbone.visual.requires_grad_(False)
    layers = backbone.language_model.requires_grad_(False).layers
    prefix = next(n for n, m in model.named_modules() if m is layers)
    paths = []
    for name, module in list(layers.named_modules()):
        if isinstance(module, nn.Linear) and name.endswith(target_suffixes):
            parent, _, attr = name.rpartition(".")
            setattr(layers.get_submodule(parent), attr, LoRALinear(module, r, lora_alpha))
            paths.append(f"{prefix}.{name}")
    assert paths
    return paths


def merge_lora_and_modality_wise_state_dicts(base_sd, tuned_sd, lora_alpha, lora_r,
                                             alpha_vlm=.85, alpha_cond=.55, alpha_dit=.35):
    merged = dict(base_sd)
    cond = ("action_head.vlln.", "action_head.vl_self_attention.", "action_head.state_encoder.")
    for key, w in base_sd.items():
        if key.startswith("action_head.") and w.is_floating_point():
            alpha = alpha_cond if key.startswith(cond) else alpha_dit
            merged[key] = torch.lerp(w.float(), tuned_sd[key].float(), alpha).to(w.dtype)
    for key, a in tuned_sd.items():
        if key.endswith(".lora_A"):
            prefix = key.removesuffix(".lora_A")
            w = base_sd[prefix + ".weight"]
            assert tuned_sd[prefix + ".base.weight"].shape == w.shape
            delta = (tuned_sd[prefix + ".lora_B"].float() @ a.float()) * (lora_alpha / lora_r)
            merged[prefix + ".weight"] = (w.float() + alpha_vlm * delta).to(w.dtype)
    assert merged.keys() == base_sd.keys()
    return merged


def compute_activation_subspace(cov_matrix, energy_threshold=.95):
    values, vectors = torch.linalg.eigh(cov_matrix.float())
    energy = values.flip(0).clamp_min(0).cumsum(0)
    k = int(torch.searchsorted(energy, energy[-1] * energy_threshold)) + 1
    return vectors[:, -k:].contiguous()


class NullSpaceProjector:
    def __init__(self, bases):
        self.bases = bases

    def project(self, name, grad):
        u = self.bases[name].to(grad)
        return grad - (grad @ u) @ u.T

    def register(self, model):
        for name in self.bases:
            model.get_parameter(name).register_hook(lambda g, key=name: self.project(key, g))
