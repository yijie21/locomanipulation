"""Train a conditional flow on privileged histories and export the EMA velocity field."""

import argparse
import json
import math
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path

ABLATIONS = ("none", "no_history", "no_goal", "proprio_only")
GOAL_OBS_INDICES = (62, 63, 64, 65, 66, 67, 74, 79)
PROPRIO_MASK_INDICES = tuple(range(53, 75)) + (78, 79)
MASKS = {"no_goal": GOAL_OBS_INDICES, "proprio_only": PROPRIO_MASK_INDICES}

# Parse before importing PyTorch so --help also works on simulation hosts.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--winners-dirs", nargs="*", type=Path, default=[])
    parser.add_argument("--winner-repeat", type=int, default=3)
    parser.add_argument("--max-winner-static", type=float, default=0.15)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--max-steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--obs-noise", type=float, default=0.01)
    parser.add_argument("--ablation", choices=ABLATIONS, default="none")
    cli_args = parser.parse_args()
    if min(cli_args.batch_size, cli_args.max_steps) < 1:
        parser.error("batch-size and max-steps must be positive")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.adaln = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, cond):
        shift, scale, gate, shift2, scale2, gate2 = self.adaln(cond).chunk(6, -1)
        y = self.norm(x) * (1 + scale) + shift
        b, n, d = y.shape
        q, k, v = self.qkv(y).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        weights = ((q @ k.transpose(-1, -2)) * ((d // self.heads) ** -0.5)).softmax(-1)
        x = x + gate * self.proj((weights @ v).transpose(1, 2).reshape(b, n, d))
        return x + gate2 * self.mlp(self.norm(x) * (1 + scale2) + shift2)


class PrivFlowDiT(nn.Module):
    def __init__(self, d=384, n_heads=6, n_layers=6):
        super().__init__()
        self.obs_enc = nn.Sequential(nn.LayerNorm(320), nn.Linear(320, d), nn.SiLU(), nn.Linear(d, d))
        self.register_buffer("freq", 1000 * torch.exp(-math.log(10000) * torch.arange(32) / 32))
        self.t_enc = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.in_proj = nn.Linear(78, d)
        self.pos = nn.Parameter(0.02 * torch.randn(1, 40, d))
        self.blocks = nn.ModuleList(DiTBlock(d, n_heads) for _ in range(n_layers))
        self.final = nn.Linear(d, 2 * d)
        self.norm = nn.LayerNorm(d, elementwise_affine=False)
        self.out = nn.Linear(d, 78)

    def forward(self, x_t, t, obs):
        phase = t[:, None] * self.freq
        cond = self.obs_enc(obs) + self.t_enc(torch.cat([phase.sin(), phase.cos()], -1))
        cond = F.silu(cond[:, None])
        x = self.in_proj(x_t) + self.pos
        for block in self.blocks:
            x = block(x, cond)
        shift, scale = self.final(cond).chunk(2, -1)
        return self.out(self.norm(x) * (1 + scale) + shift)


def ablation_lags(ablation):
    return (0, 0, 0, 0) if ablation == "no_history" else (15, 10, 5, 0)


def load_data(path, device, winners_dirs=(), winner_repeat=3, max_winner_static=0.15, ablation="none"):
    with np.load(path) as data:
        starts, lengths = data["ep_starts"], data["ep_lengths"]
        obs, actions = data["priv_obs"], data["actions"]
    if not np.array_equal(starts, lengths.cumsum() - lengths) or lengths.sum() != len(obs) or len(actions) != len(obs):
        raise ValueError("Inconsistent episode boundaries")
    obs_list, act_list, len_list = [obs], [actions], [lengths]
    added_eps = 0
    for wdir in winners_dirs:
        for fp in sorted(Path(wdir).glob("*.npz")):
            with np.load(fp) as w:
                if float(w["score"].item()) < 99.9 or float(w["static_frac"].item()) > max_winner_static:
                    continue
                w_obs = np.asarray(w["priv_obs"], dtype=np.float32)
                w_act = np.asarray(w["actions"], dtype=np.float32)
                if w_obs.ndim != 2 or w_obs.shape[1] != 80 or w_act.shape != (len(w_obs), 78):
                    raise ValueError(f"Invalid winner shape in {fp}")
                for _ in range(winner_repeat):
                    obs_list.append(w_obs)
                    act_list.append(w_act)
                    len_list.append(np.array([len(w_obs)], dtype=np.int64))
                added_eps += 1
    obs = np.concatenate(obs_list, axis=0)
    if mask := MASKS.get(ablation):
        obs[:, mask] = 0.0
    actions = np.concatenate(act_list, axis=0)
    lengths = np.concatenate(len_list, axis=0)
    starts = lengths.cumsum() - lengths
    if added_eps:
        print(f"Merged {added_eps} fluid 100.0 winners (x{winner_repeat}) -> total {len(lengths)} eps ({len(obs)} frames)", flush=True)
    lo = np.repeat(starts, lengths)
    hi = np.repeat(starts + lengths - 1, lengths)
    ticks = np.arange(len(obs))
    means, stds = [], []
    for lag in ablation_lags(ablation):
        frames = obs[np.maximum(ticks - lag, lo)]
        means.append(frames.mean(0, dtype=np.float64))
        stds.append(frames.std(0, dtype=np.float64))
    stats = [
        np.concatenate(means),
        np.concatenate(stds).clip(0.001),
        actions.mean(0, dtype=np.float64),
        actions.std(0, dtype=np.float64).clip(0.001),
    ]
    return [torch.as_tensor(a, device=device) for a in (obs, actions, lo, hi)], [
        torch.as_tensor(a, dtype=torch.float32, device=device) for a in stats
    ]


def sample_chunks(data, ticks, ablation="none"):
    obs, act, lo, hi = data
    history = torch.stack([(ticks - lag).maximum(lo[ticks]) for lag in ablation_lags(ablation)], 1)
    chunk = ticks[:, None] + torch.arange(40, device=ticks.device)
    return obs[history].flatten(1), act[chunk.minimum(hi[ticks, None])]


@torch.no_grad()
def export_model(model, stats, out_dir, ablation="none"):
    model.cpu().eval()
    meta = dict(
        horizon=40, action_dim=78, obs_dim=320, history_len=4, history_stride=5, flow_steps=8, ablation=ablation
    )
    for name, value in zip(("obs_mean", "obs_std", "act_mean", "act_std"), stats, strict=True):
        meta[name] = value.tolist()
    (out_dir / "priv_flow_meta.json").write_text(json.dumps(meta))
    checkpoint = out_dir / "priv_flow.pt"
    torch.save(model.state_dict(), checkpoint)
    path = out_dir / "priv_flow.onnx"
    names = ["x_t", "t", "obs"]
    inputs = (torch.randn(2, 40, 78), torch.rand(2), torch.randn(2, 320))
    torch.onnx.export(
        model,
        inputs,
        path,
        input_names=names,
        output_names=["v_pred"],
        opset_version=17,
        dynamic_axes={k: {0: "batch"} for k in names + ["v_pred"]},
        dynamo=False,
    )
    if find_spec("onnxruntime") is None:
        model.load_state_dict(torch.load(checkpoint, weights_only=True))
        return
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {k: v.numpy() for k, v in zip(names, inputs, strict=True)}
    error = np.abs(session.run(None, feeds)[0] - model(*inputs).numpy()).max()
    if not error < 1e-3:
        raise ValueError(f"ONNX max_abs_diff={error}")
    print(f"ONNX max_abs_diff={error}")


def main(args):
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data, stats = load_data(
        args.dataset, device, args.winners_dirs, args.winner_repeat, args.max_winner_static, args.ablation
    )
    mask = MASKS.get(args.ablation)
    om, osd, am, asd = stats
    model = PrivFlowDiT().to(device)
    ema = deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    warm = max(1, int(0.05 * args.max_steps))
    for step in range(args.max_steps):
        progress = max(0, step - warm) / max(1, args.max_steps - warm)
        opt.param_groups[0]["lr"] = 3e-4 * min(1, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * progress))
        ticks = torch.randint(len(data[0]), (args.batch_size,), device=device)
        obs, a = sample_chunks(data, ticks, args.ablation)
        obs = ((obs - om) / osd).clamp(-10, 10) + args.obs_noise * torch.randn_like(obs)
        if mask:
            obs.view(-1, 4, 80)[:, :, mask] = 0.0
        a = (a - am) / asd
        t = torch.rand(args.batch_size, device=device)
        z = torch.randn_like(a)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            pred = model(torch.lerp(z, a, t[:, None, None]), t, obs)
            loss = F.mse_loss(pred, a - z)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for target, param in zip(ema.parameters(), model.parameters(), strict=True):
                target.lerp_(param, 0.005)
        if step % 100 == 0:
            print(f"step={step + 1} loss={loss.item():.5f}", flush=True)
    export_model(ema, stats, args.out_dir, args.ablation)


if __name__ == "__main__":
    main(cli_args)
