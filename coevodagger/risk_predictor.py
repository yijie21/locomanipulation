import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .physical_monitor import PhysicalMonitor

VIS_DIM, NUM_VIS_TOKENS = 2048, 32
PROP_HIST, PROP_DIM = 16, 154
ACT_FEAT_DIM, MAX_STAGES, D_MODEL = 264, 8, 192


def pool_visual_tokens(backbone_features, image_mask, num_tokens=NUM_VIS_TOKENS):
    tokens = backbone_features[0]
    if image_mask is not None and image_mask.any():
        tokens = tokens[image_mask[0]]
    return F.adaptive_avg_pool1d(tokens.float().T, num_tokens).T.half().contiguous()


def summarize_action_chunk(chunk40):
    return np.asarray(chunk40, dtype=np.float32).reshape(4, 10, 66).mean(axis=1).ravel()


class FailureRiskPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        d = D_MODEL
        self.stage = nn.Sequential(nn.Linear(MAX_STAGES + 2, d), nn.SiLU(), nn.Linear(d, d))
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(VIS_DIM, d)
        self.value = nn.Linear(VIS_DIM, d)
        self.prop = nn.Sequential(nn.Conv1d(PROP_DIM, d, 3, padding=1), nn.SiLU(), nn.AdaptiveAvgPool1d(1))
        self.action = nn.Sequential(nn.Linear(ACT_FEAT_DIM, d), nn.SiLU(), nn.Linear(d, d))
        self.fuse = nn.Sequential(nn.Linear(3*d, d), nn.SiLU(), nn.Linear(d, d))
        self.film = nn.Linear(d, 2*d)
        self.head = nn.Linear(d, 1)

    def forward(self, vis_tokens, prop_hist, action_features, stage, total_stages, tick_frac):
        onehot = F.one_hot(stage.long().clamp_max(MAX_STAGES - 1), MAX_STAGES)
        progress = stage / total_stages.clamp_min(1)
        emb = self.stage(torch.cat((onehot, progress[:, None], tick_frac[:, None]), dim=1).float())
        vis = vis_tokens.float()
        pooled = F.scaled_dot_product_attention(self.query(emb)[:, None], self.key(vis), self.value(vis))
        prop = self.prop(prop_hist.float().transpose(1, 2)).squeeze(-1)
        act = self.action(action_features.float())
        h = self.fuse(torch.cat((pooled[:, 0], prop, act), dim=1))
        gamma, beta = self.film(emb).chunk(2, dim=1)
        return self.head(F.silu(h * (1 + gamma) + beta)).squeeze(-1)


class FailureMonitor:
    def __init__(self, env, predictor=None):
        self.physical = PhysicalMonitor(env)
        self.predictor = predictor

    @torch.no_grad()
    def predict_risk(self, vis_tokens, prop_hist, action_chunk, stage, total_stages, tick_frac):
        if self.predictor is None:
            return 0.  # Physical-only mode.
        device = next(self.predictor.parameters()).device
        features = (vis_tokens, np.asarray(prop_hist), summarize_action_chunk(action_chunk),
                    stage, total_stages, tick_frac)
        batch = [torch.as_tensor(x, device=device).unsqueeze(0) for x in features]
        return self.predictor(*batch).sigmoid().item()

    @staticmethod
    def select_takeover_root(records, risk_hi=.65, risk_lo=.35, min_tick=10, risk_jump=.15, rewind_ticks=80):
        source = "terminal"
        min_risk = records[0]["risk"]
        for i, rec in enumerate(records):
            if rec["phys_alert"]:
                source = "physical"
                break
            risk = rec["risk"]
            if i > 0 and rec["tick"] >= min_tick and (min_risk < risk_hi <= risk or risk - min_risk >= risk_jump):
                source = "risk"
                break
            min_risk = min(min_risk, risk)
        clean = [j for j in range(i+1) if not records[j]["phys_alert"]]
        if not clean:
            raise ValueError("No clean takeover snapshot before alert")
        clean = [j for j in clean if records[j]["tick"] >= min_tick] or clean
        preferred = [j for j in clean if records[j]["risk"] <= risk_lo]
        if not preferred and source != "risk" and rec["tick"] > rewind_ticks:
            preferred = [j for j in clean if records[j]["tick"] <= rec["tick"] - rewind_ticks]
        root = preferred[-1] if preferred else min(reversed(clean), key=lambda j: records[j]["risk"])
        return root, dict(t_alert=rec["tick"], t0_tick=records[root]["tick"],
                          alert_source=source, t0_risk=records[root]["risk"])
