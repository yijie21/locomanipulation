"""Failure-risk predictor, the student monitor and the takeover-root rule (ported from coevodagger/risk_predictor.py).

`FailureRiskPredictor` scores the chance that the student fails from the current state, from pooled VLM tokens,
a proprioceptive history, a summary of the next action chunk and the task stage. `FailureMonitor` pairs it with the
physical monitor. `select_takeover_root` picks the snapshot the teacher takes over from (decision Q2 A).

Changes from the legacy rule, both in `select_takeover_root`:
- tail guard: a root within `min_tail` ticks of the episode end (the legacy result when the only alert, risk
  crossing or failure comes at the end) moves back to end - `rewind_ticks`, clamped to >= `min_tick`;
- lost from start: when no record before the alert scores below `risk_hi` (a predictor trained on a task whose MC
  labels are all "fail", BC2), the root is the earliest eligible record, so the whole episode can be taken over
  (decision Q13 A). The legacy rule rewound from the alert instead.
`min_tick` defaults to 20, the value every legacy caller passed (the legacy signature said 10).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VIS_DIM, NUM_VIS_TOKENS = 2048, 32
PROP_HIST, PROP_DIM = 16, 154
ACT_FEAT_DIM, MAX_STAGES, D_MODEL = 264, 8, 192
CHUNK_LEN, ACTION_DIM = 40, 66


def pool_visual_tokens(backbone_features, image_mask, num_tokens=NUM_VIS_TOKENS):
    """Average-pool the image tokens of the first batch item to `num_tokens` fp16 tokens."""
    tokens = backbone_features[0]
    if image_mask is not None and image_mask.any():
        tokens = tokens[image_mask[0]]
    return F.adaptive_avg_pool1d(tokens.float().T, num_tokens).T.half().contiguous()


def summarize_action_chunk(chunk40):
    """Mean of each 10-tick quarter of a 40x66 chunk, flattened to 264 values."""
    return np.asarray(chunk40, dtype=np.float32).reshape(4, CHUNK_LEN // 4, ACTION_DIM).mean(axis=1).ravel()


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
        self.fuse = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.film = nn.Linear(d, 2 * d)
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


def load_predictor(path, device="cpu"):
    """A trained predictor from `train_risk`'s `risk_best.pt`, in eval mode."""
    model = FailureRiskPredictor()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


class FailureMonitor:
    """Physical monitor plus the learned risk score; risk is 0 in physical-only mode (no predictor).

    `physical` defaults to `monitor.PhysicalMonitor(env)` from the runtime package.
    """

    def __init__(self, env, predictor=None, physical=None):
        if physical is None:
            from .monitor import PhysicalMonitor

            physical = PhysicalMonitor(env)
        self.physical = physical
        self.predictor = predictor

    @torch.no_grad()
    def predict_risk(self, vis_tokens, prop_hist, action_chunk, stage, total_stages, tick_frac):
        if self.predictor is None:
            return 0.0
        device = next(self.predictor.parameters()).device
        features = (
            vis_tokens,
            np.asarray(prop_hist),
            summarize_action_chunk(action_chunk),
            stage,
            total_stages,
            tick_frac,
        )
        batch = [torch.as_tensor(x, device=device).unsqueeze(0) for x in features]
        return self.predictor(*batch).sigmoid().item()

    @staticmethod
    def select_takeover_root(records, **kwargs):
        return select_takeover_root(records, **kwargs)


def select_takeover_root(
    records,
    risk_hi=0.65,
    risk_lo=0.35,
    min_tick=20,
    risk_jump=0.15,
    rewind_ticks=80,
    min_tail=40,
    end_tick=None,
):
    """Index of the record to take over from, and how it was chosen.

    `records` are the student's query records in tick order, each with `tick`, `risk` and `phys_alert`.
    `end_tick` is the episode's last tick (default: the last record's tick). The alert is the first physical
    alert, else the first risk crossing (`risk_hi` crossed from below, or a rise of `risk_jump` over the running
    minimum) at tick >= `min_tick`, else the episode end ("terminal"). The root is a record before the alert
    without a physical alert. `min_tail` defaults to one 40-tick handback window; an episode shorter than
    `min_tick + min_tail` keeps the `min_tick` clamp even inside the tail.

    Returns `(index, info)`; info has `t_alert`, `t0_tick`, `alert_source`, `t0_risk` and `root_rule`
    (low_risk, rewind, min_risk, lost_from_start or tail_guard).
    """
    if not records:
        raise ValueError("No records to choose a takeover root from")
    if not 0 <= min_tail <= rewind_ticks:
        raise ValueError(f"min_tail must lie in [0, rewind_ticks]; got {min_tail}, {rewind_ticks}")
    tick = [r["tick"] for r in records]
    risk = [r["risk"] for r in records]
    end = tick[-1] if end_tick is None else end_tick
    source = "terminal"
    min_risk = risk[0]
    for i, rec in enumerate(records):
        if rec["phys_alert"]:
            source = "physical"
            break
        if i > 0 and tick[i] >= min_tick and (min_risk < risk_hi <= risk[i] or risk[i] - min_risk >= risk_jump):
            source = "risk"
            break
        min_risk = min(min_risk, risk[i])
    alert = i
    clean = [j for j in range(alert + 1) if not records[j]["phys_alert"]]
    if not clean:
        raise ValueError("No clean takeover snapshot before alert")
    eligible = [j for j in clean if tick[j] >= min_tick] or clean
    preferred = [j for j in eligible if risk[j] <= risk_lo]
    if min(risk[j] for j in eligible) >= risk_hi:
        root, rule = eligible[0], "lost_from_start"
    elif preferred:
        root, rule = preferred[-1], "low_risk"
    else:
        rewound = []
        if source != "risk" and tick[alert] > rewind_ticks:
            rewound = [j for j in eligible if tick[j] <= tick[alert] - rewind_ticks]
        if rewound:
            root, rule = rewound[-1], "rewind"
        else:
            root, rule = min(reversed(eligible), key=lambda j: risk[j]), "min_risk"
    if end - tick[root] < min_tail:
        before = [j for j in eligible if tick[j] <= end - rewind_ticks]
        root, rule = (before[-1] if before else eligible[0]), "tail_guard"
    return root, dict(t_alert=tick[alert], t0_tick=tick[root], alert_source=source, t0_risk=risk[root], root_rule=rule)
