import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_priv_flow_dpo as dpo_mod
from train_priv_flow_teacher import PrivFlowDiT


def test_step_weights_downweight_mid_pauses_and_protect_tail():
    obs = np.zeros((200, 80), dtype=np.float32)
    # Moving [0:50], static [50:110], moving [110:145], static tail [145:200]
    for t in range(1, 50):
        obs[t, 0] = obs[t - 1, 0] + 0.05
    obs[50:110, 0] = obs[49, 0]
    for t in range(110, 145):
        obs[t, 0] = obs[t - 1, 0] + 0.05
    obs[145:, 0] = obs[144, 0]
    w = dpo_mod.compute_step_weights(obs, np.array([0]), np.array([200]), static_weight=0.2)
    assert np.allclose(w[:49], 1.0)
    assert np.allclose(w[50:109], 0.2)
    assert np.allclose(w[110:144], 1.0)
    assert np.allclose(w[150:], 1.0)  # protected final 50-tick hold


def test_history_dropout_replaces_past_slots_with_current():
    torch.manual_seed(0)
    obs = torch.arange(4 * 320, dtype=torch.float32).view(4, 320)
    dropped = dpo_mod.apply_history_dropout(obs, drop_prob=1.0).view(4, 4, 80)
    for slot in range(3):
        torch.testing.assert_close(dropped[:, slot, :], dropped[:, 3, :])
    unchanged = dpo_mod.apply_history_dropout(obs, drop_prob=0.0)
    torch.testing.assert_close(unchanged, obs)


def test_flow_dpo_loss_separates_pos_from_neg_and_keeps_ref_frozen():
    torch.manual_seed(7)
    ref = PrivFlowDiT(d=64, n_heads=2, n_layers=2).eval().requires_grad_(False)
    model = deepcopy(ref).train().requires_grad_(True)
    ref_snap = {k: v.clone() for k, v in ref.state_dict().items()}

    # Same state s, distinct decisive positive action vs stagnant negative action
    s = torch.randn(8, 320)
    a_pos = torch.ones(8, 40, 78) * 1.5
    a_neg = torch.zeros(8, 40, 78)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    torch.manual_seed(123)
    loss0, m0 = dpo_mod.flow_dpo_loss(model, ref, s, a_pos, s, a_neg, beta=10.0, sft_weight=0.25)
    assert abs(m0["loss_dpo"] - np.log(2.0)) < 1e-4

    for _ in range(12):
        opt.zero_grad()
        loss, m = dpo_mod.flow_dpo_loss(model, ref, s, a_pos, s, a_neg, beta=10.0, sft_weight=0.25)
        loss.backward()
        opt.step()

    assert m["dpo_acc"] >= 0.85
    assert m["margin"] > 0.05
    assert m["pos_mse"] < m["neg_mse"]
    # Reference model must remain bit-identically frozen
    for k, v in ref.state_dict().items():
        torch.testing.assert_close(v, ref_snap[k])
