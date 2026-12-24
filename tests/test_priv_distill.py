import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import priv_distill as pd_mod
import train_gr00t_sonic as launcher


def test_sidecar_index_history_and_takeover(tmp_path):
    obs = np.arange(50 * 80, dtype=np.float32).reshape(50, 80)
    npz = tmp_path / "sidecar.npz"
    np.savez(
        npz,
        priv_obs=obs,
        ep_raw_starts=np.array([0, 20], dtype=np.int64),
        ep_takeover=np.array([0, 10], dtype=np.int64),
        ep_lengths=np.array([20, 20], dtype=np.int64),
    )
    idx = pd_mod.PrivSidecarIndex.load(npz)
    idx.validate_episode_lengths([20, 20])
    with pytest.raises(ValueError):
        idx._verified = False
        idx.validate_episode_lengths([20, 19])

    # Ep 0, step 3 (takeover=0): lags (15,10,5,0) clamp to 0 -> [0, 0, 0, 3]
    h0 = idx.get_hist(0, 3).reshape(4, 80)
    np.testing.assert_array_equal(h0, obs[[0, 0, 0, 3]])

    # Ep 1, step 2 (raw_lo=20, takeover=10 -> cur=32): lags -> [20, 22, 27, 32] (uses real pre-takeover frames!)
    h1 = idx.get_hist(1, 2).reshape(4, 80)
    np.testing.assert_array_equal(h1, obs[[20, 22, 27, 32]])
    np.testing.assert_array_equal(idx.get_hist(1, 2)[pd_mod.PRIV_GEOM_SLICE], obs[32, 46:80])


def test_affine_and_oracle_velocity_exactness():
    rng = np.random.default_rng(7)
    lo = rng.uniform(-2.0, -0.5, size=78).astype(np.float32)
    hi = rng.uniform(0.5, 2.0, size=78).astype(np.float32)
    # Include a constant (zero-range) dimension to test mask safety.
    hi[5] = lo[5]

    sap = NS(
        clip_outliers=True,
        modality_configs={
            "unitree_g1_sonic": {
                "action": NS(
                    modality_keys=["motion_token", "left_hand_joints", "right_hand_joints"],
                    mean_std_embedding_keys=None,
                )
            }
        },
        norm_params={
            "unitree_g1_sonic": {
                "action": {
                    "motion_token": {"min": lo[:64], "max": hi[:64]},
                    "left_hand_joints": {"min": lo[64:71], "max": hi[64:71]},
                    "right_hand_joints": {"min": lo[71:78], "max": hi[71:78]},
                }
            }
        },
    )
    mid, scale, valid, clip = pd_mod.extract_action_affine(NS(state_action_processor=sap))
    assert clip and valid[5] == 0.0 and valid[0] == 1.0

    # Oracle teacher that knows exact ground-truth a_priv and returns exact v_priv = a_priv - z
    act_mean = rng.normal(0.0, 0.3, size=78).astype(np.float32)
    act_std = rng.uniform(0.2, 1.5, size=78).astype(np.float32)
    a_raw = rng.uniform(lo + 0.05, np.maximum(hi - 0.05, lo + 0.05), size=(3, 40, 78)).astype(np.float32)
    a_gr = np.clip((a_raw - mid) / scale, -1.0, 1.0) * valid
    a_priv_true = torch.tensor((a_raw - act_mean) / act_std)
    z = torch.randn(3, 40, 78)
    t = torch.tensor([0.1, 0.5, 0.9]).view(3, 1, 1)

    class OracleTeacher(nn.Module):
        def forward(self, x_t, t_1d, obs):
            return a_priv_true - z

    meta = {
        "obs_mean": [0.0] * 320,
        "obs_std": [1.0] * 320,
        "act_mean": act_mean.tolist(),
        "act_std": act_std.tolist(),
    }
    ctrl = pd_mod.PrivDistillController(
        teacher=OracleTeacher(),
        meta=meta,
        gr_mid=mid,
        gr_scale=scale,
        gr_valid=valid,
        clip_outliers=True,
        distill_weight=0.5,
        aux3d_weight=0.25,
    )
    v_teacher = ctrl.compute_teacher_velocity_gr(torch.tensor(a_gr), z, t, torch.zeros(3, 320))
    expected_v = torch.tensor(a_gr) - z
    torch.testing.assert_close(v_teacher, expected_v, atol=1e-5, rtol=1e-5)


def test_export_bf16_strips_aux3d_from_shards_and_index(tmp_path):
    src = tmp_path / "ckpt"
    dst = tmp_path / "bf16"
    src.mkdir()
    save_file(
        {
            "action_head.model.weight": torch.ones(4, 4, dtype=torch.float32),
            "action_head.aux_3d_head.net.1.weight": torch.ones(8, 4, dtype=torch.float32),
        },
        src / "model-00001-of-00001.safetensors",
    )
    (src / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 999},
                "weight_map": {
                    "action_head.model.weight": "model-00001-of-00001.safetensors",
                    "action_head.aux_3d_head.net.1.weight": "model-00001-of-00001.safetensors",
                },
            }
        )
    )
    launcher.export_bf16_checkpoint(src, dst, strip_prefixes=(pd_mod.AUX_3D_PREFIX,))
    tensors = load_file(dst / "model-00001-of-00001.safetensors")
    assert list(tensors.keys()) == ["action_head.model.weight"]
    assert tensors["action_head.model.weight"].dtype == torch.bfloat16
    index = json.loads((dst / "model.safetensors.index.json").read_text())
    assert list(index["weight_map"].keys()) == ["action_head.model.weight"]
    assert index["metadata"]["total_size"] == 4 * 4 * 2


def test_pool_visual_tokens_fallback():
    vl = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [10.0, 20.0]], [[2.0, 4.0], [6.0, 8.0], [100.0, 200.0]]])
    out = NS(
        backbone_attention_mask=torch.tensor([[1, 1, 0], [1, 1, 0]]),
        image_mask=torch.tensor([[0, 1, 0], [0, 0, 0]]),
    )
    pooled = pd_mod.PrivDistillController.pool_visual_tokens(vl, out)
    # Sample 0 has visual token at idx 1 -> [3, 4]; Sample 1 has 0 visual tokens -> fallback attn_mask [4, 6]
    torch.testing.assert_close(pooled, torch.tensor([[3.0, 4.0], [4.0, 6.0]]))


def test_install_priv_distillation_forward_and_grad(tmp_path, monkeypatch):
    # Minimal mock GR00T action head exercising distilled_forward end-to-end (including mixed valid/invalid batch).
    from train_priv_flow_teacher import PrivFlowDiT

    teacher = PrivFlowDiT()
    torch.save(teacher.state_dict(), tmp_path / "priv_flow.pt")
    (tmp_path / "priv_flow_meta.json").write_text(
        json.dumps(
            {
                "obs_mean": [0.0] * 320,
                "obs_std": [1.0] * 320,
                "act_mean": [0.0] * 78,
                "act_std": [1.0] * 78,
            }
        )
    )

    class DummyActionHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = NS(
                backbone_embedding_dim=16,
                state_history_length=1,
                add_pos_embed=False,
                use_alternate_vl_dit=False,
                action_prefix_loss_frames=10,
                action_prefix_loss_weight=1.0,
            )
            self.state_dropout_prob = 0.0
            self.num_timestep_buckets = 1000
            self.state_encoder = lambda s, e: torch.zeros(s.shape[0], 1, 16)
            self.action_encoder = lambda x, t, e: torch.zeros(x.shape[0], x.shape[1], 16)
            self.proj = nn.Linear(16, 132)
            self.model = lambda **kw: (kw["hidden_states"], None)
            self.action_decoder = lambda h, e: self.proj(h)

        def set_frozen_modules_to_eval_mode(self):
            pass

        def process_backbone_output(self, out):
            return out

        def sample_time(self, bs, device, dtype):
            return torch.full((bs,), 0.5, device=device, dtype=dtype)

    class BatchDict(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    sap = NS(
        clip_outliers=True,
        modality_configs={
            "unitree_g1_sonic": {
                "action": NS(
                    modality_keys=["motion_token", "left_hand_joints", "right_hand_joints"],
                    mean_std_embedding_keys=None,
                )
            }
        },
        norm_params={
            "unitree_g1_sonic": {
                "action": {
                    "motion_token": {"min": -np.ones(64), "max": np.ones(64)},
                    "left_hand_joints": {"min": -np.ones(7), "max": np.ones(7)},
                    "right_hand_joints": {"min": -np.ones(7), "max": np.ones(7)},
                }
            }
        },
    )
    model = NS(action_head=DummyActionHead())
    pd_mod.install_priv_distillation(
        model,
        NS(state_action_processor=sap),
        tmp_path,
        distill_weight=0.5,
        aux3d_weight=0.25,
    )
    assert hasattr(model.action_head, "aux_3d_head")
    # Teacher must NOT be registered as a submodule of action_head (zero checkpoint/DDP pollution)
    assert "teacher" not in dict(model.action_head.named_modules())

    vl = torch.randn(2, 6, 16, requires_grad=True)
    bb = BatchDict(
        backbone_features=vl,
        backbone_attention_mask=torch.ones(2, 6, dtype=torch.bool),
        image_mask=torch.tensor([[0, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0]], dtype=torch.bool),
    )
    mask = torch.zeros(2, 40, 132)
    mask[:, :, :78] = 1.0
    ai = BatchDict(
        state=torch.zeros(2, 1, 46),
        action=torch.zeros(2, 40, 132),
        action_mask=mask,
        embodiment_id=torch.tensor([11, 11]),
        priv_obs_hist=torch.randn(2, 320),
        priv_valid=torch.tensor([1.0, 0.0]),  # mixed batch: 1 sim + 1 human!
    )
    out = model.action_head(bb, ai)
    out["loss"].backward()
    assert vl.grad is not None and float(vl.grad.abs().sum()) > 0
    # Sample 1 had priv_valid=0 -> its visual tokens should get zero aux3d grad
    assert float(vl.grad[1].abs().sum()) == 0.0
    assert float(vl.grad[0].abs().sum()) > 0.0
    for p in model.action_head.aux_3d_head.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # Edge case: batch with ALL priv_valid=0 (all human demos) must still populate finite zero grads on aux_3d_head (DDP safe)
    model.action_head.zero_grad()
    vl2 = torch.randn(2, 6, 16, requires_grad=True)
    bb2 = BatchDict(
        backbone_features=vl2,
        backbone_attention_mask=torch.ones(2, 6, dtype=torch.bool),
        image_mask=torch.tensor([[0, 1, 1, 0, 0, 0], [0, 1, 1, 0, 0, 0]], dtype=torch.bool),
    )
    ai2 = BatchDict(
        state=torch.zeros(2, 1, 46),
        action=torch.zeros(2, 40, 132),
        action_mask=mask,
        embodiment_id=torch.tensor([11, 11]),
        priv_obs_hist=torch.zeros(2, 320),
        priv_valid=torch.tensor([0.0, 0.0]),
    )
    model.action_head(bb2, ai2)["loss"].backward()
    for p in model.action_head.aux_3d_head.parameters():
        assert p.grad is not None and float(p.grad.abs().sum()) == 0.0
