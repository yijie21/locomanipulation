"""LocoMan student training: config precedence, single-GPU plan, dry run, GR00T patches on doubles, WiSE export."""

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from locomani.locoman import train
from locomani.locoman.dataset import COLUMNS
from locomani.locoman.lora import LoRALinear

ZERO2 = {
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",
    "gradient_clipping": "auto",
    "fp16": {"enabled": "auto", "loss_scale": 0},
    "bf16": {"enabled": "auto"},
    "zero_optimization": {"stage": 2, "overlap_comm": True},
}


def fake_gr00t_root(tmp_path, zero=ZERO2):
    root = tmp_path / "Isaac-GR00T"
    path = root / train.ZERO2_CONFIG
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(zero))
    return root


def write_safetensors_header(path, tensors):
    header = {name: dict(dtype="BF16", shape=list(shape), data_offsets=[0, 0]) for name, shape in tensors.items()}
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)


def fake_checkpoint(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    lm = "backbone.model.language_model.layers"
    tensors = {
        f"{lm}.0.self_attn.q_proj.weight": (8, 4),
        f"{lm}.0.mlp.down_proj.weight": (4, 6),
        f"{lm}.1.self_attn.q_proj.weight": (8, 4),
        f"{lm}.1.input_layernorm.weight": (4,),
        f"{lm}.2.self_attn.q_proj.weight": (8, 4),  # dropped by select_layer 2
        "backbone.model.visual.blocks.0.attn.qkv.weight": (5, 5),
        "action_head.model.proj.weight": (3, 3),
        "action_head.vlln.weight": (7,),
    }
    write_safetensors_header(ckpt / "model-00001-of-00001.safetensors", tensors)
    (ckpt / "config.json").write_text(json.dumps({"select_layer": 2}))
    return ckpt


def test_defaults_are_the_p1_lora_single_gpu_recipe():
    cfg = train.StudentTrainConfig()
    assert (cfg.lora_r, cfg.lora_alpha, cfg.corr_lambda, cfg.max_steps, cfg.learning_rate) == (
        16,
        32.0,
        0.25,
        1200,
        2e-5,
    )
    assert (cfg.alpha_vlm, cfg.alpha_cond, cfg.alpha_dit) == (0.85, 0.55, 0.35)
    assert (cfg.num_gpus, cfg.micro_batch, cfg.grad_accum, cfg.global_batch) == (1, 16, 3, 48)
    assert cfg.offload_optimizer and cfg.load_bf16


def test_precedence_defaults_profile_flags(tmp_path):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps(dict(train.StudentTrainConfig().to_dict(), micro_batch=8, grad_accum=6)))
    _, args, explicit = train.parse_args(
        ["--mode", "train", "--output-dir", "o", "--config", str(profile), "--grad-accum", "3", "--no-load-bf16"]
    )
    cfg = train.resolve_config(args.config, explicit)
    assert (cfg.micro_batch, cfg.grad_accum, cfg.load_bf16, cfg.offload_optimizer) == (8, 3, False, True)
    assert explicit == {"grad_accum": 3, "load_bf16": False}
    with pytest.raises(ValueError, match="grad_accum must be >= 1"):
        train.resolve_config(None, {"grad_accum": 0})
    with pytest.raises(SystemExit):
        train.main(["--mode", "train", "--output-dir", "o", "--corr-lambda", "1.5", "--dry-run"])


def test_batch_plan_and_deepspeed_config(tmp_path):
    root = fake_gr00t_root(tmp_path)
    cfg = train.StudentTrainConfig()
    plan = train.batch_plan(cfg)
    assert plan["formula"] == "16 x 3 x 1 = 48"
    assert (plan["gr00t_global_batch_size"], plan["samples_seen"]) == (16, 1200 * 48)
    ds = train.deepspeed_config(cfg, root)
    assert (ds["train_batch_size"], ds["train_micro_batch_size_per_gpu"], ds["gradient_accumulation_steps"]) == (
        48,
        16,
        3,
    )
    assert ds["bf16"] == {"enabled": True} and ds["fp16"]["enabled"] is False
    assert ds["zero_optimization"]["offload_optimizer"] == {"device": "cpu", "pin_memory": True}
    assert ds["optimizer"]["type"] == "AdamW" and ds["gradient_clipping"] == "auto"
    three = train.resolve_config(None, dict(num_gpus=3, micro_batch=16, grad_accum=1, offload_optimizer=False))
    ds3 = train.deepspeed_config(three, root)
    assert ds3["train_batch_size"] == 48 and "optimizer" not in ds3
    assert "offload_optimizer" not in ds3["zero_optimization"]
    bad = fake_gr00t_root(tmp_path / "bad", dict(ZERO2, zero_optimization={"stage": 3}))
    with pytest.raises(ValueError, match="stage 2"):
        train.deepspeed_config(cfg, bad)


def test_parameter_plan_counts_lora_on_kept_layers(tmp_path):
    ckpt = fake_checkpoint(tmp_path)
    plan = train.parameter_plan(ckpt, lora_r=2)
    assert (plan["lora_layers"], plan["lora_linears"]) == (2, 3)
    assert plan["lora_params"] == 2 * (12 + 12 + 10)
    assert plan["action_head_params"] == 9 + 7
    assert plan["frozen_params"] == 32 + 24 + 32 + 4 + 32 + 25
    assert plan["trainable_params"] == plan["lora_params"] + plan["action_head_params"]
    assert train.parameter_plan(ckpt, lora_r=0)["lora_params"] == 0
    assert train.parameter_plan(tmp_path, lora_r=2)["available"] is False


def test_dry_run_loads_no_model(tmp_path, capsys, monkeypatch):
    import sys

    root = fake_gr00t_root(tmp_path)
    ckpt = fake_checkpoint(tmp_path)
    before = set(sys.modules)
    train.main(
        ["--mode", "train", "--output-dir", str(tmp_path / "out"), "--gr00t-root", str(root), "--dry-run"]
        + ["--base-dataset", "b", "--corr-dataset", "c", "--locoman-set", f"checkpoint={ckpt}"]
    )
    report = json.loads(capsys.readouterr().out)
    assert not {m for m in set(sys.modules) - before if m.split(".")[0] in ("gr00t", "deepspeed", "transformers")}
    assert report["batch"]["global_batch"] == 48
    assert report["deepspeed"]["zero_optimization"]["offload_optimizer"]["device"] == "cpu"
    assert [m["ratio"] for m in report["mixture"]] == [0.75, 0.25]
    assert report["trainable"]["counts"]["lora_params"] == 16 * (12 + 12 + 10)
    assert any("WORLD_SIZE" in note for note in report["single_gpu_patches"])
    assert not (tmp_path / "out").exists()


def test_single_process_environment():
    env = {}
    assert train.single_process_environment(1, env) == 1
    assert (env["WORLD_SIZE"], env["RANK"], env["LOCAL_RANK"]) == ("1", "0", "0") and "MASTER_PORT" in env
    assert train.single_process_environment(3, {"WORLD_SIZE": "3"}) == 3
    with pytest.raises(ValueError, match="does not match"):
        train.single_process_environment(3, {})
    with pytest.raises(ValueError, match="does not match"):
        train.single_process_environment(1, {"WORLD_SIZE": "2"})


def test_supervision_and_weighted_loss():
    out = {"action_mask": torch.ones(4, 3)}
    dims = np.ones((4, 3), np.float32)
    dims[:, 2] = 0
    dims[3] = 0
    train.apply_supervision(out, dict(coevodagger_dim_mask=dims, coevodagger_seg_weight=[2.0, 2.0, 1.0, 0.0]))
    assert out["action_mask"].sum() == 6 and out["segment_weight"][:, 0].tolist() == [2.0, 2.0, 1.0, 0.0]
    out["action_loss"] = out["action_mask"] * torch.tensor([[1.0], [1.0], [4.0], [9.0]])
    loss = train.weighted_loss(out, out["segment_weight"])
    assert loss.item() == pytest.approx((2 * 2 + 2 * 2 + 4 * 2) / (2 * 2 + 2 * 2 + 2), rel=1e-5)


class TinyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        layer = nn.Module()
        layer.q_proj = nn.Linear(4, 4)
        layer.norm = nn.LayerNorm(4)
        lm = nn.Module()
        lm.layers = nn.ModuleList([layer])
        self.model = nn.Module()
        self.model.language_model = lm
        self.model.visual = nn.Linear(4, 4)
        self.lm_head = nn.Linear(4, 4)  # untied: must end up frozen


def fake_mods():
    class Loader:
        def _load_parquet_data(self, episode_index):
            return "frame"

    class Steps:
        @staticmethod
        def extract_step_data(episode_data, step_index, modality_configs, embodiment_tag, allow_padding=False):
            return SimpleNamespace(metadata={})

    class Processor:
        def __call__(self, messages):
            return {"action_mask": torch.ones(3, 70)}  # padded past the 66 LocoMan action dims

    class Head:
        def forward(self, backbone_output, action_input):
            mask = torch.ones(3, 2)
            return {"loss": torch.tensor(0.0), "action_loss": mask * 2, "action_mask": mask}

    class Pipeline:
        def return_model(self):
            model = nn.Module()
            model.backbone = TinyVLM()
            model.action_head = nn.Linear(2, 2)
            return model

    class Trainer:
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            return torch.tensor(1.0), {}

    experiment = SimpleNamespace(
        TrainingArguments=lambda *a, **k: dict(k), _assert_num_gpus_matches_world_size=lambda n: None
    )
    return SimpleNamespace(
        LeRobotEpisodeLoader=Loader,
        steps=Steps,
        Gr00tN1d7Processor=Processor,
        Gr00tN1d7ActionHead=Head,
        Gr00tN1d7Pipeline=Pipeline,
        Gr00tTrainer=Trainer,
        experiment=experiment,
    )


class Frame:
    """The two pandas calls the step hook makes: `.columns` and `[name].to_numpy()`."""

    def __init__(self, data):
        self.data = data
        self.columns = list(data)

    def __getitem__(self, key):
        return SimpleNamespace(to_numpy=lambda: self.data[key])


def test_install_patches_on_doubles(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")  # the world check reads os.environ; restored after the test
    mods = fake_mods()
    cfg = train.StudentTrainConfig(lora_r=2, lora_alpha=4.0)
    adapters = []
    patched = train.install_patches(mods, cfg, {"zero": 2}, training=True, corr_dataset="c", adapter_paths=adapters)
    assert "experiment._assert_num_gpus_matches_world_size" in patched and "experiment.TrainingArguments" in patched
    assert "Gr00tTrainer.compute_loss" not in patched  # no L2 anchor by default
    assert mods.experiment.TrainingArguments(output_dir="o", deepspeed=None) == {
        "output_dir": "o",
        "deepspeed": {"zero": 2},
    }
    mods.experiment._assert_num_gpus_matches_world_size(1)
    with pytest.raises(ValueError, match="differs"):
        mods.experiment._assert_num_gpus_matches_world_size(3)
    model = mods.Gr00tN1d7Pipeline().return_model()
    assert adapters == ["backbone.model.language_model.layers.0.q_proj"]
    trainable = sorted(n for n, p in model.named_parameters() if p.requires_grad)
    assert trainable == [
        "action_head.bias",
        "action_head.weight",
        "backbone.model.language_model.layers.0.q_proj.lora_A",
        "backbone.model.language_model.layers.0.q_proj.lora_B",
    ]
    assert isinstance(model.backbone.model.language_model.layers[0].q_proj, LoRALinear)
    ids = np.array([1, 1, 0, 0])
    episode = Frame({COLUMNS[0]: ids, COLUMNS[1]: np.array([2.0, 2, 1, 1]), COLUMNS[2]: list(np.ones((4, 66)))})
    action = SimpleNamespace(delta_indices=range(3))
    step = mods.steps.extract_step_data(episode, 0, {"action": action}, "tag")
    assert step.metadata["action_valid_mask"].tolist() == [True, True, False]
    assert step.metadata["coevodagger_seg_weight"].tolist() == [2.0, 2.0, 0.0]
    assert mods.steps.extract_step_data(Frame({}), 0, {"action": action}, "tag").metadata == {}
    out = mods.Gr00tN1d7Processor()([{"content": SimpleNamespace(metadata=step.metadata)}])
    assert out["segment_weight"][:, 0].tolist() == [2.0, 2.0, 0.0]
    result = mods.Gr00tN1d7ActionHead().forward(None, {"segment_weight": torch.ones(3, 1)})
    assert result["loss"].item() == pytest.approx(2.0, rel=1e-5)


def test_l2_anchor_patch():
    mods = fake_mods()
    cfg = train.StudentTrainConfig(lora_r=0, l2_anchor_lambda=0.5)
    anchors = []
    patched = train.install_patches(mods, cfg, {}, training=False, anchors=anchors)
    assert "Gr00tTrainer.compute_loss" in patched and "LeRobotEpisodeLoader._load_parquet_data" not in patched
    model = mods.Gr00tN1d7Pipeline().return_model()
    assert len(anchors) == 2  # action head weight and bias; the backbone is frozen
    with torch.no_grad():
        model.action_head.weight.add_(1.0)
    loss = mods.Gr00tTrainer().compute_loss(model, {})
    assert loss.item() == pytest.approx(1.0 + 0.5 * 4, rel=1e-5)


def test_export_weights_merges_by_modality(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    base_dir, tuned_dir, out = tmp_path / "base", tmp_path / "tuned", tmp_path / "out"
    base_dir.mkdir()
    tuned_dir.mkdir()
    for d in (base_dir, tuned_dir):
        (d / "statistics.json").write_text("{}")
    (base_dir / "config.json").write_text("{}")
    w = torch.zeros(4, 3)
    base = {
        "backbone.l.q_proj.weight": w,
        "action_head.vlln.weight": torch.zeros(2),
        "action_head.model.weight": torch.zeros(2),
    }
    safetensors.save_file(base, base_dir / "model.safetensors")
    tuned = {
        "backbone.l.q_proj.lora_A": torch.ones(2, 3),
        "backbone.l.q_proj.lora_B": torch.ones(4, 2),
        "backbone.l.q_proj.base.weight": w,
        "action_head.vlln.weight": torch.ones(2),
        "action_head.model.weight": torch.ones(2),
    }
    safetensors.save_file(tuned, tuned_dir / "model.safetensors")
    train.export_weights(
        base_dir, tuned_dir, out, lora_r=2, lora_alpha=4.0, alpha_vlm=0.85, alpha_cond=0.55, alpha_dit=0.35
    )
    merged = safetensors.load_file(out / "model.safetensors")
    assert torch.allclose(merged["backbone.l.q_proj.weight"], torch.full((4, 3), 0.85 * 2 * 2))
    assert torch.allclose(merged["action_head.vlln.weight"], torch.full((2,), 0.55))
    assert torch.allclose(merged["action_head.model.weight"], torch.full((2,), 0.35))
    assert (out / "config.json").is_file()
    with pytest.raises(ValueError, match="adapters"):
        train.export_weights(
            base_dir, tuned_dir, tmp_path / "o2", lora_r=0, lora_alpha=4.0, alpha_vlm=1, alpha_cond=1, alpha_dit=1
        )


def test_prepare_runtime_sets_the_cache_home_only_for_the_call(tmp_path, monkeypatch):
    import os

    from locomani.locoman import g1

    seen = {}

    def prepare(checkpoint, cosmos):
        seen.update(cache=os.environ.get("XDG_CACHE_HOME"), args=(checkpoint, cosmos))
        return str(tmp_path / "runtime")

    monkeypatch.setenv("XDG_CACHE_HOME", "/original")
    monkeypatch.setattr(g1, "official_module", lambda root, name: SimpleNamespace(prepare=prepare))
    loco = SimpleNamespace(path=lambda name: tmp_path / "official")
    runtime = train.prepare_runtime(loco, "ckpt", "cosmos", tmp_path / "cache")
    assert runtime == tmp_path / "runtime" and seen == dict(cache=str(tmp_path / "cache"), args=("ckpt", "cosmos"))
    assert os.environ["XDG_CACHE_HOME"] == "/original"
