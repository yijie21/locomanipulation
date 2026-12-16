"""Student fine-tuning with the P1-LoRA recipe and the WiSE export (ported from coevodagger/finetune_coevodagger.py).

Recipe (decision Q6 A): the full base dataset mixed with the correction dataset at lambda 0.25, LoRA r 16 alpha 32
on the language model's q/k/v/o/gate/up/down plus the whole action head, vision and the rest of the VLM frozen,
1200 steps at lr 2e-5, global batch 48; export merges the tuned weights into the base with WiSE 0.85 / 0.55 / 0.35.

Single GPU (decision Q11 A): `--num-gpus 1` (the default) trains under DeepSpeed ZeRO-2 with the optimizer state
offloaded to CPU, in bf16, at `--micro-batch 16 --grad-accum 3` (global batch = micro x GA x GPUs = 48). GR00T is
patched in process, as the legacy file already did for its data hooks; `third_party/` is never edited:
- the world-size check compares against this run's `num_gpus`, and one process gets a one-rank environment;
- DeepSpeed stays on at one GPU (GR00T's `run` drops it when `num_gpus == 1`): `TrainingArguments` is wrapped to
  receive the resolved DeepSpeed config at every GPU count;
- the gradient-accumulation count and `load_bf16` are configuration values (the legacy file hard-coded 1 and False).
  With `load_bf16` only the frozen Qwen3-VL backbone loads in bf16; the trainable LoRA and action-head weights keep
  fp32 master copies in the DeepSpeed optimizer.

The GR00T tree is the configuration value `gr00t_root` (the cluster trained with LocoMan's
`train/repo/Isaac-GR00T`); the checkpoint and the official LocoMan repository come from `LocomanConfig`.

    python -m locomani.locoman.train --mode train --output-dir OUT --cosmos COSMOS \
        --base-dataset BASE --corr-dataset CORR --locoman-set checkpoint=CKPT [--dry-run]
    python -m locomani.locoman.train --mode prepare_wise --output-dir OUT/export --cosmos COSMOS \
        --tuned-ckpt OUT/checkpoint-1200 --out-runtime-file OUT/runtime.txt --locoman-set checkpoint=CKPT

`--dry-run` prints the resolved configuration, DeepSpeed config, batch arithmetic and trainable-parameter plan
(counted from the checkpoint's safetensors headers when the checkpoint is present) and loads no model.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import re
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

from locomani import paths
from locomani.config_base import config_from_dict, config_load, config_to_dict, validate

from .dataset import COLUMNS, build_chunk_supervision_masks
from .lora import (
    LORA_TARGETS,
    LoRALinear,
    NullSpaceProjector,
    compute_activation_subspace,
    inject_vlm_lora,
    merge_lora_and_modality_wise_state_dicts,
)

SCHEMA_VERSION = 1
MODES = ("train", "prepare_wise", "compute_nsp", "smoke_local_gpu")
ZERO2_CONFIG = "gr00t/configs/deepspeed/zero2_config.json"
SONIC_EXAMPLE = "examples/UNITREE_G1_SONIC"
MAX_GRAD_NORM = 1.0  # GR00T's TrainingConfig default; HF fills DeepSpeed's "auto" gradient_clipping from it


@dataclass(frozen=True)
class StudentTrainConfig:
    gr00t_root: str = "third_party/LocoMan/train/repo/Isaac-GR00T"  # the GR00T tree the cluster trained with
    cosmos: str = ""  # the Cosmos-Reason2-2B folder the checkpoint was trained with (required to train)
    base_dataset: str = ""  # LeRobot base dataset (the full locoman_36tasks_base for P1-LoRA)
    corr_dataset: str = ""  # correction dataset from `dataset.py`
    corr_lambda: float = 0.25  # mixture share of the correction dataset
    lora_r: int = 16  # 0 trains the action head only
    lora_alpha: float = 32.0
    l2_anchor_lambda: float = 0.0
    nsp_basis_path: str = ""  # null-space bases from --mode compute_nsp; "" = off
    nsp_samples: int = 32
    max_steps: int = 1200
    save_steps: int = 600
    learning_rate: float = 2e-5
    num_gpus: int = 1
    micro_batch: int = 16  # per GPU, per forward pass
    grad_accum: int = 3
    offload_optimizer: bool = True  # ZeRO-2 optimizer state on CPU (DeepSpeed's CPU AdamW)
    load_bf16: bool = True  # load the frozen VLM in bf16
    alpha_vlm: float = 0.85  # WiSE factor of the LoRA delta
    alpha_cond: float = 0.55  # WiSE factor of vlln, vl_self_attention, state_encoder
    alpha_dit: float = 0.35  # WiSE factor of the rest of the action head

    @property
    def global_batch(self) -> int:
        return self.micro_batch * self.grad_accum * self.num_gpus

    def path(self, name: str) -> Path | None:
        raw = getattr(self, name)
        if not raw:
            return None
        p = Path(raw).expanduser()
        return p if p.is_absolute() else Path(paths.REPO) / p

    def problems(self) -> list[str]:
        out = []
        for name in ("num_gpus", "micro_batch", "grad_accum", "max_steps", "save_steps", "nsp_samples"):
            if getattr(self, name) < 1:
                out.append(f"{name} must be >= 1")
        if self.lora_r < 0:
            out.append("lora_r must be >= 0")
        if not 0 <= self.corr_lambda < 1:
            out.append("corr_lambda must lie in [0, 1)")
        for name in ("alpha_vlm", "alpha_cond", "alpha_dit"):
            if not 0 <= getattr(self, name) <= 1:
                out.append(f"{name} must lie in [0, 1]")
        return out

    def to_dict(self) -> dict:
        return config_to_dict(self, SCHEMA_VERSION)

    @classmethod
    def from_dict(cls, data: dict) -> StudentTrainConfig:
        return config_from_dict(cls, data, SCHEMA_VERSION)


def resolve_config(profile=None, explicit=None) -> StudentTrainConfig:
    """Code defaults, then the profile file, then explicit CLI values (an explicit default still overrides)."""
    cfg = config_load(StudentTrainConfig, profile) if profile else StudentTrainConfig()
    cfg = validate(dataclasses.replace(cfg, **(explicit or {})))
    problems = cfg.problems()
    if problems:
        raise ValueError("StudentTrainConfig: " + "; ".join(problems))
    return cfg


# --- plans: batch, DeepSpeed, trainable parameters (no GR00T import) ------------------------------------------------


def batch_plan(cfg: StudentTrainConfig) -> dict:
    return dict(
        num_gpus=cfg.num_gpus,
        micro_batch=cfg.micro_batch,
        grad_accum=cfg.grad_accum,
        global_batch=cfg.global_batch,
        formula=f"{cfg.micro_batch} x {cfg.grad_accum} x {cfg.num_gpus} = {cfg.global_batch}",
        gr00t_global_batch_size=cfg.micro_batch * cfg.num_gpus,  # GR00T's field is per optimizer micro-step
        per_device_train_batch_size=cfg.micro_batch,
        optimizer_steps=cfg.max_steps,
        samples_seen=cfg.max_steps * cfg.global_batch,
    )


def deepspeed_config(cfg: StudentTrainConfig, gr00t_root) -> dict:
    """GR00T's ZeRO-2 config with this run's batch, bf16 and (optionally) the CPU optimizer offload.

    With offload the optimizer is DeepSpeed's own AdamW (its CPU Adam): ZeRO-Offload refuses a client torch
    optimizer. "auto" values are filled by the HF Trainer from TrainingArguments.
    """
    ds = json.loads((Path(gr00t_root) / ZERO2_CONFIG).read_text())
    ds = copy.deepcopy(ds)
    ds.update(
        train_batch_size=cfg.global_batch,
        train_micro_batch_size_per_gpu=cfg.micro_batch,
        gradient_accumulation_steps=cfg.grad_accum,
    )
    ds["bf16"] = {"enabled": True}
    ds.setdefault("fp16", {})["enabled"] = False
    zero = ds.setdefault("zero_optimization", {})
    if zero.get("stage") != 2:
        raise ValueError(f"{ZERO2_CONFIG}: expected ZeRO stage 2, got {zero.get('stage')}")
    if cfg.offload_optimizer:
        zero["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
        ds["optimizer"] = {
            "type": "AdamW",
            "params": {"lr": "auto", "betas": "auto", "eps": "auto", "weight_decay": "auto"},
        }
    else:
        zero.pop("offload_optimizer", None)
        ds.pop("optimizer", None)
    return ds


def safetensors_shapes(path) -> dict:
    """Tensor name -> (dtype, shape) from a safetensors file's JSON header; no tensor data is read."""
    with open(path, "rb") as f:
        (size,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()}


def parameter_plan(checkpoint, lora_r, targets=LORA_TARGETS) -> dict:
    """Trainable and frozen parameter counts of the recipe, from a checkpoint folder's headers and config.json.

    Trainable: LoRA A and B (r x (in + out)) on every target linear of the language-model layers the model keeps
    (`select_layer`), and the whole action head. Everything else is frozen.
    """
    checkpoint = Path(checkpoint)
    files = sorted(checkpoint.glob("model*.safetensors"))
    if not files:
        return dict(available=False, reason=f"no model*.safetensors under {checkpoint}")
    shapes = {k: v for f in files for k, v in safetensors_shapes(f).items()}
    config = json.loads((checkpoint / "config.json").read_text()) if (checkpoint / "config.json").is_file() else {}
    select_layer = config.get("select_layer")
    layer_re = re.compile(r"\.language_model\.layers\.(\d+)\.")
    lora, lora_layers, adapted = 0, set(), 0
    head, frozen = 0, 0
    for name, (_, shape) in shapes.items():
        count = math.prod(shape)
        if name.startswith("action_head."):
            head += count
            continue
        frozen += count
        match = layer_re.search(name)
        kept = match and (select_layer is None or int(match[1]) < select_layer)
        if lora_r and kept and name.endswith(".weight") and name[: -len(".weight")].endswith(targets):
            out_features, in_features = shape
            lora += lora_r * (in_features + out_features)
            lora_layers.add(int(match[1]))
            adapted += 1
    trainable = lora + head
    total = trainable + frozen
    return dict(
        available=True,
        checkpoint=str(checkpoint),
        select_layer=select_layer,
        lora_layers=len(lora_layers),
        lora_linears=adapted,
        lora_params=lora,
        action_head_params=head,
        trainable_params=trainable,
        frozen_params=frozen,
        total_params=total,
        # Rough, activations excluded: fp32 master + AdamW m and v per trainable parameter; bf16 weights and grads.
        optimizer_state_gib=round(12 * trainable / 2**30, 2),
        gpu_weights_and_grads_gib=round((2 * total + 2 * trainable) / 2**30, 2),
    )


def dry_run_report(mode, cfg, loco, output_dir) -> dict:
    gr00t_root = cfg.path("gr00t_root")
    checkpoint = loco.path("checkpoint")
    lam = cfg.corr_lambda if mode == "train" else 0.0
    mixture = [dict(dataset=str(cfg.path("base_dataset") or ""), ratio=1 - lam)]
    if mode == "train":
        mixture.append(dict(dataset=str(cfg.path("corr_dataset") or ""), ratio=lam))
    if checkpoint is None:
        plan = dict(available=False, reason="LocomanConfig.checkpoint is not configured")
    else:
        plan = parameter_plan(checkpoint, cfg.lora_r)
    return dict(
        mode=mode,
        output_dir=str(output_dir),
        config=cfg.to_dict(),
        gr00t_root=str(gr00t_root),
        checkpoint=str(checkpoint) if checkpoint else "",
        official_root=str(loco.path("official_root")),
        batch=batch_plan(cfg),
        mixture=mixture,
        deepspeed=deepspeed_config(cfg, gr00t_root),
        deepspeed_auto_filled_by_hf=dict(
            gradient_clipping=MAX_GRAD_NORM, lr=cfg.learning_rate, weight_decay=1e-5, warmup_ratio=0.05
        ),
        single_gpu_patches=single_gpu_patch_notes(cfg),
        trainable=dict(
            lora=f"r={cfg.lora_r} alpha={cfg.lora_alpha} on {', '.join(LORA_TARGETS)}" if cfg.lora_r else "off",
            action_head="all (projectors, DiT, vlln, vl_self_attention)",
            frozen="vision tower, language model base weights, the rest of the VLM",
            counts=plan,
        ),
        wise=dict(alpha_vlm=cfg.alpha_vlm, alpha_cond=cfg.alpha_cond, alpha_dit=cfg.alpha_dit),
    )


def single_gpu_patch_notes(cfg) -> list[str]:
    return [
        f"num_gpus={cfg.num_gpus} (legacy default 3)",
        f"gradient_accumulation_steps={cfg.grad_accum} (legacy hard-coded 1)",
        "experiment._assert_num_gpus_matches_world_size -> compares WORLD_SIZE with this run's num_gpus; "
        "one process gets WORLD_SIZE=1 RANK=0 LOCAL_RANK=0",
        "experiment.TrainingArguments wrapped: deepspeed=<resolved config> at every GPU count "
        "(GR00T's run passes None when num_gpus == 1)",
        f"model.load_bf16={cfg.load_bf16} (legacy False)",
    ]


# --- loss hooks (pure torch) ----------------------------------------------------------------------------------------


def apply_supervision(out, meta):
    """Fold the chunk's dimension mask into `action_mask` and attach per-step segment weights."""
    if "action_mask" in out:
        mask = out["action_mask"]
        weights = mask.new_ones((len(mask), 1))
        if "coevodagger_dim_mask" in meta:
            dm = torch.as_tensor(meta["coevodagger_dim_mask"], dtype=mask.dtype)
            mask[: dm.shape[0], : dm.shape[1]] *= dm
        if "coevodagger_seg_weight" in meta:
            w = torch.as_tensor(meta["coevodagger_seg_weight"], dtype=mask.dtype)
            weights[: len(w), 0] = w
        out["segment_weight"] = weights
    return out


def weighted_loss(out, sw):
    return (out["action_loss"] * sw).sum() / ((out["action_mask"] * sw).sum() + 1e-6)


def freeze_backbone_except_lora(model):
    """Freeze every backbone parameter except LoRA A/B (guards an untied lm_head staying trainable)."""
    model.backbone.requires_grad_(False)
    for module in model.backbone.modules():
        if isinstance(module, LoRALinear):
            module.lora_A.requires_grad_(True)
            module.lora_B.requires_grad_(True)


# --- export ---------------------------------------------------------------------------------------------------------


def export_weights(checkpoint, tuned, out, *, lora_r, lora_alpha, alpha_vlm, alpha_cond, alpha_dit):
    """Write the WiSE-merged checkpoint to `out`, keeping the base checkpoint's shard layout and metadata files."""
    from safetensors.torch import load_file, save_file

    checkpoint, tuned, out = Path(checkpoint), Path(tuned), Path(out)
    if (tuned / "statistics.json").read_bytes() != (checkpoint / "statistics.json").read_bytes():
        raise ValueError("tuned checkpoint statistics differ from the base checkpoint")
    state = {k: v for f in tuned.glob("model*.safetensors") for k, v in load_file(f).items()}
    adapters = {k.removesuffix(".lora_A") for k in state if k.endswith(".lora_A")}
    if bool(adapters) != (lora_r > 0):
        raise ValueError(f"lora_r={lora_r} but the tuned checkpoint has {len(adapters)} adapters")
    shutil.copytree(checkpoint, out, ignore=shutil.ignore_patterns("*.safetensors", "SHA256SUMS"))
    for path in checkpoint.glob("model*.safetensors"):
        base = load_file(path)
        # Adapter tensors can span tuned shards. Export by the original weight map.
        relevant = {k: state[k] for k in base if k.startswith("action_head.")}
        here = {prefix for prefix in adapters if prefix + ".weight" in base}
        for prefix in here:
            for suffix in (".lora_A", ".lora_B", ".base.weight"):
                relevant[prefix + suffix] = state[prefix + suffix]
        adapters -= here
        merged = merge_lora_and_modality_wise_state_dicts(
            base, relevant, lora_alpha, lora_r, alpha_vlm, alpha_cond, alpha_dit
        )
        save_file(merged, out / path.name, metadata={"format": "pt"})
    if adapters:
        raise ValueError(f"adapters without a base weight: {sorted(adapters)}")


# --- GR00T integration ------------------------------------------------------------------------------------------------


def import_gr00t(gr00t_root):
    """The GR00T modules the patches touch, imported from `gr00t_root` (never the repo's vendored src/gr00t)."""
    root = Path(gr00t_root).resolve()
    if not (root / "gr00t" / "__init__.py").is_file():
        raise FileNotFoundError(f"no gr00t package under {root}")
    loaded = sys.modules.get("gr00t")
    if loaded is not None and root not in Path(loaded.__file__).resolve().parents:
        raise RuntimeError(f"gr00t is already imported from {loaded.__file__}, not {root}")
    for entry in (str(root / SONIC_EXAMPLE), str(root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import g1_sonic_config

    from gr00t.configs.base_config import get_default_config
    from gr00t.data.dataset import sharded_single_step_dataset as steps
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.experiment import experiment
    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline, Gr00tN1d7Processor

    return SimpleNamespace(
        g1_sonic_config=g1_sonic_config,
        get_default_config=get_default_config,
        steps=steps,
        LeRobotEpisodeLoader=LeRobotEpisodeLoader,
        experiment=experiment,
        Gr00tTrainer=Gr00tTrainer,
        Gr00tN1d7ActionHead=Gr00tN1d7ActionHead,
        Gr00tN1d7Pipeline=Gr00tN1d7Pipeline,
        Gr00tN1d7Processor=Gr00tN1d7Processor,
    )


def single_process_environment(num_gpus, environ=os.environ) -> int:
    """Give one process a one-rank distributed environment; returns the world size the launcher set."""
    if "WORLD_SIZE" not in environ and num_gpus == 1:
        for key, value in (("WORLD_SIZE", "1"), ("RANK", "0"), ("LOCAL_RANK", "0"), ("MASTER_ADDR", "127.0.0.1")):
            environ.setdefault(key, value)
        environ.setdefault("MASTER_PORT", "29511")
    world = int(environ.get("WORLD_SIZE", 1))
    if world != num_gpus:
        raise ValueError(
            f"--num-gpus {num_gpus} does not match the launcher's WORLD_SIZE={world}; "
            f"launch {num_gpus} processes (torchrun --nproc_per_node {num_gpus}) or pass --num-gpus {world}"
        )
    return world


def install_patches(mods, cfg, ds_config, *, training, corr_dataset=None, adapter_paths=None, anchors=None):
    """Monkey-patch the GR00T modules in `mods` for this run; returns the patched attribute names.

    Data hooks carry the correction columns into each step's supervision masks; the model hook injects LoRA,
    freezes the backbone except LoRA, and registers the L2 anchor and null-space projection when asked; the
    world-size check and `TrainingArguments` follow this run's GPU count and DeepSpeed config.
    """
    adapter_paths = [] if adapter_paths is None else adapter_paths
    anchors = [] if anchors is None else anchors
    load = mods.LeRobotEpisodeLoader._load_parquet_data
    extract = mods.steps.extract_step_data
    process = mods.Gr00tN1d7Processor.__call__
    forward = mods.Gr00tN1d7ActionHead.forward
    return_model = mods.Gr00tN1d7Pipeline.return_model
    compute_loss = mods.Gr00tTrainer.compute_loss
    training_arguments = mods.experiment.TrainingArguments
    patched = []

    def load_episode(self, episode_index):
        import pandas as pd

        df = load(self, episode_index)
        if Path(self.dataset_path).resolve() == Path(corr_dataset).resolve():
            file = self.data_path_pattern.format(
                episode_chunk=episode_index // self.chunk_size, episode_index=episode_index
            )
            df[list(COLUMNS)] = pd.read_parquet(Path(self.dataset_path) / file, columns=list(COLUMNS))
        return df

    def extract_step(episode_data, step_index, modality_configs, embodiment_tag, allow_padding=False):
        step = extract(episode_data, step_index, modality_configs, embodiment_tag, allow_padding)
        if COLUMNS[0] in episode_data.columns:
            valid, dims, weights = build_chunk_supervision_masks(
                *(episode_data[k].to_numpy() for k in COLUMNS), step_index, modality_configs["action"].delta_indices
            )
            step.metadata.update(action_valid_mask=valid, coevodagger_dim_mask=dims, coevodagger_seg_weight=weights)
        return step

    def process_step(self, messages):
        return apply_supervision(process(self, messages), messages[0]["content"].metadata)

    def action_forward(self, backbone_output, action_input):
        result = forward(self, backbone_output, action_input)
        if "segment_weight" in action_input:
            result["loss"] = weighted_loss(result, action_input["segment_weight"])
        return result

    def student(self):
        model = return_model(self)
        if cfg.lora_r > 0:
            adapter_paths.extend(inject_vlm_lora(model, cfg.lora_r, cfg.lora_alpha))
        freeze_backbone_except_lora(model)
        if cfg.l2_anchor_lambda > 0:
            anchors.extend((v, v.detach().clone()) for v in model.parameters() if v.requires_grad)
        if training and cfg.nsp_basis_path:
            bases = torch.load(cfg.path("nsp_basis_path"), map_location="cpu", weights_only=True)
            NullSpaceProjector(bases).register(model)
        return model

    def anchored_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = compute_loss(self, model, inputs, return_outputs=True, **kwargs)
        penalty = sum((v - ref.to(v)).square().sum() for v, ref in anchors)
        loss = loss + cfg.l2_anchor_lambda * penalty
        return (loss, outputs) if return_outputs else loss

    def world_check(num_gpus):
        single_process_environment(cfg.num_gpus)
        if num_gpus != cfg.num_gpus:
            raise ValueError(f"GR00T config num_gpus={num_gpus} differs from --num-gpus {cfg.num_gpus}")

    def make_training_arguments(*args, **kwargs):
        kwargs["deepspeed"] = ds_config
        return training_arguments(*args, **kwargs)

    if training:
        mods.LeRobotEpisodeLoader._load_parquet_data = load_episode
        patched.append("LeRobotEpisodeLoader._load_parquet_data")
    mods.steps.extract_step_data = extract_step
    mods.Gr00tN1d7Processor.__call__ = process_step
    mods.Gr00tN1d7ActionHead.forward = action_forward
    mods.Gr00tN1d7Pipeline.return_model = student
    patched += ["extract_step_data", "Gr00tN1d7Processor.__call__", "Gr00tN1d7ActionHead.forward", "return_model"]
    if cfg.l2_anchor_lambda > 0:
        mods.Gr00tTrainer.compute_loss = anchored_loss
        patched.append("Gr00tTrainer.compute_loss")
    mods.experiment._assert_num_gpus_matches_world_size = world_check
    mods.experiment.TrainingArguments = make_training_arguments
    patched += ["experiment._assert_num_gpus_matches_world_size", "experiment.TrainingArguments"]
    return patched


def prepare_runtime(loco, checkpoint, cosmos, cache_dir):
    """The official offline runtime view of `checkpoint` with its VLM pointed at `cosmos` (cached under cache_dir)."""
    from .g1 import official_module

    checkpoint_module = official_module(loco.path("official_root"), "sync_eval_mujoco_gr00t.checkpoint")
    # The official prepare caches its runtime view under $XDG_CACHE_HOME; set only for the call (as the cluster did).
    with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": str(cache_dir)}):
        return Path(checkpoint_module.prepare(checkpoint, cosmos))


def build_gr00t_config(mods, cfg, runtime, output_dir, training):
    lam = cfg.corr_lambda if training else 0.0
    datasets = [(str(cfg.path("base_dataset")), 1 - lam)]
    if training:
        datasets.append((str(cfg.path("corr_dataset")), lam))
    config = mods.get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    dict(dataset_paths=[path], mix_ratio=ratio, embodiment_tag=mods.g1_sonic_config.EMBODIMENT.value)
                    for path, ratio in datasets
                ],
            }
        }
    )
    config.load_config_path = None
    config.data.ds_weights_alpha = None
    config.data.allow_padding = True
    config.data.override_pretraining_statistics = False
    config.data.shard_size = 512
    config.data.episode_sampling_rate = 0.20
    config.data.num_shards_per_epoch = 10000
    m = config.model
    m.tune_llm = m.tune_visual = False
    m.tune_projector = m.tune_diffusion_model = True
    m.state_dropout_prob = 0.2
    m.reproject_vision = False
    m.load_bf16 = cfg.load_bf16
    m.backbone_trainable_params_fp32 = m.use_relative_action = True
    m.model_name = str(cfg.path("cosmos"))
    t = config.training
    t.experiment_name = None
    t.start_from_checkpoint = str(runtime)
    t.output_dir = str(output_dir)
    t.optim = "adamw_torch"  # ignored by HF when the DeepSpeed config names its own optimizer (offload)
    t.bf16 = t.tf32 = t.save_only_model = True
    t.fp16 = t.use_ddp = t.use_wandb = t.skip_weight_loading = False
    t.deepspeed_stage = 2
    t.dataloader_num_workers = 0  # Keep all process-local data hooks active.
    t.global_batch_size = cfg.micro_batch * cfg.num_gpus  # GR00T's value is pre-accumulation
    t.gradient_accumulation_steps = cfg.grad_accum
    t.learning_rate = cfg.learning_rate
    t.num_gpus = cfg.num_gpus
    t.max_grad_norm = MAX_GRAD_NORM
    t.max_steps, t.save_steps = cfg.max_steps, cfg.save_steps
    t.save_total_limit = 2
    t.weight_decay, t.warmup_ratio = 1e-5, 0.05
    return config


def run_prepare_wise(cfg, loco, output_dir, tuned_ckpt, out_runtime_file):
    checkpoint, cosmos = loco.path("checkpoint"), cfg.path("cosmos")
    export_weights(
        checkpoint,
        tuned_ckpt,
        output_dir,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        alpha_vlm=cfg.alpha_vlm,
        alpha_cond=cfg.alpha_cond,
        alpha_dit=cfg.alpha_dit,
    )
    runtime = prepare_runtime(loco, output_dir, cosmos, Path(output_dir).parent / "runtime_cache")
    if (runtime / "statistics.json").read_bytes() != (checkpoint / "statistics.json").read_bytes():
        raise RuntimeError("exported runtime statistics differ from the base checkpoint")
    Path(out_runtime_file).write_text(str(runtime) + "\n")
    return runtime


def run_gr00t(mode, cfg, loco, output_dir):
    """train, compute_nsp or smoke_local_gpu; GPU work, never run by the unit tests."""
    training = mode == "train"
    checkpoint = loco.path("checkpoint")
    stats = (checkpoint / "statistics.json").read_bytes()
    output_dir = Path(output_dir)
    single_process_environment(cfg.num_gpus)
    mods = import_gr00t(cfg.path("gr00t_root"))
    ds_config = deepspeed_config(cfg, cfg.path("gr00t_root"))
    adapter_paths, anchors = [], []
    install_patches(
        mods,
        cfg,
        ds_config,
        training=training,
        corr_dataset=cfg.path("corr_dataset"),
        adapter_paths=adapter_paths,
        anchors=anchors,
    )
    runtime = prepare_runtime(loco, checkpoint, cfg.path("cosmos"), output_dir.parent / "runtime_cache")
    if (runtime / "statistics.json").read_bytes() != stats:
        raise RuntimeError("runtime statistics differ from the checkpoint")
    config = build_gr00t_config(mods, cfg, runtime, output_dir, training)
    if training:
        if list(output_dir.glob("checkpoint-*")):
            raise FileExistsError(f"{output_dir} already holds checkpoints")
        mods.experiment.run(config)
        if int(os.environ.get("RANK", 0)) == 0:
            for folder in ("processor", f"checkpoint-{cfg.max_steps}"):
                if (output_dir / folder / "statistics.json").read_bytes() != stats:
                    raise RuntimeError(f"{folder}/statistics.json differs from the checkpoint")
        return

    config.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = mods.Gr00tN1d7Pipeline(config, output_dir)
    pipeline.setup()
    model = pipeline.return_model().cuda()
    ds = pipeline.train_dataset.datasets[0]
    collate = pipeline.return_collator()
    if mode == "compute_nsp":
        _compute_nsp(model, ds, collate, cfg)
    else:
        _smoke_local_gpu(model, ds, collate, cfg, checkpoint, adapter_paths)


def _compute_nsp(model, ds, collate, cfg):
    cov = {}

    def collect(module, inputs, name):
        x = inputs[0].detach().flatten(0, -2).float()
        gram = (x.T @ x).cpu()
        if name in cov:
            cov[name] += gram
        else:
            cov[name] = gram

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.weight.requires_grad:
            module.register_forward_pre_hook(lambda m, x, k=name + ".weight": collect(m, x, k))
        if isinstance(module, LoRALinear):
            module.register_forward_pre_hook(lambda m, x, k=name + ".lora_A": collect(m, x, k))
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in np.linspace(0, len(ds.episode_loader) - 1, cfg.nsp_samples, dtype=int):
            episode = ds.episode_loader[int(i)]
            model(**collate([ds.get_datapoint(episode, len(episode) // 2)]))
    if not cov:
        raise RuntimeError("no trainable linear saw an input")
    torch.save({k: compute_activation_subspace(v) for k, v in cov.items()}, cfg.path("nsp_basis_path"))


def _smoke_local_gpu(model, ds, collate, cfg, checkpoint, adapter_paths):
    from safetensors import safe_open

    model.train()
    visual = model.backbone.model.visual
    assert not any(v.requires_grad for v in visual.parameters())
    keys = set()
    for path in Path(checkpoint).glob("model*.safetensors"):
        with safe_open(path, framework="pt") as shard:
            keys.update(shard.keys())
    assert adapter_paths
    for name in adapter_paths:
        assert name + ".weight" in keys, name
    adapters = [model.get_submodule(name) for name in adapter_paths]
    sample = ds.get_datapoint(ds.episode_loader[0], 0)
    valid, dims, weights = build_chunk_supervision_masks(
        [1] * 20 + [0] * 20, [2.0] * 20 + [1.0] * 20, np.ones((40, 66)), 0, range(40)
    )
    apply_supervision(sample, dict(coevodagger_dim_mask=dims, coevodagger_seg_weight=weights))
    assert not sample["action_mask"][~valid].any()
    batch = collate([sample])
    # B starts at zero, so A receives its first gradient only after a B update.
    optimizer = torch.optim.SGD([layer.lora_B for layer in adapters], lr=cfg.learning_rate)
    for step in range(2):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(**batch)
        result["loss"].backward()
        assert all(v.grad is None for v in visual.parameters())
        assert any(v.grad is not None and v.grad.abs().max() > 0 for v in model.action_head.parameters())
        assert any(layer.lora_B.grad.abs().max() > 0 for layer in adapters)
        if step == 0:
            optimizer.step()
    assert any(layer.lora_A.grad.abs().max() > 0 for layer in adapters)
    with torch.no_grad():
        torch.backends.cuda.matmul.allow_tf32 = False
        worst = 0.0
        for layer in adapters:
            layer.float()
            x = torch.randn(4, layer.base.in_features, device="cuda")
            merged = merge_lora_and_modality_wise_state_dicts(
                {"proj.weight": layer.base.weight},
                {"proj." + k: v for k, v in layer.state_dict().items()},
                cfg.lora_alpha,
                cfg.lora_r,
                alpha_vlm=1.0,
            )
            diff = (layer(x) - nn.functional.linear(x, merged["proj.weight"], layer.base.bias)).abs().max()
            assert diff < 1e-3, diff
            worst = max(worst, diff.item())
            assert layer.bfloat16()(x.bfloat16()).isfinite().all()
        print("LoRA gradients and merge verified", len(adapters), worst)


# --- entry ----------------------------------------------------------------------------------------------------------

_FLAGS = {
    "gr00t_root": str,
    "cosmos": str,
    "base_dataset": str,
    "corr_dataset": str,
    "corr_lambda": float,
    "lora_r": int,
    "lora_alpha": float,
    "l2_anchor_lambda": float,
    "nsp_basis_path": str,
    "nsp_samples": int,
    "max_steps": int,
    "save_steps": int,
    "learning_rate": float,
    "num_gpus": int,
    "micro_batch": int,
    "grad_accum": int,
    "alpha_vlm": float,
    "alpha_cond": float,
    "alpha_dit": float,
}
_SWITCHES = ("offload_optimizer", "load_bf16")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, help="StudentTrainConfig JSON profile (code defaults < profile < flags)")
    p.add_argument("--locoman-config", type=Path, help="LocomanConfig JSON (checkpoint, official_root)")
    p.add_argument("--locoman-set", action="append", default=[], metavar="KEY=VALUE", help="LocomanConfig override")
    p.add_argument("--tuned-ckpt", type=Path, help="prepare_wise: the trained checkpoint-<steps> folder")
    p.add_argument("--out-runtime-file", type=Path, help="prepare_wise: file that receives the runtime path")
    p.add_argument("--dry-run", action="store_true", help="print the resolved plan and load no model")
    for name, kind in _FLAGS.items():
        p.add_argument("--" + name.replace("_", "-"), dest=name, type=kind, default=argparse.SUPPRESS)
    for name in _SWITCHES:
        p.add_argument(
            "--" + name.replace("_", "-"), dest=name, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS
        )
    args = p.parse_args(argv)
    explicit = {name: getattr(args, name) for name in (*_FLAGS, *_SWITCHES) if hasattr(args, name)}
    return p, args, explicit


def main(argv=None):
    p, args, explicit = parse_args(argv)
    try:
        cfg = resolve_config(args.config, explicit)
    except ValueError as exc:
        p.error(str(exc))
    from .config import LocomanConfig

    loco = LocomanConfig.load(args.locoman_config) if args.locoman_config else LocomanConfig()
    loco = loco.with_overrides(args.locoman_set)
    if args.dry_run:
        print(json.dumps(dry_run_report(args.mode, cfg, loco, args.output_dir), indent=1))
        return
    if loco.path("checkpoint") is None or not loco.path("checkpoint").is_dir():
        p.error("LocomanConfig.checkpoint must name the base checkpoint folder (--locoman-set checkpoint=...)")
    if not cfg.cosmos:
        p.error("--cosmos is required")
    if args.mode == "prepare_wise":
        if not args.tuned_ckpt or not args.out_runtime_file:
            p.error("prepare_wise requires --tuned-ckpt and --out-runtime-file")
        print(run_prepare_wise(cfg, loco, args.output_dir, args.tuned_ckpt, args.out_runtime_file))
        return
    if not cfg.base_dataset or (args.mode == "train" and not cfg.corr_dataset):
        p.error("provide --base-dataset and, for training, --corr-dataset")
    if args.mode == "compute_nsp" and not cfg.nsp_basis_path:
        p.error("compute_nsp requires --nsp-basis-path")
    run_gr00t(args.mode, cfg, loco, args.output_dir)


if __name__ == "__main__":
    main()
