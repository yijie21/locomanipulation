"""Process-local GR00T student training and export. Run with python -m."""
import argparse
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from .build_student_dataset import COLUMNS, build_chunk_supervision_masks
from .lora_and_merge import (LoRALinear, NullSpaceProjector, compute_activation_subspace,
                             inject_vlm_lora, merge_lora_and_modality_wise_state_dicts)


def apply_supervision(out, meta):
    if "action_mask" in out:
        mask = out["action_mask"]
        weights = mask.new_ones((len(mask), 1))
        if "coevodagger_dim_mask" in meta:
            dm = torch.as_tensor(meta["coevodagger_dim_mask"], dtype=mask.dtype)
            mask[:dm.shape[0], :dm.shape[1]] *= dm
        if "coevodagger_seg_weight" in meta:
            w = torch.as_tensor(meta["coevodagger_seg_weight"], dtype=mask.dtype)
            weights[:len(w), 0] = w
        out["segment_weight"] = weights
    return out


def weighted_loss(out, sw):
    return (out["action_loss"] * sw).sum() / ((out["action_mask"] * sw).sum() + 1e-6)


def export_weights(checkpoint, tuned, out, args):
    from safetensors.torch import load_file, save_file

    assert (tuned / "statistics.json").read_bytes() == (checkpoint / "statistics.json").read_bytes()
    state = {k: v for f in tuned.glob("model*.safetensors") for k, v in load_file(f).items()}
    adapters = {k.removesuffix(".lora_A") for k in state if k.endswith(".lora_A")}
    assert bool(adapters) == (args.lora_r > 0)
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
            base, relevant, args.lora_alpha, args.lora_r, args.alpha_vlm, args.alpha_cond, args.alpha_dit)
        save_file(merged, out / path.name, metadata={"format": "pt"})
    assert not adapters, adapters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("train", "prepare_wise", "compute_nsp", "smoke_local_gpu"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-dataset-path")
    p.add_argument("--corr-dataset-path")
    p.add_argument("--corr-lambda", type=float, default=.25)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=float, default=32.)
    p.add_argument("--l2-anchor-lambda", type=float, default=0.)
    p.add_argument("--nsp-basis-path", type=Path)
    p.add_argument("--nsp-samples", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--save-steps", type=int, default=600)
    p.add_argument("--global-batch-size", type=int, default=48)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--num-gpus", type=int, default=3)
    p.add_argument("--tuned-ckpt", type=Path)
    p.add_argument("--out-runtime-file", type=Path)
    p.add_argument("--alpha-vlm", type=float, default=.85)
    p.add_argument("--alpha-cond", type=float, default=.55)
    p.add_argument("--alpha-dit", type=float, default=.35)
    args = p.parse_args()
    from base import CHECKPOINT, COSMOS, prepare_base

    out = args.output_dir
    stats = (CHECKPOINT / "statistics.json").read_bytes()
    if args.mode == "prepare_wise":
        from eval.sync_eval_mujoco_gr00t.checkpoint import prepare
        if not args.tuned_ckpt or not args.out_runtime_file:
            p.error("prepare_wise requires --tuned-ckpt and --out-runtime-file")
        export_weights(CHECKPOINT, args.tuned_ckpt, out, args)
        os.environ["XDG_CACHE_HOME"] = str(out.parent / "runtime_cache")
        runtime = prepare(out, COSMOS)
        assert (runtime / "statistics.json").read_bytes() == stats
        args.out_runtime_file.write_text(str(runtime) + "\n")
        return

    training = args.mode == "train"
    if not args.base_dataset_path or (training and not args.corr_dataset_path):
        p.error("provide a base dataset and, for training, a correction dataset")
    if args.mode == "compute_nsp" and not args.nsp_basis_path:
        p.error("compute_nsp requires --nsp-basis-path")
    import g1_sonic_config
    import pandas as pd
    from gr00t.configs.base_config import get_default_config
    from gr00t.data.dataset import sharded_single_step_dataset as steps
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.experiment.experiment import run
    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline, Gr00tN1d7Processor

    load = LeRobotEpisodeLoader._load_parquet_data
    extract = steps.extract_step_data
    process = Gr00tN1d7Processor.__call__
    forward = Gr00tN1d7ActionHead.forward
    return_model = Gr00tN1d7Pipeline.return_model
    compute_loss = Gr00tTrainer.compute_loss

    # The upstream loader selects only configured joint groups from the raw table.
    def load_episode(self, episode_index):
        df = load(self, episode_index)
        if self.dataset_path.resolve() == Path(args.corr_dataset_path).resolve():
            file = self.data_path_pattern.format(episode_chunk=episode_index // self.chunk_size,
                                                 episode_index=episode_index)
            df[list(COLUMNS)] = pd.read_parquet(self.dataset_path / file, columns=list(COLUMNS))
        return df

    def extract_step(episode_data, step_index, modality_configs, embodiment_tag, allow_padding=False):
        step = extract(episode_data, step_index, modality_configs, embodiment_tag, allow_padding)
        if COLUMNS[0] in episode_data.columns:
            valid, dims, weights = build_chunk_supervision_masks(
                *(episode_data[k].to_numpy() for k in COLUMNS), step_index, modality_configs["action"].delta_indices)
            step.metadata.update(action_valid_mask=valid, coevodagger_dim_mask=dims,
                                 coevodagger_seg_weight=weights)
        return step

    def process_step(self, messages):
        return apply_supervision(process(self, messages), messages[0]["content"].metadata)

    def action_forward(self, backbone_output, action_input):
        result = forward(self, backbone_output, action_input)
        if "segment_weight" in action_input:
            result["loss"] = weighted_loss(result, action_input["segment_weight"])
        return result

    anchors = []
    adapter_paths = []

    def student(self):
        model = return_model(self)
        if args.lora_r > 0:
            adapter_paths.extend(inject_vlm_lora(model, args.lora_r, args.lora_alpha))
        if args.l2_anchor_lambda > 0:
            anchors.extend((v, v.detach().clone()) for v in model.parameters() if v.requires_grad)
        if training and args.nsp_basis_path:
            NullSpaceProjector(torch.load(args.nsp_basis_path, map_location="cpu", weights_only=True)).register(model)
        return model

    def anchored_loss(self, model, inputs, return_outputs=False, **kwargs):
        loss, outputs = compute_loss(self, model, inputs, return_outputs=True, **kwargs)
        penalty = sum((v - ref.to(v)).square().sum() for v, ref in anchors)
        loss = loss + args.l2_anchor_lambda * penalty
        return (loss, outputs) if return_outputs else loss

    if training:
        LeRobotEpisodeLoader._load_parquet_data = load_episode
    steps.extract_step_data = extract_step
    Gr00tN1d7Processor.__call__ = process_step
    Gr00tN1d7ActionHead.forward = action_forward
    Gr00tN1d7Pipeline.return_model = student
    if args.l2_anchor_lambda > 0:
        Gr00tTrainer.compute_loss = anchored_loss

    runtime = prepare_base()
    assert (runtime / "statistics.json").read_bytes() == stats
    lam = args.corr_lambda if training else 0.
    datasets = [(args.base_dataset_path, 1 - lam)]
    if training:
        datasets.append((args.corr_dataset_path, lam))
    config = get_default_config().load_dict({"data": {"download_cache": False, "datasets": [
        dict(dataset_paths=[path], mix_ratio=ratio, embodiment_tag=g1_sonic_config.EMBODIMENT.value)
        for path, ratio in datasets]}})
    config.load_config_path = None
    config.data.ds_weights_alpha = None
    config.data.allow_padding = True
    config.data.override_pretraining_statistics = False
    config.data.shard_size = 512
    config.data.episode_sampling_rate = .20
    config.data.num_shards_per_epoch = 10000
    m = config.model
    m.tune_llm = m.tune_visual = False
    m.tune_projector = m.tune_diffusion_model = True
    m.state_dropout_prob = .2
    m.load_bf16 = m.reproject_vision = False
    m.backbone_trainable_params_fp32 = m.use_relative_action = True
    m.model_name = str(COSMOS)
    t = config.training
    t.experiment_name = None
    t.start_from_checkpoint = str(runtime)
    t.output_dir = str(out)
    t.optim = "adamw_torch"
    t.bf16 = t.tf32 = t.save_only_model = True
    t.fp16 = t.use_ddp = t.use_wandb = t.skip_weight_loading = False
    t.deepspeed_stage = 2
    t.dataloader_num_workers = 0  # Keep all process-local data hooks active.
    t.global_batch_size = args.global_batch_size
    t.gradient_accumulation_steps = 1
    t.learning_rate = args.learning_rate
    t.num_gpus = args.num_gpus
    t.max_steps, t.save_steps = args.max_steps, args.save_steps
    t.save_total_limit = 2
    t.weight_decay, t.warmup_ratio = 1e-5, .05
    if training:
        assert not list(out.glob("checkpoint-*")), out
        run(config)
        if int(os.environ.get("RANK", 0)) == 0:
            for folder in ("processor", f"checkpoint-{args.max_steps}"):
                assert (out / folder / "statistics.json").read_bytes() == stats
        return

    config.validate()
    out.mkdir(parents=True, exist_ok=True)
    pipeline = Gr00tN1d7Pipeline(config, out)
    pipeline.setup()
    model = pipeline.return_model().cuda()
    ds = pipeline.train_dataset.datasets[0]
    collate = pipeline.return_collator()
    if args.mode == "compute_nsp":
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
                module.register_forward_pre_hook(lambda m, x, k=name+".weight": collect(m, x, k))
            if isinstance(module, LoRALinear):
                module.register_forward_pre_hook(lambda m, x, k=name+".lora_A": collect(m, x, k))
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in np.linspace(0, len(ds.episode_loader)-1, args.nsp_samples, dtype=int):
                episode = ds.episode_loader[int(i)]
                model(**collate([ds.get_datapoint(episode, len(episode)//2)]))
        assert cov
        torch.save({k: compute_activation_subspace(v) for k, v in cov.items()}, args.nsp_basis_path)
        return

    model.train()
    visual = model.backbone.model.visual
    assert not any(v.requires_grad for v in visual.parameters())
    from safetensors import safe_open
    keys = set()
    for path in CHECKPOINT.glob("model*.safetensors"):
        with safe_open(path, framework="pt") as shard:
            keys.update(shard.keys())
    assert adapter_paths
    for name in adapter_paths:
        assert name + ".weight" in keys, name
    adapters = [model.get_submodule(name) for name in adapter_paths]
    sample = ds.get_datapoint(ds.episode_loader[0], 0)
    valid, dims, weights = build_chunk_supervision_masks(
        [1]*20 + [0]*20, [2.]*20 + [1.]*20, np.ones((40, 66)), 0, range(40))
    apply_supervision(sample, dict(coevodagger_dim_mask=dims, coevodagger_seg_weight=weights))
    assert not sample["action_mask"][~valid].any()
    batch = collate([sample])
    # B starts at zero, so A receives its first gradient only after a B update.
    optimizer = torch.optim.SGD([layer.lora_B for layer in adapters], lr=args.learning_rate)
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
        worst = 0.
        for layer in adapters:
            layer.float()
            x = torch.randn(4, layer.base.in_features, device="cuda")
            merged = merge_lora_and_modality_wise_state_dicts(
                {"proj.weight": layer.base.weight}, {"proj."+k: v for k, v in layer.state_dict().items()},
                args.lora_alpha, args.lora_r, alpha_vlm=1.)
            diff = (layer(x) - nn.functional.linear(x, merged["proj.weight"], layer.base.bias)).abs().max()
            assert diff < 1e-3, diff
            worst = max(worst, diff.item())
            assert layer.bfloat16()(x.bfloat16()).isfinite().all()
        print("LoRA gradients and merge verified", len(adapters), worst)


if __name__ == "__main__":
    main()
