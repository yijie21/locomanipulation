"""Run under torchrun in the same upstream GR00T environment as coevodagger."""
import argparse
from functools import partialmethod
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from .features import ABLATION_MODES, ACTIONS, OBS, build_suffix_features, extract_causal_feedback_from_df
from .harvest_paired import AUX
from .model import (EF_KEYS, ExecutionFeedbackAdapter, attach_execution_feedback_adapter,
                    load_ef_adapter, save_ef_adapter)


def _synth_base_suffix(df, t, stale_prob=0.20, noise_std=0.035):
    """Build Training-Time RTC continuation & stale-override suffixes for base demos."""
    n = len(df)
    u = float(np.random.random())
    if u < 0.30 or t < 10:
        return build_suffix_features(None, 0)
    suffix = np.zeros((40, 66), np.float32)
    mask = np.zeros(40, np.float32)
    if u >= 1.0 - 0.70 * stale_prob and t >= 20:
        # Stale / phase-lagged plan negative: forces cross-check with vision & velocity.
        lag = int(np.random.randint(15, min(41, t + 1)))
        start = t - lag
        end = min(start + 30, n)
        rem = end - start
        raw = np.column_stack([np.stack(df[k].iloc[start:end].values) for k in ACTIONS]).astype(np.float32)
        age = 10
    else:
        ages = [a for a in (10, 20, 30) if a <= t]
        weights = np.array([0.60, 0.25, 0.15][:len(ages)], dtype=np.float64)
        age = int(np.random.choice(ages, p=weights / weights.sum()))
        end = min(t + (40 - age), n)
        rem = end - t
        raw = np.column_stack([np.stack(df[k].iloc[t:end].values) for k in ACTIONS]).astype(np.float32)
    if noise_std > 0:
        raw[:, :64] += np.random.normal(0.0, noise_std, size=(rem, 64)).astype(np.float32)
        raw[:, 64:] = np.clip(raw[:, 64:] + np.random.normal(0.0, 0.02, size=(rem, 2)), 0.0, 1.0).astype(np.float32)
    suffix[:rem] = raw
    mask[:rem] = 1.0
    return suffix, mask, age / 40.0


def training_features(df, t, synth_base_suffix=False, stale_prob=0.20):
    feedback = extract_causal_feedback_from_df(df, t)
    if "commit_suffix_66" in df:
        suffix, mask, age, label, valid, weight = (df[k].iat[t] for k in AUX[1:])
        suffix = np.stack(suffix)
    elif synth_base_suffix:
        suffix, mask, age = _synth_base_suffix(df, t, stale_prob=stale_prob)
        label, valid, weight = 0., 0., 1.
    else:
        suffix, mask, age = build_suffix_features(None, 0)
        label, valid, weight = 0., 0., 1.
    aw = df["commit_anchor_weight"].iat[t] if "commit_anchor_weight" in df else 0.
    return dict(**feedback, suffix_66=suffix, suffix_mask=mask, age_norm=np.float32(age), anchor_weight=np.float32(aw),
                delta_label=np.float32(label), has_delta_label=np.float32(valid), sample_weight=np.float32(weight))


def get_datapoint(self, episode_data, step_index, *, datapoint, args, harvest_dirs, extra_harvest):
    path = self.episode_loader.dataset_path.resolve()
    if (path == extra_harvest and args.anchor_oversample_prob > 0 and "commit_anchor_weight" in episode_data
            and np.random.random() < args.anchor_oversample_prob):
        anchors = np.flatnonzero(episode_data["commit_anchor_weight"].to_numpy() > 0)
        if len(anchors):
            step_index = int(np.random.choice(anchors))
    sample = datapoint(self, episode_data, step_index)
    sample.update(training_features(episode_data, step_index, stale_prob=args.synth_stale_prob,
                                    synth_base_suffix=args.synth_base_suffix and path not in harvest_dirs))
    return sample


def combined_loss(output, batch, mu, anchor_lambda=0.0):
    weights = batch["sample_weight"].float()[:, None, None]
    valid = batch["has_delta_label"].float()
    huber = F.huber_loss(output["pred_delta_adv"].float(), batch["delta_label"].float(), reduction="none")
    sums = [(output["action_loss"] * weights).sum(), (output["action_mask"] * weights).sum(),
            (huber * valid).sum(), valid.sum()]
    if anchor_lambda:
        aw = batch["anchor_weight"].float()[:, None, None]
        sums.extend(((output["action_loss"][:, :10] * aw).sum(), (output["action_mask"][:, :10] * aw).sum()))
    sums = torch.stack(sums)
    if torch.distributed.is_initialized():
        from torch.distributed.nn.functional import all_reduce
        sums = all_reduce(sums)  # Normalize over the global batch, including ranks without labels.
    flow, mask, adv, count = sums[:4].unbind()
    loss = flow / (mask + 1e-6) + mu * adv / (count + 1e-6)
    if anchor_lambda:
        loss = loss + anchor_lambda * sums[4] / (sums[5] + 1e-6)
    return loss


def export_wise(checkpoint, tuned, out, args):
    from safetensors.torch import load_file, save_file
    from coevodagger.finetune_coevodagger import export_weights
    export_weights(checkpoint, tuned, out, args)
    shutil.copyfile(tuned / "ef_adapter_config.json", out / "ef_adapter_config.json")
    alpha_ad = getattr(args, "alpha_adapter", 1.0)
    if alpha_ad == 1.0:
        shutil.copyfile(tuned / "ef_adapter.safetensors", out / "ef_adapter.safetensors")
    else:
        sd = load_file(tuned / "ef_adapter.safetensors")
        for k in ("vel_mlp.3.weight", "vel_mlp.3.bias", "hist_proj.1.weight", "hist_proj.1.bias",
                  "suffix_mlp.3.weight", "suffix_mlp.3.bias"):
            if k in sd:
                sd[k] = (sd[k].float() * float(alpha_ad)).to(sd[k].dtype)
        save_file(sd, out / "ef_adapter.safetensors")
    assert (out / "statistics.json").read_bytes() == (checkpoint / "statistics.json").read_bytes()


def smoke(pipeline, out):
    model = pipeline.return_model().cuda()
    head = model.action_head
    adapter = head.ef_adapter
    ds = pipeline.train_dataset.datasets[-1]
    episode = ds.episode_loader[0]
    batch = pipeline.return_collator()([ds.get_datapoint(episode, t) for t in (10, 20)])["inputs"]
    baseline = {k: v for k, v in batch.items() if k not in EF_KEYS}
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.manual_seed(17)
        before = model(inputs=baseline)
        torch.manual_seed(17)
        after = model(inputs=batch)
        for key in ("state_features", "action_loss"):
            assert torch.equal(before[key], after[key]), key

    model.train()
    head.state_dropout_prob = 0.
    adapter.eval()  # No random branch dropout on a two-sample smoke batch.
    opt = torch.optim.SGD(head.parameters(), lr=1e-3)
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(inputs=batch)["loss"]
        loss.backward()
        assert loss.isfinite()
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in adapter.parameters())
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in head.model.parameters())
        opt.step()
    with torch.no_grad():
        args = [torch.zeros(2, 1, adapter.embed_dim, device="cuda"), *(batch[k].cuda() for k in EF_KEYS)]
        adapter.ablation_mode = "full"
        aligned = adapter(*args)
        adapter.ablation_mode = "shuffled_hist"
        assert not torch.equal(aligned[0], adapter(*args)[0])
        adapter.ablation_mode = "full"
        save_ef_adapter(adapter, out)
        loaded = load_ef_adapter(out, "cuda")
        assert all(torch.equal(x, y) for x, y in zip(aligned, loaded(*args)))
    print("Zero-init identity, BF16 gradients, shuffled history and adapter reload passed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("train", "export_wise", "smoke_local_gpu"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--base-dataset-path")
    p.add_argument("--harvest-dataset-path")
    p.add_argument("--extra-harvest-dataset-path")
    p.add_argument("--extra-harvest-lambda", type=float, default=0.)
    p.add_argument("--anchor-loss-weight", type=float, default=0.)
    p.add_argument("--anchor-oversample-prob", type=float, default=0.)
    p.add_argument("--ablation-mode", choices=ABLATION_MODES, default="full")
    p.add_argument("--harvest-lambda", type=float, default=.30)
    p.add_argument("--adv-loss-weight", type=float, default=.20)
    p.add_argument("--freeze-vlm", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--lora-r", type=int)
    p.add_argument("--lora-alpha", type=float, default=32.)
    p.add_argument("--max-steps", type=int, default=1200)
    p.add_argument("--save-steps", type=int, default=600)
    p.add_argument("--global-batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--adapter-lr", type=float, default=1e-4)
    p.add_argument("--suffix-scale", type=float, default=20.0)
    p.add_argument("--p-drop-suffix", type=float, default=0.15)
    p.add_argument("--use-track-err", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--synth-base-suffix", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--synth-stale-prob", type=float, default=0.20)
    p.add_argument("--num-gpus", type=int, default=8)
    p.add_argument("--tuned-ckpt", type=Path)
    p.add_argument("--alpha-vlm", type=float, default=.85)
    p.add_argument("--alpha-cond", type=float, default=.55)
    p.add_argument("--alpha-dit", type=float, default=.35)
    p.add_argument("--alpha-adapter", type=float, default=1.0)
    a = p.parse_args()
    if a.lora_r is None:
        a.lora_r = 16 if a.freeze_vlm is False else 0
    if a.lora_r < 0 or (a.freeze_vlm is not None and a.freeze_vlm != (a.lora_r == 0)):
        p.error("Use rank 0 for frozen VLM and a positive rank for LoRA")
    out = a.output_dir
    training = a.mode == "train"
    lam = a.harvest_lambda if training or a.harvest_dataset_path else 0.
    extra_lam = a.extra_harvest_lambda
    if not (lam >= 0 and extra_lam >= 0 and lam + extra_lam <= 1):
        p.error("Harvest weights must be nonnegative and sum to at most one")
    if extra_lam and not a.extra_harvest_dataset_path:
        p.error("Positive --extra-harvest-lambda requires --extra-harvest-dataset-path")
    if not (0 <= a.anchor_oversample_prob <= 1 and a.anchor_loss_weight >= 0):
        p.error("Expected anchor probability in [0,1] and nonnegative anchor loss weight")
    if a.mode == "export_wise" and not a.tuned_ckpt:
        p.error("export_wise requires --tuned-ckpt")
    if a.mode != "export_wise" and (not a.base_dataset_path or (lam and not a.harvest_dataset_path)):
        p.error("Provide the base dataset and a harvest dataset for positive --harvest-lambda in [0,1]")
    if training and (a.num_gpus < 1 or a.global_batch_size % a.num_gpus or list(out.glob("checkpoint-*"))):
        p.error("Use a fresh training directory and a batch size divisible by the GPU count")
    from base import CHECKPOINT, COSMOS, prepare_base
    from eval.sync_eval_mujoco_gr00t.checkpoint import prepare

    stats = (CHECKPOINT / "statistics.json").read_bytes()
    if a.mode == "export_wise":
        export_wise(CHECKPOINT, a.tuned_ckpt, out, a)
        runtime = prepare(out, COSMOS)
        assert (runtime / "statistics.json").read_bytes() == stats
        print("Runtime checkpoint", runtime, "adapter directory", out)
        return

    import g1_sonic_config
    import pandas as pd
    import pyarrow.parquet as pq
    from coevodagger.lora_and_merge import inject_vlm_lora
    from gr00t.configs.base_config import get_default_config
    from gr00t.data.dataset import factory
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.experiment.experiment import run
    from gr00t.experiment.trainer import Gr00tTrainer
    from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline

    harvest_dirs = {Path(path).resolve() for path in (a.harvest_dataset_path, a.extra_harvest_dataset_path) if path}
    extra_harvest = Path(a.extra_harvest_dataset_path).resolve() if extra_lam else None
    generate = factory.generate_stats
    load = LeRobotEpisodeLoader._load_parquet_data
    datapoint = ShardedSingleStepDataset.get_datapoint
    return_model = Gr00tN1d7Pipeline.return_model
    save = Gr00tTrainer._save

    def generate_stats(path):
        # Harvest stats already cover every normalized channel. Never normalize nested plan metadata.
        if Path(path).resolve() not in harvest_dirs:
            generate(path)

    def load_episode(self, episode_index):
        df = load(self, episode_index)
        file = self.dataset_path / self.data_path_pattern.format(episode_chunk=episode_index//self.chunk_size,
                                                                  episode_index=episode_index)
        keys = OBS + ACTIONS
        if self.dataset_path.resolve() in harvest_dirs:
            keys += AUX
            if "commit_anchor_weight" in pq.read_schema(file).names:
                keys += ("commit_anchor_weight",)
        missing = [k for k in keys if k not in df.columns]
        if missing:
            df[missing] = pd.read_parquet(file, columns=missing)
        return df

    def student(self):
        model = return_model(self)
        if a.lora_r:
            inject_vlm_lora(model, a.lora_r, a.lora_alpha)
        head = model.action_head
        mode = a.ablation_mode if training else "full"
        adapter = ExecutionFeedbackAdapter(head.input_embedding_dim, mode, p_drop_suffix=a.p_drop_suffix,
                                           suffix_scale=a.suffix_scale, use_track_err=a.use_track_err)
        full = mode in ("full", "shuffled_hist")
        adapter.vel_mlp.requires_grad_(full or mode in ("vel_only", "vel_suffix", "causal_fb"))
        for branch in (adapter.hist_conv, adapter.hist_proj):
            branch.requires_grad_(full or mode in ("hist_only", "causal_fb"))
        adapter.suffix_mlp.requires_grad_(full or mode in ("suffix_only", "vel_suffix"))
        adapter.adv_head.requires_grad_(a.adv_loss_weight != 0)
        attach_execution_feedback_adapter(head, adapter)
        forward = head.forward

        def weighted_forward(backbone_output, action_input):
            output = forward(backbone_output, action_input)
            if "vel_feat" in action_input:
                output["loss"] = combined_loss(output, action_input, a.adv_loss_weight, a.anchor_loss_weight)
            return output

        head.forward = weighted_forward
        return model

    def create_optimizer(self):
        if self.optimizer is None:
            groups = [dict(params=[], lr=lr) for lr in (a.learning_rate, a.adapter_lr)]
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    groups[int(".ef_adapter." in name)]["params"].append(param)
            groups = [g for g in groups if g["params"]]
            self.optimizer = torch.optim.AdamW(groups, weight_decay=self.args.weight_decay)
        return self.optimizer

    def save_checkpoint(self, output_dir=None, state_dict=None):
        save(self, output_dir, state_dict)
        if self.is_world_process_zero():
            model = getattr(self.model, "module", self.model)
            save_ef_adapter(model.action_head.ef_adapter, output_dir or self.args.output_dir)

    factory.generate_stats = generate_stats
    LeRobotEpisodeLoader._load_parquet_data = load_episode
    ShardedSingleStepDataset.get_datapoint = partialmethod(
        get_datapoint, datapoint=datapoint, args=a, harvest_dirs=harvest_dirs, extra_harvest=extra_harvest)
    Gr00tN1d7Pipeline.return_model = student
    Gr00tTrainer.create_optimizer = create_optimizer
    Gr00tTrainer._save = save_checkpoint

    runtime = prepare_base()
    assert (runtime / "statistics.json").read_bytes() == stats
    sources = [(a.base_dataset_path, 1-(lam+extra_lam)), (a.harvest_dataset_path, lam),
               (a.extra_harvest_dataset_path, extra_lam)]
    datasets = [dict(dataset_paths=[path], mix_ratio=w, embodiment_tag=g1_sonic_config.EMBODIMENT.value)
                for path, w in sources if w > 0]
    config = get_default_config().load_dict({"data": {"download_cache": False, "datasets": datasets}})
    config.load_config_path = None
    d, m, t = config.data, config.model, config.training
    d.ds_weights_alpha, d.allow_padding, d.override_pretraining_statistics = None, True, False
    d.shard_size, d.episode_sampling_rate, d.num_shards_per_epoch = 512, .20, 10000
    m.tune_llm = m.tune_visual = m.load_bf16 = m.reproject_vision = False
    m.tune_projector = m.tune_diffusion_model = m.backbone_trainable_params_fp32 = m.use_relative_action = True
    m.state_dropout_prob, m.model_name = .2, str(COSMOS)
    t.experiment_name, t.start_from_checkpoint, t.output_dir = None, str(runtime), str(out)
    t.optim, t.deepspeed_stage, t.dataloader_num_workers = "adamw_torch", 2, 0
    t.bf16 = t.tf32 = t.save_only_model = True
    t.fp16 = t.use_ddp = t.use_wandb = t.skip_weight_loading = False
    t.global_batch_size, t.gradient_accumulation_steps = a.global_batch_size, 1
    t.learning_rate, t.num_gpus = a.learning_rate, a.num_gpus if training else 1
    t.max_steps, t.save_steps, t.save_total_limit = a.max_steps, a.save_steps, 2
    t.weight_decay, t.warmup_ratio = 1e-5, .05
    if training:
        run(config)
        if int(os.environ.get("RANK", 0)) == 0:
            for folder in ("processor", f"checkpoint-{a.max_steps}"):
                assert (out / folder / "statistics.json").read_bytes() == stats
        return
    config.validate()
    out.mkdir(parents=True, exist_ok=True)
    pipeline = Gr00tN1d7Pipeline(config, out)
    pipeline.setup()
    smoke(pipeline, out)


if __name__ == "__main__":
    main()
