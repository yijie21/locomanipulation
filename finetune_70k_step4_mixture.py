"""Pinned three-stream post-training and conditional / DiT WiSE-FT."""
import argparse
import os
import shutil
from pathlib import Path

from gr00t.configs.base_config import get_default_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.experiment import run

import g1_sonic_config  # noqa: F401
from base import CHECKPOINT, COSMOS, prepare_base


def prepare_modality_wise_ckpt(tuned_ckpt, alpha_cond=.80, alpha_dit=.45):
    import torch
    from safetensors.torch import load_file, save_file
    from eval.sync_eval_mujoco_gr00t.checkpoint import prepare

    assert (tuned_ckpt / "statistics.json").read_bytes() == (CHECKPOINT / "statistics.json").read_bytes()
    out = tuned_ckpt.with_name(f"{tuned_ckpt.name}_wise{alpha_cond:.2f}_{alpha_dit:.2f}")
    shutil.copytree(tuned_ckpt, out, ignore=shutil.ignore_patterns("*.safetensors"))
    cond = ("action_head.vlln.", "action_head.vl_self_attention.", "action_head.state_encoder.")
    for path in sorted(CHECKPOINT.glob("model*.safetensors")):
        weights = load_file(str(path))
        tuned = load_file(str(tuned_ckpt / path.name))
        assert weights.keys() == tuned.keys()
        for k, w in weights.items():
            if k.startswith("action_head.") and w.is_floating_point():
                alpha = alpha_cond if k.startswith(cond) else alpha_dit
                weights[k] = torch.lerp(w.float(), tuned[k].float(), alpha).to(w.dtype)
        save_file(weights, str(out / path.name))
    os.environ["XDG_CACHE_HOME"] = str(out.parent / "runtime_cache")
    return prepare(out, COSMOS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-path", default=None)
    p.add_argument("--backbone-model-path", default=str(COSMOS))
    p.add_argument("--base-dataset-path")
    p.add_argument("--cont-dataset-path")
    p.add_argument("--win-dataset-path")
    p.add_argument("--mix-ratios", default="0.50,0.25,0.25")
    p.add_argument("--prepare-modality-wise", action="store_true")
    p.add_argument("--tuned-ckpt", type=Path)
    p.add_argument("--alpha-cond", type=float, default=.80)
    p.add_argument("--alpha-dit", type=float, default=.45)
    p.add_argument("--out-runtime-file", type=Path)
    p.add_argument("--output-dir")
    p.add_argument("--num-gpus", type=int, default=3)
    p.add_argument("--global-batch-size", type=int, default=48)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--save-steps", type=int, default=300)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    args = p.parse_args()

    if args.prepare_modality_wise:
        if not args.tuned_ckpt or not args.out_runtime_file:
            p.error("preparation requires --tuned-ckpt and --out-runtime-file")
        runtime = prepare_modality_wise_ckpt(args.tuned_ckpt, args.alpha_cond, args.alpha_dit)
        args.out_runtime_file.write_text(str(runtime) + "\n")
        return

    paths = [args.base_dataset_path, args.cont_dataset_path, args.win_dataset_path]
    if not all(paths) or not args.output_dir:
        p.error("training requires three dataset paths and --output-dir")
    ratios = list(map(float, args.mix_ratios.split(",")))
    os.environ.setdefault("LOGURU_LEVEL", "INFO")

    embodiment_tag = EmbodimentTag.UNITREE_G1_SONIC.value
    config = get_default_config().load_dict({"data": {
        "download_cache": False,
        "datasets": [
            {"dataset_paths": [path], "mix_ratio": ratio, "embodiment_tag": embodiment_tag}
            for path, ratio in zip(paths, ratios, strict=True)
        ],
    }})
    config.load_config_path = None
    config.data.ds_weights_alpha = None
    config.data.override_pretraining_statistics = False

    config.model.tune_llm = False
    config.model.tune_visual = False
    config.model.tune_projector = True
    config.model.tune_diffusion_model = True
    config.model.state_dropout_prob = 0.2
    config.model.load_bf16 = False
    config.model.backbone_trainable_params_fp32 = True
    config.model.reproject_vision = False
    config.model.model_name = args.backbone_model_path
    config.model.use_relative_action = True

    config.training.experiment_name = None
    config.training.start_from_checkpoint = args.base_model_path or str(prepare_base())
    config.training.optim = "adamw_torch"
    config.training.bf16 = True
    config.training.fp16 = False
    config.training.tf32 = True
    config.training.deepspeed_stage = 2
    config.training.use_ddp = False
    config.training.global_batch_size = args.global_batch_size
    config.training.dataloader_num_workers = 4
    config.training.learning_rate = args.learning_rate
    config.training.gradient_accumulation_steps = args.grad_accum
    config.training.output_dir = args.output_dir
    config.training.save_steps = args.save_steps
    config.training.save_total_limit = 2
    config.training.num_gpus = args.num_gpus
    config.training.use_wandb = False
    config.training.max_steps = args.max_steps
    config.training.weight_decay = 1e-5
    config.training.warmup_ratio = 0.05
    config.training.logging_steps = 25
    config.training.save_only_model = True
    config.training.skip_weight_loading = False

    config.data.shard_size = 512
    config.data.episode_sampling_rate = 0.20
    config.data.num_shards_per_epoch = 10000

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    run(config)


if __name__ == "__main__":
    main()
