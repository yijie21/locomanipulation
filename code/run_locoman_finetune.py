import argparse
import os
from pathlib import Path

from gr00t.configs.base_config import get_default_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.experiment import run

import locoman_modality_config  # registers NEW_EMBODIMENT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model-path", required=True)
    p.add_argument("--backbone-model-path", default="/wuji-vefps-D/wuji-il/lzicong/checkpoints/Cosmos-Reason2-2B")
    p.add_argument("--dataset-path", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--num-gpus", type=int, default=3)
    p.add_argument("--global-batch-size", type=int, default=48)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=2500)
    p.add_argument("--save-steps", type=int, default=1250)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    args = p.parse_args()

    if "LOGURU_LEVEL" not in os.environ:
        os.environ["LOGURU_LEVEL"] = "INFO"

    embodiment_tag = EmbodimentTag.NEW_EMBODIMENT.value
    config = get_default_config().load_dict(
        {
            "data": {
                "download_cache": False,
                "datasets": [
                    {
                        "dataset_paths": [args.dataset_path],
                        "mix_ratio": 1.0,
                        "embodiment_tag": embodiment_tag,
                    }
                ],
            }
        }
    )
    config.load_config_path = None

    config.model.tune_llm = False
    config.model.tune_visual = False
    config.model.tune_projector = True
    config.model.tune_diffusion_model = True
    config.model.state_dropout_prob = 0.2
    # CRITICAL: keep trainable DiT/projector master weights in fp32 so AdamW updates (<1e-4) never underflow bf16!
    config.model.load_bf16 = False
    config.model.backbone_trainable_params_fp32 = True
    config.model.reproject_vision = False
    config.model.model_name = args.backbone_model_path
    config.model.use_relative_action = True

    config.training.experiment_name = None
    config.training.start_from_checkpoint = args.base_model_path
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
