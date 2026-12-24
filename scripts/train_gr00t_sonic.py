r"""Offline GR00T-N1.7-3B finetuning for unitree_g1_sonic (50 Hz, 46D state, 78D action).

torchrun --standalone --nproc-per-node=8 scripts/train_gr00t_sonic.py \
    --src-ckpt /models/GR00T-N1.7-3B --cosmos-path /models/nvidia/Cosmos-Reason2-2B \
    --datasets /data/I05 /data/I06 /data/I07 /data/I10 --output-dir /runs/s0
"""

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np


def parse_dataset_spec(spec: str) -> tuple[str, float]:
    path, sep, suffix = spec.rpartition(":")
    if not sep:
        return spec, 1.0
    try:
        ratio = float(suffix)
    except ValueError:
        return spec, 1.0
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Mix ratio must be positive and finite")
    return path, ratio


def export_bf16_checkpoint(
    src_ckpt: Path, dst_dir: Path, strip_prefixes: tuple[str, ...] = ()
) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    dst_dir.mkdir(parents=True)
    total_size = 0
    for src in src_ckpt.iterdir():
        dst = dst_dir / src.name
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.suffix != ".safetensors":
            shutil.copy2(src, dst)
        else:
            with safe_open(src, framework="pt") as shard:
                metadata = shard.metadata()
            tensors = load_file(src)
            if strip_prefixes:
                tensors = {k: v for k, v in tensors.items() if not k.startswith(strip_prefixes)}
            for name, tensor in tensors.items():
                if tensor.dtype == torch.float32:
                    tensors[name] = tensor.bfloat16()
            total_size += sum(t.numel() * t.element_size() for t in tensors.values())
            save_file(tensors, dst, metadata=metadata)

    index = dst_dir / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text())
        if strip_prefixes and "weight_map" in data:
            data["weight_map"] = {
                k: v for k, v in data["weight_map"].items() if not k.startswith(strip_prefixes)
            }
        data.setdefault("metadata", {})["total_size"] = total_size
        index.write_text(json.dumps(data, indent=2) + "\n")


def prepare_staged_checkpoint(src_ckpt: Path, stage_dir: Path, cosmos_path: str, action_horizon: int = 40) -> Path:
    if "nvidia/Cosmos-Reason2" not in cosmos_path and "Qwen/Qwen3-VL" not in cosmos_path:
        raise ValueError("Backbone path must contain nvidia/Cosmos-Reason2 or Qwen/Qwen3-VL")
    config = json.loads((src_ckpt / "config.json").read_text())
    config.update(model_name=cosmos_path, action_horizon=action_horizon)
    stage_dir.mkdir(parents=True)
    for src in src_ckpt.iterdir():
        dst = stage_dir / src.name
        if src.suffix == ".safetensors":
            dst.symlink_to(src.resolve())
        elif src.name == "experiment_cfg":
            shutil.copytree(src, dst)
        elif src.is_file() and src.name not in {"config.json", ".ready"}:
            shutil.copy2(src, dst)
    (stage_dir / "config.json").write_text(json.dumps(config, indent=2))
    return stage_dir


def pyav_get_all_frames(video_path: str, decoder_kwargs=None) -> tuple[np.ndarray, np.ndarray]:
    import av

    frames, times = [], []
    with av.open(video_path) as video:
        stream = video.streams.video[0]
        for i, frame in enumerate(video.decode(stream)):
            frames.append(frame.to_ndarray(format="rgb24"))
            times.append(frame.pts * stream.time_base if frame.pts is not None else i / stream.average_rate)
    return np.stack(frames), np.asarray(times, dtype=np.float64)


def pyav_get_frames_by_indices(video_path: str, indices, decoder_kwargs=None) -> np.ndarray:
    import av

    wanted = set(indices)
    frames = {}
    with av.open(video_path) as video:
        stream = video.streams.video[0]
        if not wanted:
            return np.empty((0, stream.codec_context.height, stream.codec_context.width, 3), dtype=np.uint8)
        if min(wanted) < 0:
            raise IndexError("Negative video frame index")
        for i, frame in enumerate(video.decode(stream)):
            if i in wanted:
                frames[i] = frame.to_ndarray(format="rgb24")
                wanted.remove(i)
                if not wanted:
                    break
    if wanted:
        raise IndexError(f"Invalid frame indices for {video_path}: {wanted}")
    return np.stack([frames[i] for i in indices])


def pyav_get_frames_by_timestamps(video_path: str, timestamps, decoder_kwargs=None) -> np.ndarray:
    import av

    with av.open(video_path) as video:
        fps = float(video.streams.video[0].average_rate)
    positions = np.asarray(timestamps, dtype=np.float64) * fps
    indices = np.round(positions)
    if not np.all(np.abs(positions - indices) < 0.01):
        raise ValueError(f"Invalid timestamps for {video_path} at {fps} fps")
    return pyav_get_frames_by_indices(video_path, indices.astype(np.int64))


def install_pyav_fallback_if_needed() -> bool:
    try:
        from torchcodec.decoders import VideoDecoder
    except (ImportError, OSError, RuntimeError):
        from gr00t.utils import video_utils

        video_utils.get_frames_by_indices = pyav_get_frames_by_indices
        video_utils.get_frames_by_timestamps = pyav_get_frames_by_timestamps
        video_utils.get_all_frames = pyav_get_all_frames
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-ckpt", type=Path, required=True)
    parser.add_argument("--cosmos-path", required=True, help="Local backbone config and tokenizer directory")
    parser.add_argument("--datasets", nargs="+", type=parse_dataset_spec, metavar="PATH[:MIX_RATIO]", required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh run directory shared across ranks")
    parser.add_argument("--export-bf16", action="store_true", help="Cast FP32 backup weights to BF16")
    parser.add_argument("--backup-dir", type=Path, help="New directory for the final checkpoint contents")
    parser.add_argument("--use-ddp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--deepspeed-stage", type=int, default=2)
    parser.add_argument("--tune-vlm", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, help="Defaults to --tune-vlm")
    parser.add_argument("--save-only-model", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--keep-stats", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shard-size", type=int, default=1024)
    parser.add_argument("--global-batch-size", type=int, default=64, help="Across ranks before accumulation")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--save-total-limit", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--priv-teacher-dir", type=Path, help="Optional PrivFlowDiT dir for velocity distillation + 3D aux head")
    parser.add_argument("--priv-sidecars", nargs="*", default=[], metavar="DATASET_PATH:SIDECAR_NPZ")
    parser.add_argument("--distill-weight", type=float, default=0.5)
    parser.add_argument("--aux3d-weight", type=float, default=0.25)
    args = parser.parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.global_batch_size % world_size:
        parser.error("--global-batch-size must be divisible by WORLD_SIZE")

    os.environ.update(
        NO_ALBUMENTATIONS_UPDATE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        GR00T_BACKBONE_FROM_CONFIG="1",
        GR00T_BACKBONE_PATH=args.cosmos_path,
        TOKENIZERS_PARALLELISM="false",
    )
    stage = args.output_dir / "_start_ckpt"
    ready = stage / ".ready"
    if rank == 0:
        prepare_staged_checkpoint(args.src_ckpt, stage, args.cosmos_path)
        tmp = stage / ".ready.tmp"
        tmp.touch()
        tmp.replace(ready)
    else:
        deadline = time.monotonic() + 120
        while not ready.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {ready}")
            time.sleep(0.2)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    install_pyav_fallback_if_needed()  # Episode loader imports decoder functions by name.
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    from gr00t.configs.base_config import get_default_config
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.experiment import experiment

    tag = "unitree_g1_sonic"
    datasets = [{"dataset_paths": [p], "mix_ratio": r, "embodiment_tag": tag} for p, r in args.datasets]
    config = get_default_config().load_dict({"data": {"download_cache": False, "datasets": datasets}})
    config.load_config_path = None
    m = config.model
    m.model_name = args.cosmos_path
    m.tune_llm = m.tune_visual = args.tune_vlm
    m.tune_projector = m.tune_diffusion_model = m.tune_vlln = True
    m.load_bf16 = not args.tune_vlm
    m.backbone_trainable_params_fp32 = args.tune_vlm
    m.action_horizon = 40
    m.max_state_dim = m.max_action_dim = 132
    config.data.modality_configs = {tag: copy.deepcopy(MODALITY_CONFIGS[tag])}
    config.data.seed = args.seed
    config.data.episode_sampling_rate = 1.0
    config.data.override_pretraining_statistics = not args.keep_stats
    config.data.shard_size = args.shard_size

    tr = config.training
    tr.output_dir = str(args.output_dir)
    tr.start_from_checkpoint = str(stage)
    tr.num_gpus = world_size
    tr.use_ddp = args.use_ddp
    tr.deepspeed_stage = args.deepspeed_stage
    tr.global_batch_size = args.global_batch_size
    tr.gradient_accumulation_steps = args.grad_accum
    tr.max_steps = args.max_steps
    tr.learning_rate = args.lr
    tr.warmup_ratio = args.warmup_ratio
    tr.logging_steps = args.logging_steps
    tr.save_steps = args.save_steps
    tr.save_total_limit = args.save_total_limit
    tr.save_only_model = args.save_only_model
    tr.save_vl_model = True
    tr.resume_from_checkpoint = False
    tr.use_wandb = False
    tr.transformers_local_files_only = True
    tr.transformers_trust_remote_code = False
    tr.optim = "adamw_torch_fused"
    tr.bf16 = True
    tr.gradient_checkpointing = args.tune_vlm if args.grad_ckpt is None else args.grad_ckpt
    tr.dataloader_num_workers = args.num_workers

    # Vendored Qwen3Backbone calls from_pretrained even inside the GR00T weight load.
    def from_config(path, *, torch_dtype=torch.float32, attn_implementation=None, **kwargs):
        backbone = Qwen3VLConfig.from_pretrained(path, local_files_only=True)
        return Qwen3VLForConditionalGeneration._from_config(
            backbone, dtype=torch_dtype, attn_implementation=attn_implementation
        )

    orig_training_args = experiment.TrainingArguments

    def ddp_safe_training_args(*a, **kw):
        if args.tune_vlm and args.use_ddp:
            kw["ddp_find_unused_parameters"] = True
            if kw.get("gradient_checkpointing"):
                kw.setdefault("gradient_checkpointing_kwargs", {"use_reentrant": False})
        return orig_training_args(*a, **kw)

    from contextlib import ExitStack

    start = time.monotonic()
    with ExitStack() as stack:
        stack.enter_context(patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", from_config))
        stack.enter_context(patch.object(experiment, "TrainingArguments", ddp_safe_training_args))
        if args.priv_teacher_dir is not None:
            scripts_dir = str(Path(__file__).resolve().parent)
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import priv_distill

            from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset

            sidecar_map = {
                ds: priv_distill.PrivSidecarIndex.load(npz)
                for ds, npz in (priv_distill.parse_sidecar_spec(s) for s in args.priv_sidecars)
            }
            stack.enter_context(
                patch.object(
                    ShardedSingleStepDataset,
                    "get_shard",
                    priv_distill.build_sharded_get_shard_with_priv(sidecar_map),
                )
            )
            orig_trainer = experiment.Gr00tTrainer

            def distilled_trainer(*a, **kw):
                priv_distill.install_priv_distillation(
                    kw["model"],
                    kw["train_dataset"].processor,
                    args.priv_teacher_dir,
                    distill_weight=args.distill_weight,
                    aux3d_weight=args.aux3d_weight,
                    logging_steps=args.logging_steps,
                    rank=rank,
                )
                return orig_trainer(*a, **kw)

            stack.enter_context(patch.object(experiment, "Gr00tTrainer", distilled_trainer))
        experiment.run(config)
    if rank != 0:
        return

    checkpoints = {}
    for path in args.output_dir.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdigit() and path.is_dir():
            checkpoints[int(suffix)] = path
    if not checkpoints:
        raise FileNotFoundError(f"No numbered checkpoint in {args.output_dir}")
    step = max(checkpoints)
    latest = checkpoints[step]
    summary = {
        "elapsed_seconds": time.monotonic() - start,
        "steps": step,
        "datasets": datasets,
        "world_size": world_size,
        "rank0_peak_vram_bytes": torch.cuda.max_memory_allocated(local_rank),
        "final_checkpoint": str(latest),
    }
    if args.priv_teacher_dir is not None:
        summary["priv_distill"] = {
            "teacher_dir": str(args.priv_teacher_dir),
            "distill_weight": args.distill_weight,
            "aux3d_weight": args.aux3d_weight,
            "num_sidecars": len(args.priv_sidecars),
        }
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.backup_dir:
        strip = ("action_head.aux_3d_head.",) if args.priv_teacher_dir is not None else ()
        if args.export_bf16:
            export_bf16_checkpoint(latest, args.backup_dir, strip_prefixes=strip)
        else:
            shutil.copytree(latest, args.backup_dir)
        for name in ("experiment_cfg", "processor"):
            src = args.output_dir / name
            if src.is_dir() and not (latest / name).exists():
                shutil.copytree(src, args.backup_dir / name)


if __name__ == "__main__":
    main()
