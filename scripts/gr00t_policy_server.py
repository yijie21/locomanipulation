"""Offline GR00T-N1.7 SONIC inference over a local Unix socket."""

import argparse
import os
import socket
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomani.bench.humanoiddojo.policy_client import PROTOCOL_VERSION, recv_packet, send_packet

COSMOS_PATH = "models/nvidia/Cosmos-Reason2-2B"
STATE_KEYS = ("left_leg", "right_leg", "waist", "left_arm", "right_arm", "left_hand", "right_hand", "projected_gravity")


class GrootPolicyClient:
    def __init__(self, socket_path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(120)
        self.sock.connect(str(socket_path))

    def close(self):
        self.sock.close()

    def predict(self, rgb, state46, prompt, seed, noise_scale=1.0):
        send_packet(
            self.sock,
            api_version=PROTOCOL_VERSION,
            rgb=rgb,
            state=np.asarray(state46, np.float32),
            prompt=prompt,
            seed=seed,
            noise_scale=noise_scale,
        )
        actions = recv_packet(self.sock)["actions"]
        if actions.shape != (40, 78) or actions.dtype != np.float32 or not np.isfinite(actions).all():
            raise ValueError("Invalid GR00T action chunk")
        return actions


def load_policy(checkpoint, cosmos_path):
    os.environ.update(
        NO_ALBUMENTATIONS_UPDATE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        GR00T_BACKBONE_FROM_CONFIG="1",
        GR00T_BACKBONE_PATH=cosmos_path,
    )
    from transformers import AutoConfig, AutoModel, AutoProcessor, Qwen3VLForConditionalGeneration

    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.model.gr00t_n1d7 import processing_gr00t_n1d7 as processing
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    checkpoint_root = Path(checkpoint).resolve()
    qwen = Qwen3VLForConditionalGeneration
    config_loader = AutoConfig.from_pretrained
    model_loader = AutoModel.from_pretrained
    processor_loader = AutoProcessor.from_pretrained
    build = processing.build_processor

    def architecture_only(cls, name, **kwargs):
        config = config_loader(cosmos_path, local_files_only=True)
        return cls._from_config(config, attn_implementation=kwargs.get("attn_implementation", "sdpa"))

    def local_config(cls, name, **kwargs):
        candidate = Path(str(name))
        if not (candidate.exists() and candidate.resolve().is_relative_to(checkpoint_root)):
            name = cosmos_path
        return config_loader(name, **{**kwargs, "local_files_only": True})

    def local_processor(cls, name, **kwargs):
        candidate = Path(str(name))
        if not (candidate.exists() and candidate.resolve().is_relative_to(checkpoint_root)):
            name = cosmos_path
        return processor_loader(name, **{**kwargs, "local_files_only": True})

    def strict_model(cls, name, **kwargs):
        return model_loader(name, **{**kwargs, "local_files_only": True})

    def build_local(model_name, transformers_loading_kwargs):
        return build(cosmos_path, {**transformers_loading_kwargs, "local_files_only": True})

    with (
        patch.object(qwen, "from_pretrained", classmethod(architecture_only)),
        patch.object(AutoConfig, "from_pretrained", classmethod(local_config)),
        patch.object(AutoProcessor, "from_pretrained", classmethod(local_processor)),
        patch.object(AutoModel, "from_pretrained", classmethod(strict_model)),
        patch.object(processing, "build_processor", build_local),
    ):
        return Gr00tPolicy(
            embodiment_tag=EmbodimentTag.UNITREE_G1_SONIC,
            model_path=checkpoint,
            device="cuda:0",
            strict=True,
        )


def predict(pol, rgb, state, prompt, seed, noise_scale):
    import torch

    if state.shape != (46,) or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected state46 and HWC RGB")
    parts = np.split(state[None, None], [6, 12, 15, 22, 29, 36, 43], axis=-1)
    obs = {
        "video": {"ego_view": rgb[None, None]},
        "state": dict(zip(STATE_KEYS, parts, strict=True)),
        "language": {pol.language_key: [[prompt]]},
    }
    seed &= (1 << 63) - 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    with torch.inference_mode():
        if abs(noise_scale - 1.0) > 1e-6:
            randn = torch.randn
            with patch.object(torch, "randn", lambda *a, **kw: randn(*a, **kw) * float(noise_scale)):
                action, _ = pol.get_action(obs)
        else:
            action, _ = pol.get_action(obs)
    keys = ("motion_token", "left_hand_joints", "right_hand_joints")
    return np.concatenate([action[k][0] for k in keys], axis=-1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cosmos-path", default=COSMOS_PATH)
    parser.add_argument("--socket", required=True)
    args = parser.parse_args()
    pol = load_policy(args.checkpoint, args.cosmos_path)
    path = Path(args.socket)
    path.unlink(missing_ok=True)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(path))
        try:
            server.listen()
            while True:
                conn, _ = server.accept()
                with conn:
                    while True:
                        try:
                            req = recv_packet(conn)
                        except EOFError:
                            break
                        if req["api_version"].item() != PROTOCOL_VERSION:
                            raise ValueError("Policy protocol mismatch")
                        actions = predict(
                            pol,
                            req["rgb"],
                            req["state"],
                            req["prompt"].item(),
                            req["seed"].item(),
                            req["noise_scale"].item(),
                        )
                        send_packet(conn, actions=actions)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
