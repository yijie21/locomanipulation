"""Persistent JAX pi05 Unix-socket server with 1x VLM KV-cache batched sampling and real learn_loss.

Fixes locoman-henry P0 Bug #2 & unwired learn_loss:
  - `sample_batch`: encodes PaliGemma vision+prompt+state prefix ONCE (batch=1), repeats KV-cache across N
    noise seeds, and integrates the 10-step flow-matching ODE across all N samples in one Action Expert pass.
  - `learn_loss`: evaluates exact pi05 flow-matching denoising loss on teacher action chunks.
  - `predict`: matches official HumanoidDojo `portable/evaluation/adapters/pi05.py` numerically.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from locomani.bench.humanoiddojo.config import ACTION_DIM, ACTION_HORIZON
from locomani.bench.humanoiddojo.policy_client import PROTOCOL_VERSION, recv_packet, send_packet


def _bind_openpi(source_root: Path, tokenizer_path: Path) -> None:
    openpi_src = source_root / "external/openpi"
    if not (openpi_src / "src/openpi").is_dir():
        openpi_src = source_root
    sys.path[:0] = [str(openpi_src / "src"), str(openpi_src / "packages/openpi-client/src")]
    os.environ["DOJO_TOKENIZER"] = str(tokenizer_path)
    import openpi.shared.download as download

    orig = download.maybe_download

    def local_download(url: str, **kwargs: Any) -> Path:
        if str(url) == "gs://big_vision/paligemma_tokenizer.model":
            return tokenizer_path
        p = Path(str(url))
        return p.resolve() if p.is_absolute() and p.exists() else orig(url, **kwargs)

    download.maybe_download = local_download


def _load_norm_stats(checkpoint_dir: Path, asset_id: str | None) -> dict:
    from openpi.shared import normalize

    paths = sorted((checkpoint_dir / "assets").glob("*/norm_stats.json"))
    if asset_id:
        paths = [p for p in paths if p.parent.name == asset_id]
    if len(paths) != 1:
        raise ValueError(f"Expected unique norm_stats.json under {checkpoint_dir}/assets, found {paths}")
    return normalize.load(paths[0].parent)


def _sample_actions_shared_prefix(model: Any, obs1: Any, noises: Any, num_steps: int) -> Any:
    """1x PaliGemma prefix KV-cache + Nx batched 300M Action Expert Euler integration."""
    import einops
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask

    obs1 = _model.preprocess_observation(None, obs1, train=False)
    n_samples = noises.shape[0]
    dt = -1.0 / num_steps

    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(obs1)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache_1 = model.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=prefix_positions)

    # Broadcast batch-1 KV-cache (depth, 1, S, K, H) and obs across N samples without re-encoding VLM.
    kv_cache_n = jax.tree.map(lambda x: jnp.repeat(x, n_samples, axis=1), kv_cache_1)
    prefix_mask_n = jnp.repeat(prefix_mask, n_samples, axis=0)
    obs_n = jax.tree.map(lambda x: jnp.repeat(x, n_samples, axis=0), obs1)
    prefix_len_sum = jnp.sum(prefix_mask_n, axis=-1)[:, None]

    def step(carry):
        x_t, time = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = model.embed_suffix(
            obs_n, x_t, jnp.broadcast_to(time, (n_samples,))
        )
        suffix_attn = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn = einops.repeat(prefix_mask_n, "b p -> b s p", s=suffix_tokens.shape[1])
        full_mask = jnp.concatenate([prefix_attn, suffix_attn], axis=-1)
        positions = prefix_len_sum + jnp.cumsum(suffix_mask, axis=-1) - 1
        (_, suffix_out), _ = model.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_mask,
            positions=positions,
            kv_cache=kv_cache_n,
            adarms_cond=[None, adarms_cond],
        )
        v_t = model.action_out_proj(suffix_out[:, -model.action_horizon :])
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noises, 1.0))
    return x_0


class Pi05Engine:
    """Compiled JAX pi05 inference + batched KV-cache sampler + flow-matching loss evaluator."""

    def __init__(
        self,
        checkpoint_dir: Path,
        source_root: Path,
        tokenizer_path: Path,
        *,
        asset_id: str | None = None,
        inference_steps: int = 10,
        max_token_len: int = 256,
    ):
        _bind_openpi(source_root, tokenizer_path)
        import flax.nnx as nnx
        import jax
        import jax.numpy as jnp
        from openpi import transforms as T
        from openpi.models import model as _model
        from openpi.models import tokenizer
        from openpi.models.pi0_config import Pi0Config
        from openpi.policies.g1_sonic_policy import G1SonicInputs, G1SonicOutputs

        if {d.platform for d in jax.local_devices()} != {"gpu"}:
            raise RuntimeError("Pi05Engine requires CUDA JAX devices")

        self.checkpoint_dir = checkpoint_dir.resolve()
        self.inference_steps = int(inference_steps)
        self.cfg = Pi0Config(
            pi05=True,
            action_dim=80,
            action_horizon=ACTION_HORIZON,
            max_token_len=int(max_token_len),
        )
        self.stats = _load_norm_stats(self.checkpoint_dir, asset_id)
        params = _model.restore_params(self.checkpoint_dir / "params", dtype=jnp.bfloat16)
        self.model = self.cfg.load(params, remove_extra_params=False)
        self._graphdef, self._state = nnx.split(self.model)
        self._in_tf = T.compose(
            [
                G1SonicInputs(model_type=self.cfg.model_type),
                T.Normalize(self.stats, use_quantiles=True),
                T.InjectDefaultPrompt(None),
                T.ResizeImages(224, 224),
                T.TokenizePrompt(tokenizer.PaligemmaTokenizer(self.cfg.max_token_len), discrete_state_input=True),
                T.PadStatesAndActions(80),
            ]
        )
        self._out_tf = T.compose([T.Unnormalize(self.stats, use_quantiles=True), G1SonicOutputs()])
        self._batch_fns: dict[int, Any] = {}
        graphdef = self._graphdef

        def _compute_loss(state, rng, obs, acts):
            m = nnx.merge(graphdef, state)
            return jnp.mean(m.compute_loss(rng, obs, acts, train=False))

        self._loss_fn = jax.jit(_compute_loss)

    def _prepare_obs(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, actions78: np.ndarray | None = None):
        import jax
        import jax.numpy as jnp
        from openpi.models import model as _model

        raw: dict[str, Any] = {"state": state43, "image": {"ego_view": rgb}, "prompt": prompt}
        if actions78 is not None:
            raw["actions"] = {
                "motion_token": actions78[:, :64],
                "left_hand": actions78[:, 64:71],
                "right_hand": actions78[:, 71:78],
            }
        tf = self._in_tf(raw)
        batched = jax.tree.map(lambda x: jnp.asarray(x)[None, ...], tf)
        obs = _model.Observation.from_dict(batched)
        acts = batched.get("actions")
        return obs, acts, np.asarray(tf["state"], dtype=np.float32)

    def _get_batch_fn(self, n_samples: int):
        import flax.nnx as nnx
        import jax

        fn = self._batch_fns.get(n_samples)
        if fn is None:
            steps = self.inference_steps
            graphdef = self._graphdef

            def _sample(state, obs1, noises):
                m = nnx.merge(graphdef, state)
                return _sample_actions_shared_prefix(m, obs1, noises, steps)

            fn = jax.jit(_sample)
            self._batch_fns[n_samples] = fn
        return fn

    def _decode_actions(self, state_norm_80: np.ndarray, actions_norm_80: np.ndarray) -> np.ndarray:
        out = self._out_tf({"state": state_norm_80, "actions": actions_norm_80})
        return np.concatenate(
            [out["motion_token"], out["left_hand_joints"], out["right_hand_joints"]], axis=-1
        ).astype(np.float32)

    def sample_batch(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, seeds: np.ndarray) -> np.ndarray:
        import jax.numpy as jnp

        obs1, _, state_norm = self._prepare_obs(rgb, state43, prompt)
        noises_np = np.stack(
            [np.random.default_rng(int(s)).standard_normal((ACTION_HORIZON, 80)).astype(np.float32) for s in seeds],
            axis=0,
        )
        fn = self._get_batch_fn(len(seeds))
        norm_out = np.asarray(fn(self._state, obs1, jnp.asarray(noises_np)), dtype=np.float32)
        return np.stack([self._decode_actions(state_norm, norm_out[i]) for i in range(len(seeds))], axis=0)

    def predict(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        return self.sample_batch(rgb, state43, prompt, np.asarray([int(seed)], dtype=np.int64))[0]

    def learn_loss(
        self, rgb: np.ndarray, state43: np.ndarray, prompt: str, actions78: np.ndarray, seed: int
    ) -> float:
        import jax

        obs1, acts1, _ = self._prepare_obs(rgb, state43, prompt, actions78=actions78)
        rng = jax.random.key(int(seed) & 0xFFFFFFFF)
        return float(self._loss_fn(self._state, rng, obs1, acts1))


def _handle_request(engine: Pi05Engine, req: dict[str, np.ndarray]) -> dict[str, Any]:
    if int(req.get("api_version", np.int64(0)).item()) != PROTOCOL_VERSION:
        raise ValueError("Protocol version mismatch")
    op = str(req["op"].item())
    if op == "health":
        return {"status": "ok", "checkpoint": str(engine.checkpoint_dir), "action_horizon": np.int64(ACTION_HORIZON)}
    if op == "predict":
        acts = engine.predict(req["rgb"], req["state"], str(req["prompt"].item()), int(req["seed"].item()))
        return {"actions": acts}
    if op == "sample_batch":
        acts = engine.sample_batch(req["rgb"], req["state"], str(req["prompt"].item()), req["seeds"])
        return {"actions": acts}
    if op == "learn_loss":
        loss = engine.learn_loss(
            req["rgb"], req["state"], str(req["prompt"].item()), req["actions"], int(req["seed"].item())
        )
        return {"loss": np.float64(loss)}
    raise ValueError(f"Unknown policy op: {op!r}")


def serve(engine: Pi05Engine, socket_path: Path) -> None:
    if socket_path.exists():
        socket_path.unlink()
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(socket_path))
    srv.listen(4)
    print(f"pi05 policy server ready on {socket_path} ({engine.checkpoint_dir})", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                while True:
                    try:
                        req = recv_packet(conn)
                    except EOFError:
                        break
                    try:
                        send_packet(conn, **_handle_request(engine, req))
                    except Exception as exc:
                        traceback.print_exc()
                        send_packet(conn, error=f"{type(exc).__name__}: {exc}")
    finally:
        srv.close()
        if socket_path.exists():
            socket_path.unlink()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--socket", type=Path, default=Path("/tmp/humanoiddojo_pi05_policy.sock"))
    p.add_argument(
        "--source-root",
        type=Path,
        default=Path("src_overlays/pi05_source/source"),
    )
    p.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("models/paligemma_tokenizer.model"),
    )
    p.add_argument("--asset-id", type=str, default=None)
    p.add_argument("--inference-steps", type=int, default=10)
    args = p.parse_args()

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    engine = Pi05Engine(
        args.checkpoint, args.source_root, args.tokenizer, asset_id=args.asset_id, inference_steps=args.inference_steps
    )
    serve(engine, args.socket)


if __name__ == "__main__":
    main()
