"""Student policies: the `Policy` protocol, `FakePolicy`, `Gr00tPolicy`, and a batching `PolicyServer` / `PolicyClient`.

A policy maps one GR00T observation (`LocomanEnv.get_gr00t_obs()`) and an optional initial flow noise to a 40 x 66
action chunk (64-D SONIC motion token + left/right hand closure per 50 Hz tick). `noise_shape` is the shape of the
noise one query consumes, so a caller can draw it deterministically (`snapshot.det_diffusion_noise`).
`features(obs, chunk)` returns the risk predictor's visual input for the chunk just sampled (`{"vis_tokens":
float16[32, 2048]}`) or None when the policy has none.

`PolicyServer` serves one policy to several processes over ZeroMQ (localhost TCP or ipc only) and merges the
requests that arrive within `max_wait_ms` into one `chunk_batch` call of up to `max_batch` items. Messages are
msgpack with raw ndarray buffers (no pickle).

Several samples of one observation: pass the same observation object for each (`[obs] * n` with n noises). The client
then sends it once, the server hands the policy one object n times, and `Gr00tPolicy.chunk_batch` runs the backbone
once for it.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

CHUNK_LEN, ACTION_DIM, TOKEN_DIM = 40, 66, 64
VIS_TOKENS_SHAPE = (32, 2048)  # risk.NUM_VIS_TOKENS, risk.VIS_DIM


@runtime_checkable
class Policy(Protocol):
    noise_shape: tuple[int, ...]

    def chunk(self, obs: dict, noise=None) -> np.ndarray:
        """One (40, 66) float32 chunk; `noise` (shape `noise_shape`) fixes the sample, None draws it."""
        ...

    def chunk_batch(self, obs_list: list[dict], noise_list: list) -> np.ndarray:
        """(B, 40, 66) float32 for B observations and their noises (entries may be None).

        The same object at several places of `obs_list` is one observation sampled with several noises."""
        ...

    def features(self, obs: dict, chunk: np.ndarray) -> dict | None:
        """Risk-predictor inputs for the chunk just sampled from `obs`, or None."""
        ...


def _np(x) -> np.ndarray | None:
    if x is None:
        return None
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    return np.asarray(x)


class FakePolicy:
    """A deterministic stand-in: every tick of the chunk is `token` with fixed hand closures.

    With `noise_scale > 0` and a noise array, `noise_scale * noise[0, :40, :66]` is added (hands clipped to
    [0, 1]), so seeded noise gives seeded, distinct chunks. `with_features=True` returns zero visual tokens.
    """

    def __init__(
        self,
        token,
        *,
        hands: tuple[float, float] = (0.0, 0.0),
        noise_scale: float = 0.0,
        noise_dim: int = ACTION_DIM,
        with_features: bool = False,
    ) -> None:
        token = np.asarray(token, dtype=np.float32).reshape(TOKEN_DIM)
        self.base = np.tile(np.r_[token, np.asarray(hands, dtype=np.float32)], (CHUNK_LEN, 1)).astype(np.float32)
        self.noise_scale = float(noise_scale)
        self.noise_shape = (1, CHUNK_LEN, int(noise_dim))
        self.with_features = bool(with_features)
        self.calls = 0

    @classmethod
    def standing(cls, controller, **kwargs) -> FakePolicy:
        """The controller's standing token (the official encoder's mode-0 standing encode), hands open."""
        return cls(controller.initial_token, **kwargs)

    def chunk(self, obs: dict, noise=None) -> np.ndarray:
        self.calls += 1
        out = self.base.copy()
        noise = _np(noise)
        if noise is not None and self.noise_scale:
            out += self.noise_scale * noise.reshape(-1, CHUNK_LEN, noise.shape[-1])[0, :, :ACTION_DIM].astype(
                np.float32
            )
            out[:, TOKEN_DIM:] = np.clip(out[:, TOKEN_DIM:], 0.0, 1.0)
        return out

    def chunk_batch(self, obs_list: list[dict], noise_list: list) -> np.ndarray:
        return np.stack([self.chunk(o, n) for o, n in zip(obs_list, noise_list, strict=True)])

    def features(self, obs: dict, chunk: np.ndarray) -> dict | None:
        if not self.with_features:
            return None
        return {"vis_tokens": np.zeros(VIS_TOKENS_SHAPE, dtype=np.float16)}


# --- GR00T-N1.7 ------------------------------------------------------------------------------------------------------
def _use_gr00t_tree(root) -> None:
    root = str(Path(root).resolve())
    loaded = sys.modules.get("gr00t")
    if loaded is not None:
        where = str(Path(getattr(loaded, "__file__", "") or "").resolve())
        if not where.startswith(root):
            raise RuntimeError(f"gr00t is already imported from {where}, not from {root}")
        return
    if not (Path(root) / "gr00t").is_dir():
        raise FileNotFoundError(f"no gr00t package under {root}")
    if root not in sys.path:
        sys.path.insert(0, root)


class Gr00tPolicy:
    """GR00T-N1.7 (LocoMan checkpoint-70000) sampled the way the legacy CoEvoDAgger runs did. Not run on this machine.

    Expected gr00t tree: the cluster ran LocoMan's Isaac-GR00T (`third_party/LocoMan/train/repo/Isaac-GR00T`, its
    `gr00t` package with `Gr00tN1d7` and the `UNITREE_G1_SONIC` embodiment); pass that folder as `gr00t_root` (it is
    put first on sys.path), or have an equivalent `gr00t` importable. `cfg.checkpoint` must be a runtime folder made
    by the official `eval/sync_eval_mujoco_gr00t/checkpoint.py prepare` (checkpoint-70000 + Cosmos-Reason2-2B).

    Sampling (legacy `Gr00tFlowSteerer.sample_flow_chunks` with one particle, no critic, no FSQ): the processor and
    VLM backbone run once per observation, then `num_inference_timesteps` Euler steps of the action head's
    rectified-flow ODE from the given noise (1, 40, action_dim), timestep `int(t * num_timestep_buckets)`. The chunk
    is `clamp(a[:, :40, :66], -1, 1) * scale + offset` with the processor's mean/std or min/max statistics, hands
    clamped to [0, 1]. `features` are the backbone's image tokens average-pooled to 32 (`risk.pool_visual_tokens`),
    taken before the action head touches the backbone output.

    `chunk_batch` runs the processor and backbone once per distinct observation object of the batch and the action
    head once per noise, one sample at a time (no batched forward pass, so a sample is the same whatever else is in
    the batch). A teacher decision asks for `n_samples` chunks of one observation: one backbone pass, not n.
    """

    def __init__(self, cfg, *, device: str = "cuda:0", gr00t_root=None) -> None:
        model_path = cfg.path("checkpoint")
        if model_path is None:
            raise ValueError("LocomanConfig.checkpoint is not set (GR00T runtime checkpoint folder)")
        if not model_path.is_dir():
            raise FileNotFoundError(f"GR00T checkpoint folder not found: {model_path}")
        if gr00t_root is not None:
            _use_gr00t_tree(gr00t_root)
        import torch

        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.types import MessageType
        from gr00t.policy.gr00t_policy import Gr00tPolicy as _Gr00tPolicy
        from gr00t.policy.gr00t_policy import _rec_to_dtype

        # the legacy g1_sonic_config: bind the official UNITREE_G1_SONIC embodiment to the LocoMan dataset fields
        tag = EmbodimentTag.UNITREE_G1_SONIC
        MODALITY_CONFIGS[tag.value]["video"].modality_keys = ["head_camera_left"]
        MODALITY_CONFIGS[tag.value]["action"].modality_keys = ["motion_token", "left_hand_close", "right_hand_close"]

        self._torch = torch
        self._message_type = MessageType
        self._rec_to_dtype = _rec_to_dtype
        self.policy = _Gr00tPolicy(embodiment_tag=tag, model_path=str(model_path), device=device)
        self.model = self.policy.model
        self.ah = self.model.action_head
        self.device = self.model.device
        keys = list(self.policy.modality_configs["action"].modality_keys)
        if keys != ["motion_token", "left_hand_close", "right_hand_close"]:
            raise ValueError(f"unexpected GR00T action keys {keys}")
        sap = self.policy.processor.state_action_processor
        mod_cfg = self.policy.modality_configs["action"]
        mean_std = set(mod_cfg.mean_std_embedding_keys or [])
        scales, offsets = [], []
        for key in keys:
            params = sap.norm_params[tag.value]["action"][key]
            if key in mean_std:
                scales.append(np.asarray(params["std"], dtype=np.float32).reshape(-1))
                offsets.append(np.asarray(params["mean"], dtype=np.float32).reshape(-1))
            else:
                vmin = np.asarray(params["min"], dtype=np.float32).reshape(-1)
                vmax = np.asarray(params["max"], dtype=np.float32).reshape(-1)
                scales.append(0.5 * (vmax - vmin))
                offsets.append(0.5 * (vmax + vmin))
        self.act_scale = torch.from_numpy(np.concatenate(scales)).to(self.device, torch.float32)
        self.act_offset = torch.from_numpy(np.concatenate(offsets)).to(self.device, torch.float32)
        self.noise_shape = (1, int(self.ah.config.action_horizon), int(self.ah.action_dim))
        self._tokens: dict[int, Any] = {}  # id(obs) -> pooled image tokens, for the observations of the last batch

    def _encode(self, obs: dict) -> dict:
        from locomani.locoman.risk import pool_visual_tokens

        torch = self._torch
        clean = {"video": obs["video"], "state": obs["state"], "language": obs["language"]}
        step = self.policy._to_vla_step_data(self.policy._unbatch_observation(clean)[0])
        proc = self.policy.processor([{"type": self._message_type.EPISODE_STEP.value, "content": step}])
        collated = self._rec_to_dtype(self.policy.collate_fn([proc]), dtype=torch.bfloat16)
        raw_in = dict(collated["inputs"] if "inputs" in collated else collated)
        backbone_inputs, action_inputs = self.model.prepare_input(raw_in)
        out = self.model.backbone(backbone_inputs)
        tokens = pool_visual_tokens(out["backbone_features"], out["image_mask"]).cpu()
        feats = self.ah._encode_features(out, action_inputs)
        return {
            "vl": feats.backbone_features,
            "state": feats.state_features,
            "embodiment_id": action_inputs.embodiment_id,
            "image_mask": getattr(out, "image_mask", None),
            "attention_mask": getattr(out, "backbone_attention_mask", None),
            "vis_tokens": tokens,
        }

    def _sample(self, cond: dict, noise) -> np.ndarray:
        """One chunk: the action head's flow ODE from `noise` (drawn when None), conditioned on `_encode`'s output."""
        torch, ah = self._torch, self.ah
        vl = cond["vl"]
        if noise is not None:
            actions = torch.as_tensor(noise).to(device=self.device, dtype=vl.dtype).clone()
        else:
            actions = torch.randn(self.noise_shape, dtype=vl.dtype, device=self.device)
        n_steps = int(ah.num_inference_timesteps)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t = torch.full((1,), int(i / n_steps * ah.num_timestep_buckets), device=self.device, dtype=torch.long)
            feats = ah.action_encoder(actions, t, cond["embodiment_id"])
            if ah.config.add_pos_embed:
                pos = torch.arange(feats.shape[1], dtype=torch.long, device=self.device)
                feats = feats + ah.position_embedding(pos).unsqueeze(0)
            sa = torch.cat((cond["state"], feats), dim=1)
            if ah.config.use_alternate_vl_dit:
                out = ah.model(
                    hidden_states=sa,
                    encoder_hidden_states=vl,
                    timestep=t,
                    image_mask=cond["image_mask"],
                    backbone_attention_mask=cond["attention_mask"],
                )
            else:
                out = ah.model(hidden_states=sa, encoder_hidden_states=vl, timestep=t)
            vel = ah.action_decoder(out, cond["embodiment_id"])[:, -ah.action_horizon :]
            actions = actions + dt * vel
        raw = torch.clamp(actions[:, :CHUNK_LEN, :ACTION_DIM].float(), -1.0, 1.0)
        unnorm = raw * self.act_scale + self.act_offset
        chunk = torch.cat([unnorm[..., :TOKEN_DIM], torch.clamp(unnorm[..., TOKEN_DIM:], 0.0, 1.0)], dim=-1)
        return chunk[0].cpu().numpy().astype(np.float32)

    def chunk(self, obs: dict, noise=None) -> np.ndarray:
        return self.chunk_batch([obs], [noise])[0]

    def chunk_batch(self, obs_list: list[dict], noise_list: list) -> np.ndarray:
        conds: dict[int, dict] = {}  # one backbone pass per distinct observation object
        chunks = []
        with self._torch.inference_mode():
            for obs, noise in zip(obs_list, noise_list, strict=True):
                cond = conds.get(id(obs))
                if cond is None:
                    cond = conds[id(obs)] = self._encode(obs)
                chunks.append(self._sample(cond, noise))
        self._tokens = {key: cond["vis_tokens"] for key, cond in conds.items()}
        return np.stack(chunks)

    def features(self, obs: dict, chunk: np.ndarray) -> dict | None:
        tokens = self._tokens.get(id(obs))
        if tokens is None:
            with self._torch.inference_mode():
                tokens = self._encode(obs)["vis_tokens"]
            self._tokens = {id(obs): tokens}
        return {"vis_tokens": tokens.numpy()}


# --- wire format: msgpack with raw ndarray buffers ---------------------------------------------------------------------
_EXT_NDARRAY = 1


def _default(obj):
    import msgpack

    if hasattr(obj, "detach"):
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        if obj.dtype.hasobject:
            raise TypeError("object arrays cannot be sent")
        arr = np.ascontiguousarray(obj)
        return msgpack.ExtType(_EXT_NDARRAY, msgpack.packb([arr.dtype.str, list(arr.shape), arr.tobytes()]))
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"cannot send {type(obj).__name__}")


def _ext_hook(code, data):
    import msgpack

    if code != _EXT_NDARRAY:
        return msgpack.ExtType(code, data)
    dtype, shape, buf = msgpack.unpackb(data)
    return np.frombuffer(buf, dtype=np.dtype(dtype)).reshape(shape).copy()


def pack(obj) -> bytes:
    import msgpack

    return msgpack.packb(obj, default=_default, use_bin_type=True)


def unpack(data: bytes):
    import msgpack

    return msgpack.unpackb(data, ext_hook=_ext_hook, raw=False, strict_map_key=False)


def check_endpoint(endpoint: str) -> str:
    """Only ipc:// and loopback tcp:// endpoints are allowed."""
    if endpoint.startswith("ipc://"):
        return endpoint
    if endpoint.startswith("tcp://"):
        host = endpoint[len("tcp://") :].rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost", "[::1]"):
            return endpoint
    raise ValueError(f"policy endpoints must be ipc:// or loopback tcp://, got {endpoint!r}")


class PolicyServer:
    """Serve `policy` at `endpoint`, batching requests from several clients into `chunk_batch` calls.

    `start()` runs the loop in a daemon thread (and returns once the socket is bound; `tcp://127.0.0.1:*` picks a
    free port, read it back from `endpoint`); `stop()` ends it. A request
    is a list of (obs, noise) items; items from requests that arrive within `max_wait_ms` of the first are merged
    into batches of at most `max_batch`. `stats` counts requests, items and `chunk_batch` calls. `identity` names the
    served policy (the checkpoint path); clients read it back as `PolicyClient.identity`.

    An item carries its observation (`obs`) or the place (`ref`) of one in the request's `obs` list; the items of one
    `ref` get the same object, so the policy sees them as one observation. The info reply's `shared_obs` tells a
    client that this server reads `ref`.
    """

    def __init__(self, policy, endpoint: str, max_batch: int = 8, max_wait_ms: float = 5.0, identity: str = "") -> None:
        self.policy = policy
        self.identity = str(identity)
        self.endpoint = check_endpoint(endpoint)
        self.max_batch = max(1, int(max_batch))
        self.max_wait_ms = float(max_wait_ms)
        self.stats = {"requests": 0, "items": 0, "batches": 0, "max_batch_seen": 0}
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> PolicyServer:
        self._thread = threading.Thread(target=self._run, name="locoman-policy-server", daemon=True)
        self._thread.start()
        self._ready.wait(10.0)
        if self._error is not None:
            raise RuntimeError(f"policy server failed to start: {self._error}") from self._error
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(10.0)
            self._thread = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _run(self) -> None:
        import zmq

        ctx = zmq.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.setsockopt(zmq.LINGER, 0)
        try:
            sock.bind(self.endpoint)
            self.endpoint = sock.getsockopt_string(zmq.LAST_ENDPOINT)  # resolves tcp://127.0.0.1:*
        except Exception as exc:  # reported by start()
            self._error = exc
            self._ready.set()
            sock.close(0)
            ctx.term()
            return
        self._ready.set()
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        try:
            while not self._stop.is_set():
                if not poller.poll(50):
                    continue
                pending = [sock.recv_multipart()]
                deadline = time.monotonic() + self.max_wait_ms / 1000.0
                while len(pending) < self.max_batch:
                    left = deadline - time.monotonic()
                    if left <= 0 or not poller.poll(max(1, int(left * 1000))):
                        break
                    pending.append(sock.recv_multipart())
                self._serve(sock, pending)
        finally:
            sock.close(0)
            ctx.term()

    def _serve(self, sock, pending) -> None:
        requests = []
        for frames in pending:
            route, payload = frames[:-1], frames[-1]
            try:
                msg = unpack(payload)
            except Exception as exc:
                sock.send_multipart([*route, pack({"ok": False, "error": f"bad message: {exc}"})])
                continue
            requests.append((route, msg))
        work = []  # (request index, item index, obs, noise, want features)
        replies: dict[int, dict] = {}
        for r, (_route, msg) in enumerate(requests):
            op = msg.get("op")
            if op == "info":
                replies[r] = {
                    "ok": True,
                    "noise_shape": list(self.policy.noise_shape),
                    "identity": self.identity,
                    "shared_obs": True,
                }
            elif op == "chunk":
                items, shared = msg.get("items", []), msg.get("obs") or []
                try:
                    observations = [item["obs"] if "obs" in item else shared[item["ref"]] for item in items]
                except (KeyError, IndexError, TypeError) as exc:
                    replies[r] = {"ok": False, "error": f"bad chunk request: {type(exc).__name__}: {exc}"}
                    continue
                replies[r] = {"ok": True, "chunks": [None] * len(items), "features": [None] * len(items)}
                for i, (item, observation) in enumerate(zip(items, observations, strict=True)):
                    work.append((r, i, observation, item.get("noise"), bool(msg.get("features"))))
            else:
                replies[r] = {"ok": False, "error": f"unknown op {op!r}"}
        self.stats["requests"] += len(requests)
        for start in range(0, len(work), self.max_batch):
            batch = work[start : start + self.max_batch]
            try:
                chunks = self.policy.chunk_batch([w[2] for w in batch], [w[3] for w in batch])
                for (r, i, obs, _noise, want), chunk in zip(batch, chunks, strict=True):
                    replies[r]["chunks"][i] = np.asarray(chunk, dtype=np.float32)
                    if want:
                        replies[r]["features"][i] = self.policy.features(obs, chunk)
            except Exception as exc:
                for r, *_ in batch:
                    replies[r] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            self.stats["items"] += len(batch)
            self.stats["batches"] += 1
            self.stats["max_batch_seen"] = max(self.stats["max_batch_seen"], len(batch))
        for r, (route, _msg) in enumerate(requests):
            sock.send_multipart([*route, pack(replies[r])])


class PolicyClient:
    """A `Policy` backed by a `PolicyServer`. One outstanding request per client (REQ socket).

    `chunk_batch` sends an observation object that stands at several places of `obs_list` once (`shared_obs`: the
    server said it reads that form; a server started from older code gets every item with its own copy).
    """

    def __init__(self, endpoint: str, *, timeout_s: float = 300.0, want_features: bool = True) -> None:
        import zmq

        self.endpoint = check_endpoint(endpoint)
        self.want_features = bool(want_features)
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.RCVTIMEO, int(timeout_s * 1000))
        self._sock.setsockopt(zmq.SNDTIMEO, int(timeout_s * 1000))
        self._sock.connect(self.endpoint)
        self._last: tuple[int, dict | None] | None = None
        info = self._call({"op": "info"})
        self.noise_shape = tuple(info["noise_shape"])
        self.identity = str(info.get("identity") or self.endpoint)  # the served policy's name, else the endpoint
        self.shared_obs = bool(info.get("shared_obs"))

    def _call(self, msg: dict) -> dict:
        self._sock.send(pack(msg))
        reply = unpack(self._sock.recv())
        if not reply.get("ok"):
            raise RuntimeError(f"policy server error: {reply.get('error')}")
        return reply

    def chunk_batch(self, obs_list: list[dict], noise_list: list) -> np.ndarray:
        if self.shared_obs:
            place: dict[int, int] = {}
            shared, items = [], []
            for o, n in zip(obs_list, noise_list, strict=True):
                if id(o) not in place:
                    place[id(o)] = len(shared)
                    shared.append(o)
                items.append({"ref": place[id(o)], "noise": _np(n)})
            msg = {"op": "chunk", "obs": shared, "items": items, "features": self.want_features}
        else:
            items = [{"obs": o, "noise": _np(n)} for o, n in zip(obs_list, noise_list, strict=True)]
            msg = {"op": "chunk", "items": items, "features": self.want_features}
        reply = self._call(msg)
        if obs_list:
            self._last = (id(obs_list[-1]), reply["features"][-1])
        return np.stack(reply["chunks"]).astype(np.float32)

    def chunk(self, obs: dict, noise=None) -> np.ndarray:
        return self.chunk_batch([obs], [noise])[0]

    def features(self, obs: dict, chunk: np.ndarray) -> dict | None:
        if self._last is None or self._last[0] != id(obs):
            return None
        return self._last[1]

    def close(self) -> None:
        self._sock.close(0)
        self._ctx.term()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
