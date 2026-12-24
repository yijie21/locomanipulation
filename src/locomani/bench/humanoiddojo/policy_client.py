"""Unix-socket client for persistent pi05 policy server (predict, KV-cached sample_batch, learn_loss)."""

from __future__ import annotations

import io
import socket
import struct
from typing import Sequence

import numpy as np

from locomani.bench.humanoiddojo.config import ACTION_DIM, ACTION_HORIZON, STATE_DIM

PROTOCOL_VERSION = 1


def send_packet(conn: socket.socket, **payload) -> None:
    buf = io.BytesIO()
    np.savez(buf, **payload)
    raw = buf.getvalue()
    conn.sendall(struct.pack("!Q", len(raw)) + raw)


def recv_packet(conn: socket.socket) -> dict[str, np.ndarray]:
    hdr = _recv_exact(conn, 8)
    size = struct.unpack("!Q", hdr)[0]
    raw = _recv_exact(conn, size)
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        part = conn.recv(remaining)
        if not part:
            raise EOFError("Policy socket closed unexpectedly")
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


class Pi05PolicyClient:
    """Persistent client talking to `policy_server.py` across sequential episodes."""

    def __init__(self, socket_path: str, *, timeout_s: float = 120.0):
        self.socket_path = str(socket_path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(float(timeout_s))
        self._sock.connect(self.socket_path)

    def _call(self, **payload) -> dict[str, np.ndarray]:
        send_packet(self._sock, api_version=np.int64(PROTOCOL_VERSION), **payload)
        resp = recv_packet(self._sock)
        if "error" in resp:
            raise RuntimeError(str(resp["error"].item()))
        return resp

    def health(self) -> dict:
        resp = self._call(op="health")
        return {
            "status": str(resp["status"].item()),
            "checkpoint": str(resp["checkpoint"].item()),
            "action_horizon": int(resp["action_horizon"].item()),
        }

    def predict(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        """Single deterministic student chunk (16, 78) float32 matching official adapters/pi05.py."""
        _validate_obs(rgb, state43)
        resp = self._call(
            op="predict",
            rgb=np.asarray(rgb, dtype=np.uint8),
            state=np.asarray(state43, dtype=np.float32),
            prompt=np.asarray(prompt),
            seed=np.int64(seed),
        )
        out = np.asarray(resp["actions"], dtype=np.float32)
        if out.shape != (ACTION_HORIZON, ACTION_DIM) or not np.isfinite(out).all():
            raise ValueError(f"Invalid pi05 predict output shape/values: {out.shape}")
        return out

    def sample_batch(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, seeds: Sequence[int]) -> np.ndarray:
        """Sample N action chunks (N, 16, 78) via 1x VLM KV-cache + Nx batched action-expert ODE."""
        _validate_obs(rgb, state43)
        seed_arr = np.asarray([int(s) for s in seeds], dtype=np.int64)
        if seed_arr.ndim != 1 or len(seed_arr) < 1:
            raise ValueError("seeds must be a non-empty 1D sequence")
        resp = self._call(
            op="sample_batch",
            rgb=np.asarray(rgb, dtype=np.uint8),
            state=np.asarray(state43, dtype=np.float32),
            prompt=np.asarray(prompt),
            seeds=seed_arr,
        )
        out = np.asarray(resp["actions"], dtype=np.float32)
        if out.shape != (len(seed_arr), ACTION_HORIZON, ACTION_DIM) or not np.isfinite(out).all():
            raise ValueError(f"Invalid pi05 sample_batch output shape/values: {out.shape}")
        return out

    def learn_loss(
        self,
        rgb: np.ndarray,
        state43: np.ndarray,
        prompt: str,
        actions_chunk: np.ndarray,
        seed: int = 0,
    ) -> float:
        """Compute pi05 flow-matching denoising loss on a (16, 78) teacher chunk (real learnability gate)."""
        _validate_obs(rgb, state43)
        acts = np.asarray(actions_chunk, dtype=np.float32)
        if acts.shape != (ACTION_HORIZON, ACTION_DIM) or not np.isfinite(acts).all():
            raise ValueError(f"Expected finite ({ACTION_HORIZON}, {ACTION_DIM}) actions, got {acts.shape}")
        resp = self._call(
            op="learn_loss",
            rgb=np.asarray(rgb, dtype=np.uint8),
            state=np.asarray(state43, dtype=np.float32),
            prompt=np.asarray(prompt),
            actions=acts,
            seed=np.int64(seed),
        )
        loss = float(resp["loss"].item())
        if not np.isfinite(loss):
            raise ValueError(f"Non-finite learn_loss: {loss}")
        return loss

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


def _validate_obs(rgb: np.ndarray, state43: np.ndarray) -> None:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 uint8 RGB, got {rgb.shape} {rgb.dtype}")
    if state43.shape != (STATE_DIM,) or not np.isfinite(state43).all():
        raise ValueError(f"Expected finite ({STATE_DIM},) state, got {state43.shape}")


class MedoidPolicyWrapper:
    """Zero-training Step-0 test-time baseline (`B0_infer`): KV-cached N-sample geometric medoid."""

    def __init__(self, base_client: Pi05PolicyClient, n_samples: int = 8):
        self._base = base_client
        self.n_samples = int(n_samples)

    def predict(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        seeds = [int(seed) + k * 7919 for k in range(self.n_samples)]
        chunks = self._base.sample_batch(rgb, state43, prompt, seeds)
        flat = chunks.reshape(self.n_samples, -1).astype(np.float64)
        dists = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1).sum(axis=1)
        return chunks[int(np.argmin(dists))].copy()

    def sample_batch(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, seeds: Sequence[int]) -> np.ndarray:
        return self._base.sample_batch(rgb, state43, prompt, seeds)

    def learn_loss(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, actions_chunk: np.ndarray, seed: int = 0) -> float:
        return self._base.learn_loss(rgb, state43, prompt, actions_chunk, seed=seed)
