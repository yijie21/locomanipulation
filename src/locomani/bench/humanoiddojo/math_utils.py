"""Pure NumPy geometry, quaternion, SONIC FSQ grid, and deterministic noise helpers."""

from __future__ import annotations

import hashlib

import numpy as np

from locomani.bench.humanoiddojo.config import ACTION_DIM, ACTION_HORIZON, TOKEN_DIM

FSQ_STEP = 1.0 / 16.0  # SONIC 64D FSQ quantization grid spacing


def quat_normalize(q) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_conj(q) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    out = arr.copy()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_mul(a, b) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_slerp(q0, q1, alpha: float) -> np.ndarray:
    a = quat_normalize(q0)
    b = quat_normalize(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - alpha) * a + alpha * b)
    theta = float(np.arccos(np.clip(dot, -1.0, 1.0)))
    s = float(np.sin(theta))
    return quat_normalize((np.sin((1.0 - alpha) * theta) * a + np.sin(alpha * theta) * b) / s)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def yaw_of(q) -> float:
    w, x, y, z = quat_normalize(q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def pelvis_up_cos_and_tilt_deg(q) -> tuple[float, float]:
    """Cosine of pelvis +z axis with world +z (matches HumanoidDojo fall_up_cos) and tilt in degrees."""
    up_cos = float(np.clip(quat_to_mat(q)[2, 2], -1.0, 1.0))
    return up_cos, float(np.degrees(np.arccos(up_cos)))


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def rot_z(yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def minjerk(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)


def snap_tokens(tokens64: np.ndarray) -> np.ndarray:
    """Snap 64D SONIC FSQ latent tokens onto the nearest 1/16 grid point."""
    arr = np.asarray(tokens64, dtype=np.float32)
    return (np.round(arr / FSQ_STEP) * FSQ_STEP).astype(np.float32)


def taper_action(a_from: np.ndarray, a_to: np.ndarray, step_idx: int, total_steps: int, *, snap: bool = True) -> np.ndarray:
    """Step `step_idx` (0-based) of a `total_steps`-tick linear crossfade for 78D SONIC+Dex3 actions."""
    w = float(step_idx + 1) / float(total_steps + 1)
    out = (1.0 - w) * np.asarray(a_from, dtype=np.float32) + w * np.asarray(a_to, dtype=np.float32)
    if out.shape != (ACTION_DIM,):
        raise ValueError(f"Expected ({ACTION_DIM},) action, got {out.shape}")
    if snap:
        out[:TOKEN_DIM] = snap_tokens(out[:TOKEN_DIM])
    return out.astype(np.float32)


def det_sample_seed(ep_seed: int, stream: str, *indices: int) -> int:
    """Deterministic 63-bit RNG seed for reproducible student/intent diffusion sampling."""
    payload = "|".join([str(int(ep_seed)), stream, *(str(int(i)) for i in indices)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def det_diffusion_noise(
    ep_seed: int,
    stream: str,
    *indices: int,
    shape: tuple[int, int] = (ACTION_HORIZON, 80),
) -> np.ndarray:
    """Deterministic float32 Gaussian diffusion noise matching adapters/pi05.py's default_rng contract."""
    seed = det_sample_seed(ep_seed, stream, *indices)
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
