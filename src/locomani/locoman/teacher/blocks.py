"""The old teacher's four repair primitives (legacy `coevodagger/repair_primitives.py`) as blocks on the student's samples.

Each block takes the student's chunks at the current observation (`IntentSelector.samples`, deterministic noise),
builds a (ticks, 66) action array and a per-tick supervision mask from one of them, executes it and leaves the motor
holding where the robot ended. Kept from the legacy code: tokens edited by a block are rounded to the SONIC grid (1/16)
and clipped to +-0.625; `hand_timing` masks the 64 body dimensions; a hand delay or advance supervises only the moved
hands; a block longer than a chunk repeats its last tick (legacy edge padding).

    resample(n)                       the student's sample n as it is (legacy particle_resample, particle_idx = n)
    residual(dims, delta)             sample n with `scale * delta` added to the token dimensions `dims` (legacy
                                      wb_residual; the delta is the caller's, there is no basis file)
    tangent_steer(dx_dy_dyaw)         sample n plus a locomotion direction in token space: the planner's encoded walk
                                      toward (dx, dy) turning dyaw minus its encoded stand, per tick, its norm capped
                                      at `max_norm` (the legacy projector of a learned token manifold is not available)
    hand_timing(side, close_at)       sample n's body tokens, its hand closure for `side` shifted so it crosses 0.5
                                      `close_at` ticks from now (a sample that never closes gets a 10-tick ramp to
                                      closed there); legacy hand_timing with hand_delay_ticks = close_at - crossing

The pure builders (`residual_chunk`, `steer_chunk`, `hand_timing_chunk`) need nothing but numpy.
"""

from __future__ import annotations

import numpy as np

GRID = 16.0
CLIP = 0.625
TOKEN_DIM = 64
HANDS = {"left": [64], "right": [65], "both": [64, 65], "L": [64], "R": [65], "Bi": [64, 65]}


def snap_tokens(tokens) -> np.ndarray:
    """Round to the SONIC v1.1 grid (1/16) and clip to +-0.625 (legacy synthesize_repair_chunk)."""
    return np.clip(np.round(np.asarray(tokens, dtype=np.float64) * GRID) / GRID, -CLIP, CLIP).astype(np.float32)


def pad_to(base, ticks: int) -> np.ndarray:
    base = np.asarray(base, dtype=np.float32)
    if ticks > len(base):
        base = np.pad(base, ((0, ticks - len(base)), (0, 0)), mode="edge")
    return base[:ticks].copy()


def residual_chunk(base, dims, delta, scale: float = 1.0, ticks: int | None = None):
    """(actions, mask): `base` with scale * delta added to token dims `dims`, snapped and clipped. `delta` is a scalar,
    one value per dim, or (ticks, len(dims))."""
    actions = pad_to(base, ticks or len(base))
    dims = np.atleast_1d(np.asarray(dims, dtype=np.int64))
    if dims.size and (dims.min() < 0 or dims.max() >= TOKEN_DIM):
        raise ValueError("residual dims must lie in 0..63")
    delta = np.broadcast_to(np.asarray(delta, dtype=np.float64), (len(actions), len(dims)))
    tokens = actions[:, :TOKEN_DIM].astype(np.float64)
    tokens[:, dims] += float(scale) * delta
    actions[:, :TOKEN_DIM] = snap_tokens(tokens)
    return actions, np.ones_like(actions)


def steer_chunk(base, delta_tokens, scale: float = 1.0, max_norm: float = 1.0):
    """(actions, mask): `base` plus scale * a per-tick token delta whose L2 norm is capped at `max_norm`."""
    actions = pad_to(base, len(delta_tokens))
    delta = np.asarray(delta_tokens, dtype=np.float64) * float(scale)
    norm = np.linalg.norm(delta, axis=1, keepdims=True)
    delta *= np.minimum(1.0, max_norm / np.maximum(norm, 1e-9))
    actions[:, :TOKEN_DIM] = snap_tokens(actions[:, :TOKEN_DIM] + delta)
    return actions, np.ones_like(actions)


def hand_timing_chunk(base, side: str, close_at: int, ticks: int | None = None, ramp: int = 10):
    """(actions, mask): the closure of `side`'s hand(s) shifted so it crosses 0.5 at tick `close_at`; body tokens are
    the base's and unsupervised (mask 0), only the moved hands are supervised."""
    base = np.asarray(base, dtype=np.float32)
    actions = pad_to(base, ticks or len(base))
    n = len(actions)
    mask = np.ones_like(actions)
    mask[:, :TOKEN_DIM] = 0.0
    mask[:, TOKEN_DIM:] = 0.0
    hands = HANDS[side]
    k = np.arange(n)
    for h in hands:
        closing = np.flatnonzero(base[:, h] >= 0.5)
        if len(closing):
            index = np.clip(k - (int(close_at) - int(closing[0])), 0, len(base) - 1)
            actions[:, h] = base[index, h]
        else:  # the sample never closes this hand: ramp to closed, centred on close_at
            ramp_up = np.clip((k - (int(close_at) - ramp // 2)) / max(ramp, 1), 0.0, 1.0)
            actions[:, h] = np.maximum(actions[:, h], ramp_up)
        mask[:, h] = 1.0
    return actions, mask


class Blocks:
    """The four blocks on one takeover: `motor` executes, `intent` samples the student."""

    def __init__(self, motor, intent, *, planner=None):
        self.motor = motor
        self.intent = intent
        self.pe = planner if planner is not None else motor.pe
        self.log: list[dict] = []

    def _sample(self, n: int) -> np.ndarray:
        if self.intent is None:
            raise RuntimeError("blocks need the student's samples (no intent selector)")
        chunks = self.intent.samples(max(self.intent.cfg.n_samples, int(n) + 1))
        return chunks[int(n)]

    def _run(self, name: str, actions, mask, info: dict):
        from locomani.locoman.teacher.motor import Outcome

        t0 = self.motor.k
        self.motor.run_actions(actions, kind="block", masks=mask)
        fell = bool(self.motor.env.check_fall()[0])
        out = Outcome(not fell, "fell" if fell else "", t0, self.motor.k, dict(info, ticks=len(actions), fell=fell))
        self.log.append(dict(name=name, t0=t0, t1=self.motor.k, **info))
        self.motor.calls.append(
            dict(name=f"blocks.{name}", args=info, ok=out.ok, why=out.why, t0=t0, t1=self.motor.k, info={})
        )
        return out

    def resample(self, n: int = 1, *, ticks: int = 40):
        """Execute the student's sample `n` (of the selector's deterministic samples here) for `ticks` ticks."""
        actions = pad_to(self._sample(n), int(ticks))
        return self._run("resample", actions, np.ones_like(actions), dict(n=int(n)))

    def residual(self, dims, delta, *, scale: float = 1.0, ticks: int = 40, n: int = 0):
        """Execute sample `n` with `scale * delta` added to token dims `dims` (snapped to the grid, clipped)."""
        actions, mask = residual_chunk(self._sample(n), dims, delta, scale, int(ticks))
        return self._run(
            "residual", actions, mask, dict(dims=np.atleast_1d(dims).tolist(), scale=float(scale), n=int(n))
        )

    def tangent_steer(self, dx_dy_dyaw=(0.0, 0.0, 0.0), *, scale: float = 1.0, ticks: int = 40, n: int = 0,
                      max_norm: float = 1.0):  # fmt: skip
        """Execute sample `n` steered toward a pelvis-frame displacement (dx, dy, m) and turn (dyaw, rad)."""
        delta = self.steer_delta(dx_dy_dyaw, int(ticks))
        actions, mask = steer_chunk(self._sample(n), delta, scale, max_norm)
        return self._run(
            "tangent_steer",
            actions,
            mask,
            dict(dx_dy_dyaw=[float(v) for v in dx_dy_dyaw], scale=float(scale), n=int(n)),
        )

    def steer_delta(self, dx_dy_dyaw, ticks: int) -> np.ndarray:
        """(ticks, 64): encoded walk toward (dx, dy) turning dyaw minus encoded stand, from the measured state."""
        from locomani.locoman import g1
        from locomani.locoman.teacher.motor import MODE_IDLE, MODE_SLOW_WALK

        me = self.motor
        dx, dy, dyaw = (float(v) for v in dx_dy_dyaw)
        dist = float(np.hypot(dx, dy))
        _pos, quat = me.pelvis()
        q = me.joints()
        q[12:] = me.ref_frame()[2][12:]
        z = float(me.pelvis()[0][2])
        common = dict(base_quat=quat, body_q_mujoco=q, current_pelvis_z=z, face_yaw_delta_rad=dyaw)
        if dist > 1e-3:
            vel = float(np.clip(dist / max(ticks * 0.02, 0.02), 0.1, 0.8))
            walk = self.pe.plan_locomotion(mode=MODE_SLOW_WALK, target_vel=vel, move_dir_local=(dx, dy, 0.0), **common)
        else:
            walk = self.pe.plan_locomotion(mode=MODE_IDLE, target_vel=0.0, **common)
        stand = me._static(g1.calc_heading_quat(quat), q)
        a = np.stack([self.pe.encode_window(walk, k, quat) for k in range(ticks)])
        b = np.stack([self.pe.encode_window(stand, k, quat) for k in range(ticks)])
        return (a - b).astype(np.float64)

    def hand_timing(self, side: str, close_at: int, *, ticks: int = 40, n: int = 0):
        """Execute sample `n` with `side`'s hand closing `close_at` ticks from now (body tokens unsupervised)."""
        actions, mask = hand_timing_chunk(self._sample(n), side, int(close_at), int(ticks))
        return self._run("hand_timing", actions, mask, dict(side=side, close_at=int(close_at), n=int(n)))
