"""Repair-block builders: SONIC grid snapping, clipping, masks, hand timing; Blocks with a fake motor (pure)."""

import numpy as np
import pytest

from locomani.locoman.teacher import blocks


def base(ticks=40, close_at=None):
    a = np.zeros((ticks, 66), np.float32)
    a[:, :64] = 0.125
    if close_at is not None:
        a[close_at:, 64:] = 1.0
    return a


def test_snap_tokens_grid_and_clip():
    out = blocks.snap_tokens([0.03, 0.04, -0.9, 0.9])
    assert np.allclose(out, [0.0625 * 0, 0.0625, -0.625, 0.625])
    assert np.allclose(out * 16, np.round(out * 16))


def test_residual_chunk():
    acts, mask = blocks.residual_chunk(base(), [0, 5], 0.1, scale=2.0, ticks=50)
    assert acts.shape == (50, 66) and mask.shape == (50, 66) and mask.all()
    assert np.allclose(acts[:, 0], 0.3125) and np.allclose(acts[:, 5], 0.3125) and np.allclose(acts[:, 1], 0.125)
    assert np.allclose(acts[:, 64:], 0.0)
    with pytest.raises(ValueError):
        blocks.residual_chunk(base(), [64], 0.1)


def test_steer_chunk_caps_the_norm():
    delta = np.zeros((40, 64))
    delta[:, 0] = 10.0
    acts, _ = blocks.steer_chunk(base(), delta, max_norm=0.25)
    assert np.allclose(acts[:, 0], 0.375)
    assert np.allclose(acts[:, 1:64], 0.125)


def test_hand_timing_shifts_the_closure_and_masks_the_body():
    acts, mask = blocks.hand_timing_chunk(base(close_at=20), "left", close_at=5)
    assert acts[4, 64] == 0.0 and acts[5, 64] == 1.0
    assert np.allclose(acts[:, 65], base(close_at=20)[:, 65])
    assert mask[:, :64].sum() == 0 and mask[:, 64].all() and mask[:, 65].sum() == 0
    acts, mask = blocks.hand_timing_chunk(base(), "both", close_at=20, ramp=10)
    assert acts[10, 64] == 0.0 and acts[20, 65] == pytest.approx(0.5) and acts[30, 64] == 1.0
    assert mask[:, 64:].all()


class FakeEnv:
    def check_fall(self):
        return False, ""


class FakeMotor:
    pe = None

    def __init__(self):
        self.ran, self.calls, self.k, self.env = [], [], 0, FakeEnv()

    def run_actions(self, actions, kind, masks=None):
        self.ran.append((np.asarray(actions), kind, masks))
        self.k += len(actions)


class FakeIntent:
    class cfg:
        n_samples = 4

    def samples(self, n=None):
        out = np.stack([base(close_at=30) for _ in range(n or 4)])
        out[1, :, 0] = 0.25
        return out


def test_blocks_run_through_the_motor():
    m = FakeMotor()
    b = blocks.Blocks(m, FakeIntent())
    b.resample(1, ticks=30)
    acts, kind, _ = m.ran[-1]
    assert kind == "block" and acts.shape == (30, 66) and np.allclose(acts[:, 0], 0.25)
    b.residual([3], 0.0625, ticks=40)
    assert np.allclose(m.ran[-1][0][:, 3], 0.1875)
    b.hand_timing("right", 10, ticks=40)
    acts, _, masks = m.ran[-1]
    assert acts[9, 65] == 0.0 and acts[10, 65] == 1.0 and masks[:, 65].all() and masks[:, :64].sum() == 0
    assert [c["name"] for c in m.calls] == ["blocks.resample", "blocks.residual", "blocks.hand_timing"]
    assert [x["name"] for x in b.log] == ["resample", "residual", "hand_timing"] and b.log[-1]["t0"] == 70
