"""Intent selection (Q7 C): scoring, the taper, sampled vs fallback branches with fake students (pure + torch)."""

import numpy as np
import pytest

from locomani.locoman.teacher import TeacherConfig
from locomani.locoman.teacher.intent import IntentSelector, score_samples, taper


def test_score_samples():
    intended = np.zeros((10, 66))
    chunks = np.zeros((3, 40, 66))
    chunks[1, :10, :64] = 0.1
    chunks[2, :10, 64:] = 1.0
    chunks[0, 10:, :] = 5.0  # beyond the window: ignored
    score, tok, hand = score_samples(chunks, intended, hand_weight=0.5)
    assert np.allclose(tok, [0.0, 0.1, 0.0]) and np.allclose(hand, [0.0, 0.0, 1.0])
    assert np.allclose(score, [0.0, 0.1, 0.5])


def test_taper_moves_k_plus_one_over_n_plus_one_on_the_grid():
    a, b = np.zeros(66), np.r_[np.full(64, 0.5), 1.0, 1.0]
    steps = [taper(a, b, k, 5) for k in range(5)]
    assert steps[0][64] == pytest.approx(1 / 6) and steps[-1][64] == pytest.approx(5 / 6)
    for s in steps:
        assert np.allclose(s[:64] * 16, np.round(s[:64] * 16)) and s.dtype == np.float32
    assert all(steps[i][0] <= steps[i + 1][0] for i in range(4))


class Student:
    """Chunks = `center` + `spread` * noise; `center` is the intended actions or something far away."""

    noise_shape = (1, 40, 66)

    def __init__(self, center, spread):
        self.center, self.spread, self.batches = np.asarray(center, np.float32), spread, 0

    def chunk_batch(self, obs_list, noise_list):
        self.batches += 1
        return np.stack([self.center + self.spread * np.asarray(n, np.float32).reshape(40, 66) for n in noise_list])


def selector(student, seed=7, **kw):
    pytest.importorskip("torch")
    return IntentSelector(student, TeacherConfig(**kw), obs=lambda: {}, ep_seed=seed)


def test_branches_and_ledger():
    intended = np.zeros((40, 66), np.float32)
    near = selector(Student(intended, 0.01))
    got = near.decide(intended[:10], t=0)
    assert got is not None and got.shape == (10, 66)
    far = selector(Student(intended + 0.5, 0.01))
    assert far.decide(intended[:10], t=0) is None
    assert near.ledger[0]["branch"] == "sampled" and far.ledger[0]["branch"] == "fallback"
    s = near.summary()
    assert (s["decisions"], s["sampled"], s["fallback"], s["sampled_ticks"]) == (1, 1, 0, 10)
    assert near.policy.batches == 1  # one batched call per decision


def test_samples_are_deterministic_per_seed_and_query():
    st = Student(np.zeros((40, 66)), 1.0)
    a, b = selector(st, seed=3), selector(st, seed=3)
    assert np.array_equal(a.samples(4), b.samples(4))
    assert not np.array_equal(a.samples(4), b.samples(4)[::-1])  # the second query differs from the first
    assert not np.array_equal(selector(st, seed=4).samples(4), selector(st, seed=3).samples(4))


def test_verifier_can_refuse_a_close_sample():
    intended = np.zeros((40, 66), np.float32)
    sel = selector(Student(intended, 0.01), verify_rollout=True)
    sel.verifier = lambda sample, want: {"ok": False, "gap_m": 0.2}
    assert sel.decide(intended[:10]) is None
    assert sel.ledger[0]["verify_gap_m"] == 0.2 and sel.ledger[0]["branch"] == "fallback"
