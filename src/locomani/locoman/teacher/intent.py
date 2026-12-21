"""Q7 C: the motor's kinematic reference is only the intent; the executed tokens come from the student's own samples.

`IntentSelector(policy, cfg, obs=..., ep_seed=...)`. At each decision the motor passes the actions it intends for the
coming window ((W, 66): its reference encoded by `PlannerEncoder.encode_window`, and its hand closures). The selector
draws `cfg.n_samples` chunks from the student at the current observation with distinct deterministic noise
(`det_diffusion_noise(ep_seed, [decision, i], noise_shape, "intent")`, one `policy.chunk_batch` call), scores each on
the window's ticks

    score = rms(sample tokens - intended tokens) + cfg.hand_weight * mean|sample hands - intended hands|

and returns the closest sample's first W actions when its score is within `cfg.intent_tol` ("sampled"). Otherwise it
returns None and the motor encodes its reference tick by tick with its own hands ("fallback", counted per tick; the
gate reports its share). With `cfg.verify_rollout` an accepted sample is also rolled out from a snapshot next to the intended
actions (`verifier`, the takeover session's) and refused when the pelvis or a wrist ends more than `cfg.verify_tol`
apart. Every decision goes to `ledger`.

`taper(a_from, a_to, k, n)` is the crossfade used at takeover and at handback: tick k of n moves (k+1)/(n+1) of the
way, tokens snapped back to the SONIC grid.
"""

from __future__ import annotations

import numpy as np

from locomani.locoman.teacher.blocks import snap_tokens

STREAM = "intent"


def score_samples(chunks, intended, hand_weight: float):
    """(score, token distance, hand distance) per sample over the intended window's ticks."""
    chunks = np.asarray(chunks, dtype=np.float64)
    intended = np.asarray(intended, dtype=np.float64)
    w = intended.shape[0]
    tok = np.sqrt(np.mean((chunks[:, :w, :64] - intended[None, :, :64]) ** 2, axis=(1, 2)))
    hand = np.mean(np.abs(chunks[:, :w, 64:66] - intended[None, :, 64:66]), axis=(1, 2))
    return tok + hand_weight * hand, tok, hand


def taper(a_from, a_to, k: int, n: int) -> np.ndarray:
    """Action k (0-based) of an n-tick crossfade from `a_from` to `a_to`."""
    w = (k + 1) / (n + 1)
    a_from = np.asarray(a_from, dtype=np.float32)
    a_to = np.asarray(a_to, dtype=np.float32)
    out = (1.0 - w) * a_from + w * a_to
    out[:64] = snap_tokens(out[:64])
    out[64:] = np.clip(out[64:], 0.0, 1.0)
    return out.astype(np.float32)


class IntentSelector:
    """Picks student samples closest to the motor's intent; `ledger` lists every decision."""

    def __init__(self, policy, cfg, *, obs=None, ep_seed: int = 0, verifier=None, stream: str = STREAM):
        self.policy = policy
        self.cfg = cfg
        self.obs = obs  # () -> the current GR00T observation
        self.ep_seed = int(ep_seed)
        self.verifier = verifier  # (sample (W, 66), intended (W, 66)) -> {"ok", "gap_m"}
        self.stream = stream
        self.queries = 0
        self.ledger: list[dict] = []

    def samples(self, n: int | None = None) -> np.ndarray:
        """(n, 40, 66) student chunks at the current observation, deterministic per (ep_seed, query, i)."""
        from locomani.locoman.snapshot import det_diffusion_noise

        n = int(n or self.cfg.n_samples)
        obs = self.obs()
        noises = [
            det_diffusion_noise(self.ep_seed, [self.queries, i], self.policy.noise_shape, self.stream) for i in range(n)
        ]
        self.queries += 1
        chunks = np.asarray(self.policy.chunk_batch([obs] * n, noises), dtype=np.float32)
        if chunks.shape[1:] != (40, 66) or not np.isfinite(chunks).all():
            raise ValueError(f"policy returned invalid chunks {chunks.shape}")
        return chunks

    def decide(self, intended, *, t: int = 0) -> np.ndarray | None:
        intended = np.asarray(intended, dtype=np.float32)
        chunks = self.samples()
        score, tok, hand = score_samples(chunks, intended, self.cfg.hand_weight)
        best = int(np.argmin(score))
        accepted = bool(score[best] <= self.cfg.intent_tol)
        row = dict(
            t=int(t),
            ticks=int(len(intended)),
            best=best,
            score=round(float(score[best]), 4),
            tok=round(float(tok[best]), 4),
            hand=round(float(hand[best]), 4),
            median=round(float(np.median(score)), 4),
        )
        if accepted and self.cfg.verify_rollout and self.verifier is not None:
            check = self.verifier(chunks[best, : len(intended)], intended)
            row["verify_gap_m"] = round(float(check["gap_m"]), 4)
            accepted = bool(check["ok"])
        row["branch"] = "sampled" if accepted else "fallback"
        self.ledger.append(row)
        return chunks[best, : len(intended)].copy() if accepted else None

    def summary(self) -> dict:
        rows = self.ledger
        sampled = [r for r in rows if r["branch"] == "sampled"]
        return dict(
            decisions=len(rows),
            sampled=len(sampled),
            fallback=len(rows) - len(sampled),
            sampled_ticks=sum(r["ticks"] for r in sampled),
            fallback_ticks=sum(r["ticks"] for r in rows if r["branch"] == "fallback"),
            best_score_mean=round(float(np.mean([r["score"] for r in rows])), 4) if rows else None,
            verified=sum("verify_gap_m" in r for r in rows),
        )
