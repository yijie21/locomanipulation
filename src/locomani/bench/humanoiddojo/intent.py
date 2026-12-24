"""Student-aligned IntentSelector using KV-cached pi05 batched sampling (fixes P0 Bugs #2 & #4).

At each decision boundary the teacher provides its intended 78D action window `(W, 78)` (64D SONIC token
+ 7D left Dex3 + 7D right Dex3). `IntentSelector` queries `policy.sample_batch` ONCE (1x VLM KV-cache +
N parallel Action Expert ODE runs), scores every candidate against the intended window, and either selects
the closest in-distribution student chunk (`sampled`) or falls back to the direct reference (`fallback`).
Every fallback tick is accounted for with zero bypasses.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from locomani.bench.humanoiddojo.config import ACTION_DIM, ACTION_HORIZON, TOKEN_DIM, TeacherConfig
from locomani.bench.humanoiddojo.math_utils import det_sample_seed

INTENT_STREAM = "intent"


def score_chunks(chunks: np.ndarray, intended: np.ndarray, hand_weight: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (total_score, token_rms, hand_mae) for each sample in `chunks` (N, H, 78) vs `intended` (W, 78)."""
    ch = np.asarray(chunks, dtype=np.float64)
    ref = np.asarray(intended, dtype=np.float64)
    w = ref.shape[0]
    if ch.ndim != 3 or ch.shape[2] != ACTION_DIM or ref.shape != (w, ACTION_DIM):
        raise ValueError(f"Shape mismatch: chunks={ch.shape}, intended={ref.shape}")
    if w > ch.shape[1]:
        raise ValueError(f"Window {w} exceeds policy action horizon {ch.shape[1]}")
    tok_rms = np.sqrt(np.mean((ch[:, :w, :TOKEN_DIM] - ref[None, :, :TOKEN_DIM]) ** 2, axis=(1, 2)))
    hand_mae = np.mean(np.abs(ch[:, :w, TOKEN_DIM:] - ref[None, :, TOKEN_DIM:]), axis=(1, 2))
    return tok_rms + float(hand_weight) * hand_mae, tok_rms, hand_mae


class IntentSelector:
    """Selects closest in-distribution pi05 sample matching teacher intent; records complete ledger."""

    def __init__(
        self,
        policy: Any,
        cfg: TeacherConfig,
        *,
        obs_fn: Callable[[], tuple[np.ndarray, np.ndarray, str]],
        ep_seed: int,
        verifier: Callable[[np.ndarray, np.ndarray], dict] | None = None,
    ):
        self.policy = policy
        self.cfg = cfg
        self.obs_fn = obs_fn
        self.ep_seed = int(ep_seed)
        self.verifier = verifier
        self.queries = 0
        self.ledger: list[dict] = []

    def sample_candidates(self, n_samples: int | None = None) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, str]]:
        n = int(n_samples or self.cfg.n_samples)
        rgb, state43, prompt = self.obs_fn()
        seeds = [det_sample_seed(self.ep_seed, INTENT_STREAM, self.queries, i) for i in range(n)]
        self.queries += 1
        chunks = np.asarray(self.policy.sample_batch(rgb, state43, prompt, seeds), dtype=np.float32)
        if chunks.shape != (n, ACTION_HORIZON, ACTION_DIM) or not np.isfinite(chunks).all():
            raise ValueError(f"Invalid policy sample_batch output {chunks.shape}")
        return chunks, (rgb, state43, prompt)

    def decide(self, intended: np.ndarray, *, t: int = 0) -> tuple[np.ndarray | None, dict]:
        """Return `(selected_window_or_None, decision_row)`."""
        ref = np.asarray(intended, dtype=np.float32)
        w = int(ref.shape[0])
        if self.policy is None or w > ACTION_HORIZON:
            row = {"t": int(t), "ticks": w, "branch": "fallback", "reason": "no_policy_or_window"}
            self.ledger.append(row)
            return None, row

        chunks, _ = self.sample_candidates()
        scores, tok_rms, hand_mae = score_chunks(chunks, ref, self.cfg.hand_weight)
        best = int(np.argmin(scores))
        accepted = bool(scores[best] <= self.cfg.intent_tol)
        row: dict[str, Any] = {
            "t": int(t),
            "ticks": w,
            "best": best,
            "score": round(float(scores[best]), 4),
            "tok_rms": round(float(tok_rms[best]), 4),
            "hand_mae": round(float(hand_mae[best]), 4),
            "median": round(float(np.median(scores)), 4),
        }
        if accepted and self.cfg.verify_rollout and self.verifier is not None:
            chk = self.verifier(chunks[best, :w], ref)
            row["verify_gap_m"] = round(float(chk.get("gap_m", 0.0)), 4)
            accepted = bool(chk.get("ok", False))
        row["branch"] = "sampled" if accepted else "fallback"
        self.ledger.append(row)
        return (chunks[best, :w].copy() if accepted else None), row
