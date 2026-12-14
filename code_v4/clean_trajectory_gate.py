"""Trajectory Quality Gate & Dead-Stall Trimmer for Agent-Guided RSI.

Excises pre-anchor or mid-episode dead-stall hesitation loops from rescued trajectories so GR00T-N1.7
learns crisp, direct causal recovery + manipulation rather than stagnation.
"""
from __future__ import annotations

from typing import Any
import numpy as np


def trim_dead_stalls(
    rec_frames: list[dict[str, Any]],
    max_len_ratio: float = 1.45,
    expected_demo_len: int = 520,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Remove contiguous dead-stall frames while preserving every active transition, grasp, and completion tail."""
    n0 = len(rec_frames)
    if n0 < 60:
        return rec_frames, {'raw_len': n0, 'clean_len': n0, 'removed_stall_frames': 0, 'accepted': n0 >= 30}

    states = np.asarray([f['state43'] for f in rec_frames], dtype=np.float64)
    hands = np.asarray([[f['lhc'], f['rhc']] for f in rec_frames], dtype=np.float64)

    keep = np.ones(n0, dtype=bool)
    win = 16  # 0.32s lookback
    # Never trim first 15 frames or final 35 completion frames
    stall_run = 0
    for t in range(max(15, win), n0 - 35):
        ds = float(np.linalg.norm(states[t] - states[t - win]))
        dh = float(np.max(np.abs(hands[t] - hands[t - win])))
        if ds < 0.048 and dh < 0.06:
            stall_run += 1
            # Keep first 6 frames of a pause for natural continuity, excise excess dead stasis
            if stall_run > 6:
                keep[t] = False
        else:
            stall_run = 0

    cleaned = [fr for i, fr in enumerate(rec_frames) if keep[i]]
    n1 = len(cleaned)
    removed = n0 - n1
    accepted = (n1 >= 40) and (n1 <= int(max_len_ratio * max(expected_demo_len, 420)))
    return cleaned, {
        'raw_len': n0,
        'clean_len': n1,
        'removed_stall_frames': removed,
        'removed_pct': round(100.0 * removed / max(1, n0), 2),
        'accepted': accepted,
    }
