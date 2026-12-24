"""Modality-wise WiSE-FT weight merging for dense OpenPI pi0.5 checkpoints.

Interpolates `(1 - alpha) * base + alpha * tuned` per modality (`vlm`, `vision`, `action_expert`)
to retain prior manipulation capability while absorbing CoEvoDAgger correction updates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def classify_pi05_param(flat_key: str) -> str:
    """Classify a flattened '/' parameter path in dense OpenPI pi0.5 into modality bucket."""
    if flat_key.startswith("PaliGemma/img/") or "/img/" in flat_key:
        return "vision"
    if (
        flat_key.startswith(("action_in_proj/", "action_out_proj/", "time_mlp_in/", "time_mlp_out/", "state_proj/"))
        or "_1/" in flat_key
        or flat_key.endswith("_1")
    ):
        return "action_expert"
    return "vlm"


def flatten_tree(tree: dict[str, Any], prefix: str = "") -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for k, v in tree.items():
        path = f"{prefix}/{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(flatten_tree(v, path))
        else:
            out[path] = np.asarray(v)
    return out


def unflatten_tree(flat: dict[str, np.ndarray]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for path, val in flat.items():
        cur = root
        parts = path.split("/")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = val
    return root


def merge_pi05_wise_ft(
    base_params: dict[str, Any],
    tuned_params: dict[str, Any],
    *,
    alpha_vlm: float = 0.85,
    alpha_vision: float = 0.50,
    alpha_action: float = 0.55,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Return `(merged_pure_dict, counts_by_modality)` interpolating base and tuned dense pi0.5 trees."""
    alphas = {"vlm": float(alpha_vlm), "vision": float(alpha_vision), "action_expert": float(alpha_action)}
    for name, val in alphas.items():
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"alpha_{name} must be in [0, 1], got {val}")

    flat_base = flatten_tree(base_params)
    flat_tuned = flatten_tree(tuned_params)
    if flat_base.keys() != flat_tuned.keys():
        extra = sorted(flat_tuned.keys() - flat_base.keys())[:5]
        missing = sorted(flat_base.keys() - flat_tuned.keys())[:5]
        raise ValueError(f"Parameter key mismatch: extra={extra}, missing={missing}")

    merged: dict[str, np.ndarray] = {}
    counts = {"vlm": 0, "vision": 0, "action_expert": 0}
    for k, w0 in flat_base.items():
        w1 = flat_tuned[k]
        if w0.shape != w1.shape:
            raise ValueError(f"Shape mismatch at {k}: {w0.shape} vs {w1.shape}")
        mod = classify_pi05_param(k)
        counts[mod] += 1
        a = alphas[mod]
        if np.issubdtype(w0.dtype, np.floating):
            val = (1.0 - a) * w0.astype(np.float32) + a * w1.astype(np.float32)
            merged[k] = val.astype(w0.dtype)
        else:
            merged[k] = w1.copy()
    return unflatten_tree(merged), counts


def merge_orbax_checkpoints(
    base_ckpt: Path,
    tuned_ckpt: Path,
    out_ckpt: Path,
    *,
    alpha_vlm: float = 0.85,
    alpha_vision: float = 0.50,
    alpha_action: float = 0.55,
) -> dict[str, Any]:
    """Merge two dense OpenPI Orbax checkpoints on disk and copy tuned norm_stats assets."""
    import shutil

    import jax.numpy as jnp
    import orbax.checkpoint as ocp
    from openpi.models import model as _model

    base_p = _model.restore_params(Path(base_ckpt) / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    tuned_p = _model.restore_params(Path(tuned_ckpt) / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    merged, counts = merge_pi05_wise_ft(
        base_p, tuned_p, alpha_vlm=alpha_vlm, alpha_vision=alpha_vision, alpha_action=alpha_action
    )
    out_ckpt = Path(out_ckpt).resolve()
    if out_ckpt.exists():
        shutil.rmtree(out_ckpt)
    out_ckpt.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as ckptr:
        ckptr.save(out_ckpt / "params", {"params": merged})
    shutil.copytree(Path(tuned_ckpt) / "assets", out_ckpt / "assets")
    return {"out_ckpt": str(out_ckpt), "counts": counts}
