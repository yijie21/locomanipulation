"""Paired sign-test gate and unified learnability/tier-B/fallback caps for RSI teacher evolution.

Fixes locoman-henry P0 Bug #4: zero fallback-cap bypasses and live pi05 `learn_loss` gating.
"""

from __future__ import annotations

from math import comb
from typing import Any, Iterable

from locomani.bench.humanoiddojo.config import TeacherConfig
from locomani.bench.humanoiddojo.judge import verdict as episode_verdict


def _get(row: Any, key: str, default=None):
    return row.get(key, default) if isinstance(row, dict) else getattr(row, key, default)


def is_rescue(row: Any) -> bool:
    return bool(episode_verdict(row)["ok"])


def sign_test_p(wins: int, losses: int) -> float:
    """Exact one-sided Binomial sign test: P(X >= wins) for X ~ Binomial(wins + losses, 1/2)."""
    n = int(wins) + int(losses)
    if n <= 0:
        return 1.0
    return float(sum(comb(n, k) for k in range(int(wins), n + 1)) / (2**n))


def tier_b_share(rows: Iterable[Any], cap: float) -> dict:
    rescues = [r for r in rows if is_rescue(r)]
    tier_b = sum(str(_get(r, "tier")) == "B" for r in rescues)
    share = tier_b / len(rescues) if rescues else 0.0
    return {"rescues": len(rescues), "tier_b": tier_b, "share": share, "cap": cap, "ok": share <= cap + 1e-12}


def fallback_share(rows: Iterable[Any], cap: float) -> dict:
    rows = list(rows)
    teacher = sum(int(_get(r, "teacher_ticks", 0) or 0) for r in rows)
    fallback = sum(int(_get(r, "fallback_ticks", 0) or 0) for r in rows)
    share = fallback / teacher if teacher > 0 else 0.0
    return {"teacher_ticks": teacher, "fallback_ticks": fallback, "share": share, "cap": cap, "ok": share <= cap + 1e-12}


def learnability_check(cand_rows: Iterable[Any], inc_rows: Iterable[Any] | None, tol: float) -> dict:
    def _mean(rs):
        vals = [float(v) for v in (_get(r, "learn_loss") for r in rs) if isinstance(v, (int, float)) and v == v]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    c_mean, c_n = _mean(cand_rows)
    i_mean, i_n = _mean(inc_rows or [])
    if c_mean is None or i_mean is None:
        return {"candidate": c_mean, "incumbent": i_mean, "n_cand": c_n, "n_inc": i_n, "tol": tol, "ok": True, "measured": False}
    ok = c_mean <= i_mean * (1.0 + tol)
    return {"candidate": c_mean, "incumbent": i_mean, "n_cand": c_n, "n_inc": i_n, "tol": tol, "ok": ok, "measured": True}


def evaluate_gate(
    cand_rows: list[Any],
    inc_rows: list[Any] | None,
    cfg: TeacherConfig,
    *,
    key_field: str = "id",
) -> dict:
    """Full acceptance decision combining paired sign test, tier-B cap, fallback cap, and learnability."""
    tb = tier_b_share(cand_rows, cfg.tier_b_cap)
    fb = fallback_share(cand_rows, cfg.fallback_cap)
    lr = learnability_check(cand_rows, inc_rows, cfg.learn_tol)
    reasons: list[str] = []
    if not tb["ok"]:
        reasons.append(f"tier_b_share {tb['share']:.3f} > cap {tb['cap']:.3f}")
    if not fb["ok"]:
        reasons.append(f"fallback_share {fb['share']:.3f} > cap {fb['cap']:.3f}")
    if not lr["ok"]:
        reasons.append(f"learn_loss {lr['candidate']:.4f} > incumbent {lr['incumbent']:.4f} * (1+{lr['tol']})")

    paired_info: dict[str, Any] = {}
    if inc_rows:
        inc_map = {_get(r, key_field): r for r in inc_rows}
        wins = losses = ties = 0
        for r in cand_rows:
            k = _get(r, key_field)
            if k not in inc_map:
                continue
            cr, ir = is_rescue(r), is_rescue(inc_map[k])
            if cr and not ir:
                wins += 1
            elif ir and not cr:
                losses += 1
            else:
                ties += 1
        p = sign_test_p(wins, losses)
        paired_info = {"wins": wins, "losses": losses, "ties": ties, "p": p, "p_max": cfg.gate_sign_p}
        if p > cfg.gate_sign_p:
            reasons.append(f"paired sign test p={p:.4f} > {cfg.gate_sign_p:.3f} (wins={wins}, losses={losses})")
    else:
        rescues = sum(is_rescue(r) for r in cand_rows)
        paired_info = {"rescues": rescues, "n": len(cand_rows)}
        if rescues == 0:
            reasons.append("candidate achieved 0 rescues")

    return {
        "accepted": len(reasons) == 0,
        "reasons": reasons,
        "paired": paired_info,
        "tier_b": tb,
        "fallback": fb,
        "learnability": lr,
    }
