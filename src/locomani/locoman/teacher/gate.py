"""The teacher's gate (decision Q17 B): pure functions over `TakeoverResult`-like rows.

A row is a dict or an object with `success`, `teacher_ticks`, `fallback_ticks`, `tier`, `error`, and for pairing an
`id` (the bench's episode id; `key=` picks another field) and a `task` (`exempt_tasks` match it, or the id's task
part before `/P/`, `/A/`, `/S/`). `learn_loss` is optional.

    rescue          success with at least one teacher tick and no error (the bench's `judge.verdict` ok)
    rescue_rate     rescues / rows
    tier_b_share    tier-B rescues / rescues, capped by `tier_b_cap` (30 %)
    fallback_share  fallback ticks / teacher ticks over the rows whose task is not exempt, capped by `fallback_cap` (20 %)
    learnability    the candidate's mean learn_loss is not above the incumbent's by more than `gate_learn_tol` (relative);
                    passes when either side has no measurement
    paired          candidate vs incumbent over the ids both have: wins (rescued only by the candidate), losses, ties,
                    the one-sided sign-test p = P(Binomial(wins + losses, 1/2) >= wins)
    verdict         all of the above with reasons: the candidate passes when its caps and learnability hold and, with an
                    incumbent, the paired sign test gives p <= `gate_sign_p` (without one: at least one rescue)
"""

from __future__ import annotations

from math import comb

TIERS = ("A", "B", "none")


def _get(row, name, default=None):
    return row.get(name, default) if isinstance(row, dict) else getattr(row, name, default)


def is_rescue(row) -> bool:
    return bool(_get(row, "success")) and int(_get(row, "teacher_ticks") or 0) > 0 and not _get(row, "error")


def task_of(row) -> str:
    task = _get(row, "task")
    if task:
        return str(task)
    eid = str(_get(row, "id") or "")
    for tag in ("/P/", "/A/", "/S/"):
        if tag in eid:
            return eid.split(tag)[0]
    return eid


def rescue_rate(rows) -> dict:
    rows = list(rows)
    rescued = sum(is_rescue(r) for r in rows)
    return dict(n=len(rows), rescued=rescued, rate=rescued / len(rows) if rows else 0.0)


def tier_b_share(rows, cap: float) -> dict:
    rescues = [r for r in rows if is_rescue(r)]
    tier_b = sum(str(_get(r, "tier")) == "B" for r in rescues)
    share = tier_b / len(rescues) if rescues else 0.0
    return dict(rescues=len(rescues), tier_b=tier_b, share=share, cap=cap, ok=share <= cap + 1e-12)


def fallback_share(rows, cap: float, exempt_tasks=()) -> dict:
    rows, exempt = list(rows), set(exempt_tasks)
    counted = [r for r in rows if task_of(r) not in exempt]
    teacher = sum(int(_get(r, "teacher_ticks") or 0) for r in counted)
    fallback = sum(int(_get(r, "fallback_ticks") or 0) for r in counted)
    share = fallback / teacher if teacher else 0.0
    return dict(
        teacher_ticks=teacher,
        fallback_ticks=fallback,
        share=share,
        cap=cap,
        exempt_rows=len(rows) - len(counted),
        ok=share <= cap + 1e-12,
    )


def _mean_loss(rows):
    vals = [float(v) for v in (_get(r, "learn_loss") for r in rows) if isinstance(v, int | float) and v == v]
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def learnability(cand_rows, inc_rows, tol: float) -> dict:
    cand, nc = _mean_loss(cand_rows)
    inc, ni = _mean_loss(inc_rows or [])
    if cand is None or inc is None:
        return dict(candidate=cand, incumbent=inc, n_candidate=nc, n_incumbent=ni, tol=tol, ok=True, measured=False)
    limit = inc + tol * abs(inc)
    return dict(candidate=cand, incumbent=inc, n_candidate=nc, n_incumbent=ni, tol=tol, ok=cand <= limit, measured=True)


def sign_test_p(wins: int, losses: int) -> float:
    """One-sided sign test: P(X >= wins) for X ~ Binomial(wins + losses, 1/2); 1.0 without a decided pair."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


def paired(cand_rows, inc_rows, key: str = "id") -> dict:
    cand = {_get(r, key): r for r in cand_rows}
    inc = {_get(r, key): r for r in inc_rows}
    ids = sorted((k for k in cand if k in inc), key=str)
    wins = sum(is_rescue(cand[k]) and not is_rescue(inc[k]) for k in ids)
    losses = sum(is_rescue(inc[k]) and not is_rescue(cand[k]) for k in ids)
    return dict(
        n=len(ids),
        wins=wins,
        losses=losses,
        ties=len(ids) - wins - losses,
        net=wins - losses,
        p=sign_test_p(wins, losses),
        unpaired_candidate=len(cand) - len(ids),
        unpaired_incumbent=len(inc) - len(ids),
    )


def verdict(cand_rows, inc_rows=None, cfg=None, *, key: str = "id") -> dict:
    """The gate's decision on a candidate's rows (and the incumbent's on the same ids). `cfg` is a TeacherConfig
    (its caps, exempt tasks, gate_learn_tol, gate_sign_p); None uses the defaults."""
    if cfg is None:
        from locomani.locoman.teacher.config import TeacherConfig

        cfg = TeacherConfig()
    cand_rows = list(cand_rows)
    inc_rows = None if inc_rows is None else list(inc_rows)
    out = dict(
        rescue=rescue_rate(cand_rows),
        tier_b=tier_b_share(cand_rows, cfg.tier_b_cap),
        fallback=fallback_share(cand_rows, cfg.fallback_cap, cfg.exempt_tasks),
        learnability=learnability(cand_rows, inc_rows, cfg.gate_learn_tol),
    )
    reasons = []
    if inc_rows is None:
        out["paired"] = None
        if out["rescue"]["rescued"] == 0:
            reasons.append("no rescue")
    else:
        out["incumbent_rescue"] = rescue_rate(inc_rows)
        out["paired"] = pr = paired(cand_rows, inc_rows, key=key)
        if pr["n"] == 0:
            reasons.append("no paired ids")
        elif pr["p"] > cfg.gate_sign_p:
            reasons.append(
                f"paired sign test p={pr['p']:.3f} > {cfg.gate_sign_p} (wins {pr['wins']}, losses {pr['losses']})"
            )
    if not out["tier_b"]["ok"]:
        reasons.append(f"tier-B share {out['tier_b']['share']:.2f} > cap {cfg.tier_b_cap}")
    if not out["fallback"]["ok"]:
        reasons.append(f"fallback share {out['fallback']['share']:.2f} > cap {cfg.fallback_cap}")
    if not out["learnability"]["ok"]:
        lr = out["learnability"]
        reasons.append(
            f"learn_loss {lr['candidate']:.4f} > incumbent {lr['incumbent']:.4f} (+{cfg.gate_learn_tol:.0%})"
        )
    out["reasons"] = reasons
    out["pass"] = not reasons
    return out
