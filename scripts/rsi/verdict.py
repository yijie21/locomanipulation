"""TODO 56.1 (user 2026-11-27, from main's TODO 54 B6 / B7): the one function that says whether a candidate beat the
incumbent, used by the gate (stage 1, the full pool, the `sync` rule) and the sealed set (the final against the seed).
Before, gate.py and sealed.py each held a copy of the rule and no per-task view.

Input: a tally `t` as gate.tally writes it (`b` wins, `c` losses over the shared starts, the successes, falls and drops
of each arm, `per_task` {task: {n, b, c}}) or two arms' round records ({label: record}, `judge`); and `kind`:
    stage1   the screen on 30 starts: rejected iff net wins b - c <= 0 (the scene gate's rule since TODO 27; main
             rejects on < 0 only -- not changed here)
    gate     the full pool: b - c >= MIN_NET, c <= b / LOSS_SHARE, falls <= fall_limit, drops <= drop_limit, and on a
             family judged by stages no fewer successes than the incumbent (gate rule 2, TODO 33.8; `params` may set
             min_net / loss_share)
    sync     scripts/rsi/alternate.py's non-inferior rule: c <= b
    sealed   the final incumbent against the seed on the sealed pool: the gate's net and loss-share conditions,
             reported (sealed.py judges nothing)
Per task, every kind reports a regression test (`per_task`): the one-sided exact sign test that the candidate is WORSE
on the task (c losses of its b + c discordant pairs), Holm-corrected across the tasks at ALPHA_TASK, and `regress`,
whether that is significant. It is a report, never a reason to reject (user 2026-11-27): the gso families have 10
acceptance starts a task, so after Holm across 20 tasks only a near-total loss on one task could ever show; the
figure is there for the human and the roles to read (gate.json, the ledger's gate rows, the sealed summary).

Output (`decide`): {decision, reasons, per_task {task: {n, b, c, net, p_regress, p_holm, regress}}, b, c, n, net,
p_one_sided}. Pure functions: no files, no loop state.
"""

from __future__ import annotations

from math import comb

MIN_NET = 3  # gate rule 2 (TODO 33.8): the candidate must win at least this many more starts than it loses
LOSS_SHARE = 3  # and lose at most a third of what it wins (c <= b / LOSS_SHARE)
FALL_SHARE = 10  # fall_limit: a family judged by stages, no success yet, may fall on a tenth of the starts it gains
ALPHA_TASK = 0.05  # the per-task regression report's level (Holm across the tasks)


def sign_p(b: int, c: int) -> float:
    """One-sided exact sign (McNemar) p of b wins against c losses: P(X >= b), X ~ Binomial(b + c, 1/2)."""
    n = b + c
    return 1.0 if n == 0 else sum(comb(n, i) for i in range(b, n + 1)) / 2**n


def holm(pvals: dict[str, float], alpha: float) -> dict[str, dict]:
    """Holm's step-down correction: {key: {p, p_holm, reject}}. The smallest p is held against alpha / m, the next
    against alpha / (m - 1), and so on; the first one that fails ends the rejections. `p_holm` is the adjusted p (the
    running maximum of (m - rank) * p, at most 1)."""
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m, out, running, rejecting = len(order), {}, 0.0, True
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * pvals[k])
        running = max(running, adj)
        rejecting = rejecting and pvals[k] <= alpha / (m - i)
        out[k] = dict(p=pvals[k], p_holm=round(running, 6), reject=rejecting)
    return out


def task_of(label: str, rnd: dict | None = None) -> str:
    """A round's task: the record's `task`, else the label without its `_s<seed>` tail."""
    return (rnd or {}).get("task") or label.rsplit("_s", 1)[0]


def rank_ok(r: dict) -> int:
    """A round's rank for the paired comparison without stages: 1 a success, 0 a failure (stage_of ranks a pack or
    place family's rounds 0-4 instead; the gate passes it as `rank`)."""
    return 1 if r["ok"] else 0


def stage_of(r: dict) -> int:
    """A round's progress for the paired comparison (gso_pack_all.md D15, user 2026-11-07): its `stage` (a pack or
    place round, 0-4: none, picked, over the opening, in the container, the goal), else 4 for a success and 0 for a
    failure, so a family without stages is judged on ok / fail as before. Here, not in gate.py, so that try.py and
    reflect.py count a start as the gate does (they counted ok / fail: before a place family's first success every
    comparison read "fixed 0")."""
    st = r.get("stage")
    return int(st) if st is not None else (4 if r["ok"] else 0)


def per_task_counts(cand: dict, inc: dict, keys: list[str], rank=rank_ok) -> dict[str, dict]:
    """{task: {n, b, c}} over `keys`: b the starts the candidate ranks higher on, c lower (`rank`: rank_ok or
    stage_of)."""
    per: dict[str, dict] = {}
    for k in keys:
        v = per.setdefault(task_of(k, inc[k]), dict(n=0, b=0, c=0))
        v["n"] += 1
        v["b"] += rank(cand[k]) > rank(inc[k])
        v["c"] += rank(cand[k]) < rank(inc[k])
    return dict(sorted(per.items()))


def task_tests(per_task: dict, alpha: float = ALPHA_TASK) -> dict:
    """Per task: wins, losses, net, the one-sided exact p that the candidate is WORSE on it (c losses of b + c), the
    Holm-adjusted p across the tasks, and `regress`: significant at `alpha` (False when alpha is None)."""
    pv = {t: sign_p(v["c"], v["b"]) for t, v in per_task.items()}
    h = holm(pv, alpha if alpha is not None else 0.0) if pv else {}
    return {t: dict(n=v.get("n", v["b"] + v["c"]), b=v["b"], c=v["c"], net=v["b"] - v["c"], p_regress=round(pv[t], 6),
                    p_holm=h[t]["p_holm"], regress=bool(alpha is not None and h[t]["reject"]))
            for t, v in sorted(per_task.items())}  # fmt: skip


def counts(cand: dict, inc: dict, keys: list[str] | None = None, rank=rank_ok) -> dict:
    """The pairs of two arms' round records ({label: record}) as a tally: n, b, c, the successes, falls and drops of
    each arm, `p_one_sided` and `per_task` (task_tests). Without stages a win is a success against a failure."""
    keys = sorted(set(cand) & set(inc)) if keys is None else keys
    per = per_task_counts(cand, inc, keys, rank)
    b, c = sum(v["b"] for v in per.values()), sum(v["c"] for v in per.values())
    return dict(n=len(keys), candidate_ok=sum(bool(cand[k]["ok"]) for k in keys),
                incumbent_ok=sum(bool(inc[k]["ok"]) for k in keys), b=b, c=c, p_one_sided=round(sign_p(b, c), 5),
                candidate_fell=sum(bool(cand[k].get("fell")) for k in keys),
                incumbent_fell=sum(bool(inc[k].get("fell")) for k in keys),
                candidate_dropped=sum(bool(cand[k].get("dropped")) for k in keys),
                incumbent_dropped=sum(bool(inc[k].get("dropped")) for k in keys),
                per_task=task_tests(per))  # fmt: skip


def gained(t: dict) -> int:
    """What a candidate shows against an incumbent with no success: its successes; on a family judged by stages (the
    tally's `stage`, gate.stage_tally) the starts it gets further on (`b`). Such a family has no success until a start
    completes the whole chain, so a share of the successes was 0 and the limits below stayed at the empty seed's 0 + 1
    for every package that picks anything up. Without stages b is the successes, so nothing changes there."""
    return t["b"] if t.get("stage") else t["candidate_ok"]


def drop_limit(t: dict) -> int:
    """The most drops a candidate may have on the pool: the incumbent's + 1, or, against an incumbent with no success,
    half of what the candidate gained (`gained`: its successes, by stages the starts it gets further on) when that is
    more (user 2026-10-18)."""
    limit = t["incumbent_dropped"] + 1
    return max(limit, gained(t) // 2) if t["incumbent_ok"] == 0 else limit


def fall_limit(t: dict) -> int:
    """The most falls a candidate may have on the pool: the incumbent's + 1. A family judged by stages, against an
    incumbent with no success: a tenth (FALL_SHARE) of the starts the candidate gets further on when that is more --
    a package that does nothing never falls, and the first one that walks with a load does. Families without stages
    keep the + 1 (their first packages passed it)."""
    limit = t["incumbent_fell"] + 1
    return max(limit, gained(t) // FALL_SHARE) if t["incumbent_ok"] == 0 and t.get("stage") else limit


def decide(t: dict, kind: str = "gate", params: dict | None = None) -> dict:
    """The verdict on a tally `t` of `kind` (module docstring). `reasons` is empty when it is accepted; `per_task` is
    the regression report (task_tests), which never adds a reason."""
    params = params or {}
    b, c = t["b"], t["c"]
    net = b - c
    p = t.get("p_one_sided")
    p = sign_p(b, c) if p is None else p
    per = t.get("per_task") or {}
    reported = bool(per) and "p_regress" in next(iter(per.values()))  # gate.tally already ran task_tests
    tasks = per if reported else task_tests(per, params.get("alpha_task", ALPHA_TASK))
    why: list[str] = []
    if kind == "stage1":
        if net <= 0:
            why.append(f"stage 1: net wins {net} <= 0 on {t.get('n', b + c)} pairs")
    elif kind == "sync":
        if c > b:
            why.append(f"losses {c} > wins {b}")
    else:  # gate, sealed: the scene rule
        floor, share = int(params.get("min_net", MIN_NET)), int(params.get("loss_share", LOSS_SHARE))
        if net < floor:
            why.append(f"net wins {net} < {floor}")
        if c * share > b:
            why.append(f"losses {c} > wins {b} / {share}")
        if kind == "gate":
            if t["candidate_fell"] > fall_limit(t):
                falls = fall_limit(t)
                cap = f"{t['incumbent_fell']} + 1" if falls == t["incumbent_fell"] + 1 else str(falls)
                why.append(f"falls {t['candidate_fell']} > {cap}")
            if t["candidate_dropped"] > drop_limit(t):
                why.append(f"drops {t['candidate_dropped']} > {drop_limit(t)}")
            # by stages a package can win starts it carries further and lose ones it used to complete: what the stops
            # and the sealed pool count must not go down
            if t.get("stage") and t["candidate_ok"] < t["incumbent_ok"]:
                why.append(f"successes {t['candidate_ok']} < the incumbent's {t['incumbent_ok']}")
    return dict(decision=not why, reasons=why, per_task=tasks, b=b, c=c, n=t.get("n", b + c), net=net, p_one_sided=p)


def judge(cand: dict, inc: dict, kind: str = "gate", params: dict | None = None, rank=rank_ok) -> dict:
    """`decide` on the pairs of two arms' round records."""
    return decide(counts(cand, inc, rank=rank), kind, params)
