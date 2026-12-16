"""TODO 54 (review 2026-11-25, flow.md F6/F9, acceptance.md F2, verify.md 6 and 8): the one function that says whether
a candidate beat the incumbent, used by the check half (loop.check_candidate), the gate (gate.py, stage 1 and the
full pool) and the sealed set (sealed.confirm). Before, the three held three copies of the rule and the per-task rule
was a fixed "a task net <= -2 rejects" that is far too loose where a task flips half its starts (the faucet) and never
binds where nothing flips (oven, door).

Input: paired outcomes by start (`counts`: records of the candidate and the incumbent, task by the record or the label)
or the tally dict the gate already writes (`b`, `c`, `per_task`, falls and drops); and the family's parameters
(`params`):
    p_max        the sign test's one-sided p on all pairs must not exceed it (the SIMPLE, LML, BiGym, Arena families);
                 None: the scene rule (net >= min_net and c <= b / loss_share)
    min_net      scene families only: with p_max set it can never bind (the smallest p <= 0.05 tally is 5:0)
    loss_share   scene families only
    alpha_task   per-task regression test: a task rejects the candidate when its one-sided exact sign test on that
                 task's discordant pairs (losses c of b + c, more than half) is significant after the Holm correction
                 across the tasks, at this level (0.05 gate and sealed, 0.10 check half); None: no per-task rule
    check_min_net  the check half's net floor (1: it must win more than it loses)
    check_alpha  the check half sends only when the one-sided sign test on its pairs is at most this (0.10 on the
                 benchmarks; None: the net floor alone). 60 starts flip 8-17 % between two runs of one code, so a net of
                 4 is noise (simple_art_r3 iteration 1: 6:2 sent, 8:11 at the gate); 4:0 (p .0625) is sent, 6:2 (p .145)
                 is not, 13:2 and 19:5 (both accepted later) are.
    teacher_caps the LocoMan teacher families (spec Q17 B; gate.gate_params forwards the family's caps.teacher_caps):
                 {tier_b_cap 0.30, fallback_cap 0.20, exempt [task keys], learn_tol 0.05}. At the gate (and the sealed
                 set, when its params carry them) the candidate also fails when its whole-episode takeovers (tier B)
                 are more than tier_b_cap of its rescues, its directly encoded (fallback) tokens more than fallback_cap
                 of its teacher ticks (the exempt tasks not counted; BC2 under spec Q13 A, none since 2026-12-16), or
                 its mean learnability loss is more than learn_tol (relative) above the incumbent's. The arithmetic is
                 locomani.locoman.teacher.gate's, written again here because the loop's python does not import locomani
                 (a test holds the two equal).
                 Without teacher_caps nothing of this runs, and `counts` adds its `teacher` key only when a record
                 carries a `teacher` dict (bench_locoman.to_round): every other family's tally and verdict are as before.
Output (`decide`): {decision, reasons, per_task (n, b, c, net, p_regress, p_holm, regress), b, c, n, net,
p_one_sided} (+ `teacher` under teacher_caps). `kind`: "stage1" (rejects only on net < 0), "check", "gate", "sealed".
"""

from __future__ import annotations

from math import comb

LOSS_SHARE = 3
MIN_NET = 3
TEACHER_CAPS = dict(tier_b_cap=0.30, fallback_cap=0.20, exempt=(), learn_tol=0.05)  # spec Q17 B (TeacherConfig's)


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
    return (rnd or {}).get("task") or label.rsplit("_s", 1)[0]


def counts(cand: dict, inc: dict, keys: list[str] | None = None) -> dict:
    """The pairs of two arms' round records ({label: record}) as the tally core: n, b (the candidate wins), c (the
    candidate loses), the successes, falls and drops of each arm, and `per_task` {task: {n, b, c}}."""
    keys = sorted(set(cand) & set(inc)) if keys is None else keys
    per: dict[str, dict] = {}
    for k in keys:
        v = per.setdefault(task_of(k, inc[k]), dict(n=0, b=0, c=0))
        v["n"] += 1
        v["b"] += bool(cand[k]["ok"] and not inc[k]["ok"])
        v["c"] += bool(inc[k]["ok"] and not cand[k]["ok"])
    b, c = sum(v["b"] for v in per.values()), sum(v["c"] for v in per.values())
    return dict(n=len(keys), candidate_ok=sum(bool(cand[k]["ok"]) for k in keys),
                incumbent_ok=sum(bool(inc[k]["ok"]) for k in keys), b=b, c=c, p_one_sided=round(sign_p(b, c), 5),
                candidate_fell=sum(bool(cand[k].get("fell")) for k in keys),
                incumbent_fell=sum(bool(inc[k].get("fell")) for k in keys),
                candidate_dropped=sum(bool(cand[k].get("dropped")) for k in keys),
                incumbent_dropped=sum(bool(inc[k].get("dropped")) for k in keys),
                per_task=dict(sorted(per.items()))) | _teacher_key(cand, inc, keys)  # fmt: skip


def _num(x) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _teacher_key(cand: dict, inc: dict, keys: list[str]) -> dict:
    t = teacher_counts(cand, inc, keys)
    return {} if t is None else {"teacher": t}


def teacher_counts(cand: dict, inc: dict, keys: list[str]) -> dict | None:
    """The LocoMan teacher's account of the pairs (spec Q17 B), per task and arm: rounds, rescues (ok rounds), tier-B
    rescues, the teacher and fallback ticks of all its rounds, and the learnability losses measured (sum, count). None
    when no record carries a `teacher` dict (every other family)."""
    if not any(isinstance(arm[k].get("teacher"), dict) for arm in (cand, inc) for k in keys):
        return None
    per: dict[str, dict] = {}
    for k in keys:
        task = task_of(k, inc[k])
        for arm, recs in (("candidate", cand), ("incumbent", inc)):
            r = recs[k]
            t = r.get("teacher") if isinstance(r.get("teacher"), dict) else {}
            v = per.setdefault(task, {}).setdefault(
                arm, dict(n=0, rescues=0, tier_b=0, teacher_ticks=0, fallback_ticks=0, learn_sum=0.0, learn_n=0)
            )
            v["n"] += 1
            v["teacher_ticks"] += int(_num(t.get("teacher_ticks")) or 0)
            v["fallback_ticks"] += int(_num(t.get("fallback_ticks")) or 0)
            if r["ok"]:
                v["rescues"] += 1
                v["tier_b"] += str(t.get("tier")) == "B"
            loss = _num(t.get("learn_loss"))
            if loss is not None and loss == loss:
                v["learn_sum"] += loss
                v["learn_n"] += 1
    return dict(per_task=dict(sorted(per.items())))


def teacher_reasons(tt: dict | None, caps: dict) -> tuple[list[str], dict]:
    """The Q17 B reasons against the candidate (`teacher_counts`' tally, the family's teacher_caps) and the summary.
    The arithmetic of locomani.locoman.teacher.gate (tier_b_share, fallback_share, learnability; a test holds the two
    equal): the tier-B share over all the candidate's rescues, the fallback share over the teacher ticks of all its
    rounds of the tasks not exempt, the mean learnability loss of each arm over the rounds that measured one (no reason
    when either arm measured none)."""
    c = {**TEACHER_CAPS, **(caps or {})}
    if not tt:
        return ["teacher_caps are set but no round carries a teacher record"], {}
    exempt = set(c["exempt"] or ())
    arms = {a: [v[a] for v in tt["per_task"].values() if a in v] for a in ("candidate", "incumbent")}
    counted = [v["candidate"] for task, v in tt["per_task"].items() if task not in exempt and "candidate" in v]
    rescues, tier_b = sum(v["rescues"] for v in arms["candidate"]), sum(v["tier_b"] for v in arms["candidate"])
    ticks, fallback = sum(v["teacher_ticks"] for v in counted), sum(v["fallback_ticks"] for v in counted)
    learn = {}
    for a, vs in arms.items():
        n = sum(v["learn_n"] for v in vs)
        learn[a] = sum(v["learn_sum"] for v in vs) / n if n else None
    summary = dict(rescues=rescues, tier_b=tier_b, tier_b_share=round(tier_b / rescues, 4) if rescues else 0.0,
                   teacher_ticks=ticks, fallback_ticks=fallback,
                   fallback_share=round(fallback / ticks, 4) if ticks else 0.0, exempt=sorted(exempt),
                   learn_candidate=learn["candidate"], learn_incumbent=learn["incumbent"])  # fmt: skip
    why = []
    if rescues and tier_b / rescues > c["tier_b_cap"] + 1e-12:
        why.append(f"whole-episode takeovers (tier B) {tier_b} of {rescues} rescues > {c['tier_b_cap']}")
    if ticks and fallback / ticks > c["fallback_cap"] + 1e-12:
        why.append(
            f"fallback tokens {fallback} of {ticks} teacher ticks > {c['fallback_cap']} (exempt {sorted(exempt)})"
        )
    cm, im = learn["candidate"], learn["incumbent"]
    if cm is not None and im is not None and cm > im + c["learn_tol"] * abs(im):
        why.append(f"learnability loss {cm:.4f} > the incumbent's {im:.4f} by more than {c['learn_tol']:.0%}")
    return why, summary


def task_tests(per_task: dict, alpha: float | None) -> dict:
    """Per task: wins, losses, net, the one-sided exact p that the candidate is WORSE on it (c losses of b + c), the
    Holm-adjusted p across the tasks, and `regress`: significant at `alpha` (False without one)."""
    pv = {t: sign_p(v["c"], v["b"]) for t, v in per_task.items()}
    h = holm(pv, alpha if alpha is not None else 0.0) if pv else {}
    return {t: dict(n=v.get("n", v["b"] + v["c"]), b=v["b"], c=v["c"], net=v["b"] - v["c"], p_regress=round(pv[t], 6),
                    p_holm=h[t]["p_holm"], regress=bool(alpha is not None and h[t]["reject"]))
            for t, v in sorted(per_task.items())}  # fmt: skip


def drop_limit(t: dict) -> int:
    """The most drops a candidate may have on the pool: the incumbent's + 1, or, against an incumbent with no success,
    half the candidate's successes when that is more (user 2026-10-18)."""
    limit = t["incumbent_dropped"] + 1
    return max(limit, t["candidate_ok"] // 2) if t["incumbent_ok"] == 0 else limit


def decide(t: dict, kind: str = "gate", params: dict | None = None) -> dict:
    """The verdict on a tally `t` (see `counts`; the gate's own tally has the same keys) of `kind`."""
    params = params or {}
    b, c = t["b"], t["c"]
    net = b - c
    p = t.get("p_one_sided")
    p = sign_p(b, c) if p is None else p
    tasks = task_tests(t.get("per_task") or {}, params.get("alpha_task"))
    why: list[str] = []
    if kind == "stage1":  # a screen on a third of the pool: only a net loss rejects (it was net <= 0)
        if net < 0:
            why.append(f"net wins {net} < 0")
    else:
        p_max = params.get("p_max")
        if kind == "check":
            floor = int(params.get("check_min_net", 1))
            if net < floor:
                why.append(f"net wins {net} < {floor}")
            alpha = params.get("check_alpha")
            if alpha is not None and net >= floor and p > alpha:
                why.append(f"sign test p {p} > {alpha} (wins {b}, losses {c})")
        elif p_max is None:  # the scene rule; with p_max the net floor can never bind (smallest p <= 0.05: 5:0)
            floor = int(params.get("min_net", MIN_NET))
            if net < floor:
                why.append(f"net wins {net} < {floor}")
            if c * int(params.get("loss_share", LOSS_SHARE)) > b:
                why.append(f"losses {c} > wins {b} / {params.get('loss_share', LOSS_SHARE)}")
        if kind != "check" and p_max is not None and p > p_max:
            why.append(f"sign test p {p} > {p_max} (wins {b}, losses {c})")
        if kind == "gate":
            if t["candidate_fell"] > t["incumbent_fell"] + 1:
                why.append(f"falls {t['candidate_fell']} > {t['incumbent_fell']} + 1")
            if t["candidate_dropped"] > drop_limit(t):
                why.append(f"drops {t['candidate_dropped']} > {drop_limit(t)}")
        for task, v in tasks.items():
            if v["regress"]:
                why.append(f"task {task} regresses: wins {v['b']}, losses {v['c']}, one-sided p {v['p_regress']} "
                           f"(Holm {v['p_holm']}) <= alpha {params['alpha_task']}")  # fmt: skip
    extra = {}
    if params.get("teacher_caps") and kind in ("gate", "sealed"):  # the LocoMan teacher families (spec Q17 B)
        more, extra["teacher"] = teacher_reasons(t.get("teacher"), params["teacher_caps"])
        why += more
    return dict(decision=not why, reasons=why, per_task=tasks, b=b, c=c, n=t.get("n", b + c), net=net, p_one_sided=p,
                **extra)  # fmt: skip


def judge(cand: dict, inc: dict, kind: str = "gate", params: dict | None = None) -> dict:
    """`decide` on the pairs of two arms' round records."""
    return decide(counts(cand, inc), kind, params)
