"""The verdict hook of the LocoMan teacher families (spec Q17 B): with `teacher_caps` in the gate's params the
learnability rule adds its reason and the tier-B and fallback shares are reported (their caps were dropped 2026-12-21);
without them, and for records without a `teacher` dict, every tally and verdict is what it was. The arithmetic is held
equal to locomani.locoman.teacher.gate's."""

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RSI = REPO / "scripts" / "rsi"
sys.path.insert(0, str(RSI))

CLASH = ("gate", "batch", "verdict")


def _rsi(name: str):
    """scripts/rsi/<name>.py under a name of its own: scripts/gate.py (the collection gate, imported as `gate` by
    test_gate_failure_reasons.py earlier in the same session) would otherwise be what a plain `import gate` returns."""
    saved = {k: sys.modules.pop(k, None) for k in CLASH}
    try:
        spec = importlib.util.spec_from_file_location(f"locoman_bench_verdict_{name}", RSI / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


GATE = _rsi("gate")
V = _rsi("verdict")

CAPS = dict(learn_tol=0.05)
PARAMS = dict(p_max=0.05, alpha_task=0.05, teacher_caps=CAPS)


def rnd(task, ok, tier="A", ticks=100, fallback=0, learn=None, teacher=True):
    r = dict(ok=ok, task=task, fell=False, dropped=False)
    if teacher:
        r["teacher"] = dict(tier=tier, teacher_ticks=ticks, fallback_ticks=fallback, learn_loss=learn)
    return r


def arms(cand_rows, inc_rows):
    cand = {f"{r['task']}_s{i}": r for i, r in enumerate(cand_rows)}
    inc = {f"{r['task']}_s{i}": r for i, r in enumerate(inc_rows)}
    return cand, inc


def test_old_tallies_and_verdicts_are_unchanged():
    cand, inc = arms([rnd("t", True, teacher=False)] * 8 + [rnd("t", False, teacher=False)] * 2,
                     [rnd("t", False, teacher=False)] * 10)  # fmt: skip
    t = V.counts(cand, inc)
    assert "teacher" not in t and set(t) == {"n", "candidate_ok", "incumbent_ok", "b", "c", "p_one_sided",
                                             "candidate_fell", "incumbent_fell", "candidate_dropped",
                                             "incumbent_dropped", "per_task"}  # fmt: skip
    plain = V.decide(t, "gate", dict(p_max=0.05, alpha_task=0.05))
    assert "teacher" not in plain and plain["decision"] and plain["reasons"] == []
    caps = dict(p_max=0.05, alpha_task=0.05, min_net=3, loss_share=3)
    assert GATE.gate_params(caps) == dict(p_max=0.05, min_net=3, alpha_task=0.05, loss_share=3)
    assert "teacher_caps" not in GATE.gate_params({})
    assert GATE.gate_params({**caps, "teacher_caps": CAPS})["teacher_caps"] == CAPS
    # teacher_caps without teacher records: refused loudly, never silently passed
    v = V.decide(t, "gate", PARAMS)
    assert not v["decision"] and "no round carries a teacher record" in v["reasons"][0]


def test_a_clean_teacher_candidate_passes_and_reports():
    cand, inc = arms([rnd("bc1", True, ticks=100, fallback=10)] * 8 + [rnd("bc1", False)] * 2,
                     [rnd("bc1", False, ticks=0)] * 10)  # fmt: skip
    t = V.counts(cand, inc)
    assert t["teacher"]["per_task"]["bc1"]["candidate"]["rescues"] == 8
    v = V.decide(t, "gate", PARAMS)
    assert v["decision"], v["reasons"]
    assert v["teacher"]["tier_b_share"] == 0.0 and v["teacher"]["fallback_share"] == 0.08  # 80 of 1000 ticks


def test_tier_b_share_over_all_rescues_is_no_reason():
    rows = [rnd("bc1", True, tier="B")] * 4 + [rnd("bc1", True)] * 6 + [rnd("bc3", True, tier="B")] * 1
    cand, inc = arms(rows, [rnd(r["task"], False, ticks=0) for r in rows])
    v = V.decide(V.counts(cand, inc), "gate", PARAMS)
    assert v["decision"], v["reasons"]
    assert (v["teacher"]["rescues"], v["teacher"]["tier_b"], v["teacher"]["tier_b_share"]) == (11, 5, 0.4545)
    rows = [rnd("bc1", True, tier="B")] * 10  # every rescue a whole-episode takeover
    cand, inc = arms(rows, [rnd("bc1", False, ticks=0)] * 10)
    v = V.decide(V.counts(cand, inc), "gate", PARAMS)
    assert v["decision"] and v["reasons"] == [] and v["teacher"]["tier_b_share"] == 1.0


def test_fallback_share_over_every_task_is_no_reason():
    rows = [rnd("bc1", True, ticks=100, fallback=30)] * 6 + [rnd("bc1", False, ticks=100, fallback=30)] * 2
    cand, inc = arms(rows, [rnd("bc1", False, ticks=0)] * 8)
    v = V.decide(V.counts(cand, inc), "gate", PARAMS)
    assert v["decision"], v["reasons"]
    t = v["teacher"]
    assert (t["teacher_ticks"], t["fallback_ticks"], t["fallback_share"]) == (800, 240, 0.3)
    rows = [rnd("bc1", True, ticks=100, fallback=10)] * 6 + [rnd("bc3", True, ticks=100, fallback=100)] * 2
    cand, inc = arms(rows, [rnd(r["task"], False, ticks=0) for r in rows])
    v = V.decide(V.counts(cand, inc), "gate", PARAMS)
    assert v["decision"], v["reasons"]
    assert v["teacher"]["fallback_share"] == 0.325 and "exempt" not in v["teacher"]  # 260 of 800, every task counted
    rows = [rnd("bc1", True, tier="B", ticks=800, fallback=800)] * 8  # the hand-written flow: all B, all fallback
    cand, inc = arms(rows, [rnd("bc1", False, ticks=0)] * 8)
    v = V.decide(V.counts(cand, inc), "gate", PARAMS)
    assert v["decision"] and v["teacher"]["fallback_share"] == 1.0


def test_keys_of_the_dropped_caps_are_not_read():
    """A family file that still carries the old keys is decided like one without them."""
    rows = [rnd("bc1", True, tier="B", ticks=800, fallback=800)] * 8
    cand, inc = arms(rows, [rnd("bc1", False, ticks=0)] * 8)
    old = dict(tier_b_cap=0.30, fallback_cap=0.20, exempt=["bc2"], learn_tol=0.05)
    v = V.decide(V.counts(cand, inc), "gate", dict(PARAMS, teacher_caps=old))
    assert v["decision"] and v["reasons"] == []
    assert V.TEACHER_CAPS == dict(learn_tol=0.05)


def test_learnability_not_notably_worse():
    cand, inc = arms([rnd("bc1", True, learn=1.10)] * 8, [rnd("bc1", False, learn=1.0, ticks=0)] * 8)
    v = V.decide(V.counts(cand, inc), "gate", PARAMS)
    assert not v["decision"] and any("learnability loss 1.1000" in w for w in v["reasons"])
    cand, inc = arms([rnd("bc1", True, learn=1.04)] * 8, [rnd("bc1", False, learn=1.0, ticks=0)] * 8)
    assert V.decide(V.counts(cand, inc), "gate", PARAMS)["decision"]
    cand, inc = arms([rnd("bc1", True, learn=9.0)] * 8, [rnd("bc1", False, ticks=0)] * 8)
    assert V.decide(V.counts(cand, inc), "gate", PARAMS)["decision"]  # the incumbent measured none: no reason


def test_the_rule_binds_only_at_the_gate_and_the_sealed_set():
    cand, inc = arms([rnd("bc1", True, tier="B", learn=1.2)] * 8, [rnd("bc1", False, ticks=0, learn=1.0)] * 8)
    t = V.counts(cand, inc)
    assert not V.decide(t, "gate", PARAMS)["decision"] and not V.decide(t, "sealed", PARAMS)["decision"]
    assert V.decide(t, "check", dict(PARAMS, check_alpha=0.1))["decision"]
    assert V.decide(t, "stage1", PARAMS)["decision"]
    assert "teacher" not in V.decide(t, "check", PARAMS)


def _teacher_gate():
    f = REPO / "src" / "locomani" / "locoman" / "teacher" / "gate.py"
    if not f.is_file():
        pytest.skip("locomani.locoman.teacher.gate is not there")
    spec = importlib.util.spec_from_file_location("_teacher_gate_under_test", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("seed", range(6))
def test_the_arithmetic_is_the_teacher_gates(seed):
    import random

    tg = _teacher_gate()
    rng = random.Random(seed)
    rows_c, rows_i = [], []
    for i in range(40):
        task = rng.choice(["bc1", "bc2", "bc6"])
        for rows in (rows_c, rows_i):
            ticks = rng.choice([0, 40, 120, 600])
            ok = rng.random() < 0.5 and ticks > 0
            rows.append(dict(id=f"{task}/A/{100 + i}", task=task, ok=ok, success=ok, error=None,
                             tier=rng.choice(["A", "B"]) if ticks else "none", teacher_ticks=ticks,
                             fallback_ticks=rng.randint(0, ticks), learn_loss=rng.choice([None, rng.random()])))  # fmt: skip
    cand, inc = arms([dict(r, teacher=r) for r in rows_c], [dict(r, teacher=r) for r in rows_i])
    _, s = V.teacher_reasons(V.counts(cand, inc)["teacher"], CAPS)
    tb = tg.tier_b_share(rows_c)
    fb = tg.fallback_share(rows_c)
    lr = tg.learnability(rows_c, rows_i, CAPS["learn_tol"])
    assert (s["rescues"], s["tier_b"]) == (tb["rescues"], tb["tier_b"])
    assert s["tier_b_share"] == pytest.approx(tb["share"], abs=1e-4)
    assert (s["teacher_ticks"], s["fallback_ticks"]) == (fb["teacher_ticks"], fb["fallback_ticks"])
    assert s["fallback_share"] == pytest.approx(fb["share"], abs=1e-4)
    assert s["learn_candidate"] == pytest.approx(lr["candidate"]) and s["learn_incumbent"] == pytest.approx(
        lr["incumbent"]
    )
    why, _ = V.teacher_reasons(V.counts(cand, inc)["teacher"], CAPS)
    assert not any("tier B" in w or "fallback" in w for w in why)
    assert any("learnability" in w for w in why) == (not lr["ok"]) and len(why) == int(not lr["ok"])
