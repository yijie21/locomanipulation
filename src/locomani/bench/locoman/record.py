"""The row one LocoMan takeover episode leaves: bench_seeded's fields (what the loop reads) plus the teacher's account.

id, task, key, pool, n                 the episode (task: LocoMan's task id; key: the id's task part)
success, bench_success, why, fell      judge.verdict: a rescue / the episode judge's success / the reason / a fall
judge                                  the episode's judge: kind ("official", "placed"; "none" on an error row, where no
                                       episode ran); under "placed" also
                                       official_done (the official success was seen), placed_ticks (consecutive
                                       ticks placed at the end; 50 make the success) and checks (the last tick's
                                       placed checks per placement: valid, supported, centered, released, still,
                                       upright)
steps                                  the episode's last 50 Hz tick (from reset, the student's part included)
marks                                  {name: tick}: `takeover`, the package's own marks, `handback`, in tick order
flow                                   what the package returned, its notes, the teacher's alerts
wall_s, error
teacher                                tier ("A" corrected and handed back, "B" kept control, "none"), takeover_tick,
                                       handback_tick (None: no handback), teacher_ticks, fallback_ticks (directly
                                       encoded tokens, Q7 C), sampled_ticks (tokens from the student's samples),
                                       segments [[controller, t0, t1]] with the controller named (CONTROLLERS: the
                                       teacher's ids 0-4, dataset.py's names), learn_loss (None: not measured)
student                                the root: scene index, policy seed, tick, the student's own outcome (not shown
                                       to roles: bench_locoman.public drops it)
"""

from __future__ import annotations

from locomani.bench.locoman import judge
from locomani.bench.locoman.config import TASKS

RESERVED_MARKS = ("takeover", "handback")
# The teacher's segment ids 0-4 (locomani.locoman.teacher.handback, dataset.py's CONTROLLER_NAMES), named in the row
CONTROLLERS = ("student", "repair", "handback", "recovery", "fallback")


def _get(res, name, default=None):
    return res.get(name, default) if isinstance(res, dict) else getattr(res, name, default)


def row_fields(eid: str, key: str, letter: str, n: int) -> dict:
    """`task` is LocoMan's task id (teacher.gate's exempt_tasks name those), `key` the id's task part."""
    return dict(id=eid, task=TASKS.get(key, key), key=key, pool=letter, n=n)


def marks_of(res) -> dict:
    """The takeover tick, the package's marks (a name that clashes with a bed mark gets `pkg_`), the handback tick; sorted
    by tick."""
    out = {"takeover": _get(res, "takeover_tick")}
    for k, v in (_get(res, "marks") or {}).items():
        out[f"pkg_{k}" if k in RESERVED_MARKS else str(k)] = v
    if _get(res, "handback_tick") is not None:
        out["handback"] = _get(res, "handback_tick")
    clean = {k: int(v) for k, v in out.items() if isinstance(v, int | float) and not isinstance(v, bool)}
    return dict(sorted(clean.items(), key=lambda kv: kv[1]))


def learn_loss(res):
    """The learnability loss of the episode's teacher tokens when the teacher measured one (its result or its screen)."""
    v = _get(res, "learn_loss")
    screen = _get(res, "screen")
    if v is None and isinstance(screen, dict):
        v = screen.get("learn_loss")
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


def teacher_of(res) -> dict:
    hb = _get(res, "handback_tick")
    return dict(
        tier=str(_get(res, "tier") or "none"),
        takeover_tick=_int(_get(res, "takeover_tick")),
        handback_tick=None if hb is None else int(hb),
        teacher_ticks=_int(_get(res, "teacher_ticks")),
        fallback_ticks=_int(_get(res, "fallback_ticks")),
        sampled_ticks=_int(_get(res, "sampled_ticks")),
        segments=[[controller_name(s[0]), int(s[1]), int(s[2])] for s in (_get(res, "segments") or [])][:40],
        learn_loss=learn_loss(res),
    )


def controller_name(c) -> str:
    """A segment's controller as a name: the teacher's integer ids map to CONTROLLERS, a name stays as it is."""
    if isinstance(c, int) and not isinstance(c, bool) and 0 <= c < len(CONTROLLERS):
        return CONTROLLERS[c]
    return str(c)


def _int(v) -> int:
    return int(v) if isinstance(v, int | float) and not isinstance(v, bool) else 0


def judge_of(res) -> dict:
    """The episode judge's kind and, under PlacedJudge, what it saw last (module doc), from the result's summary."""
    s = _get(res, "judge_summary") or {}
    out = dict(kind=str(s.get("judge") or "official"))
    if out["kind"] == "placed":
        checks = [
            {str(k): bool(v) for k, v in c.items()} for c in (s.get("placed_checks") or []) if isinstance(c, dict)
        ]
        out.update(
            official_done=bool(s.get("official_done")), placed_ticks=_int(s.get("placed_ticks")), checks=checks[:4]
        )
    return out


def student_of(entry: dict) -> dict:
    keys = ("scene_idx", "rep", "ep_seed", "start", "stance_offset", "tick", "student_outcome", "student_steps")
    return {k: entry.get(k) for k in keys}


def make_row(base: dict, res, verdict: dict, entry: dict, flow: dict, wall_s: float, extra: dict) -> dict:
    """`success` is a rescue (the episode judge's success with a teacher tick); `bench_success` that judge's success."""
    return dict(
        base,
        success=bool(verdict["ok"]),
        bench_success=bool(verdict["official"]),
        why=verdict["why"],
        judge=judge_of(res),
        fell=bool(_get(res, "fell")),
        steps=_int(_get(res, "end_tick")),
        marks=marks_of(res),
        flow=_plain(dict(flow or {}, notes=list(_get(res, "notes") or []), alerts=list(_get(res, "alerts") or []))),
        wall_s=round(wall_s, 2),
        error=(str(_get(res, "error"))[-600:] if _get(res, "error") else None),
        teacher=teacher_of(res),
        student=student_of(entry),
        **extra,
    )


def error_row(base: dict, err: str, wall_s: float, extra: dict) -> dict:
    return dict(base, success=False, bench_success=False, why="error", judge=dict(kind="none"), fell=False, steps=0,
                marks={}, flow={}, wall_s=round(wall_s, 2), error=err[-600:], teacher=teacher_of({}), student={},
                **extra)  # fmt: skip


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, float | int | str | bool) or x is None:
        return x
    return str(x)


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    t = [r.get("teacher") or {} for r in rows]
    ticks = sum(x.get("teacher_ticks", 0) for x in t)
    return dict(
        n=n,
        rescued=sum(r["success"] for r in rows),
        official=sum(r["bench_success"] for r in rows),
        errors=sum(r["error"] is not None for r in rows),
        why=sorted({r["why"] for r in rows if r["why"]}),
        tier_b=sum(r["success"] and x.get("tier") == "B" for r, x in zip(rows, t, strict=True)),
        teacher_ticks=ticks,
        fallback_share=round(sum(x.get("fallback_ticks", 0) for x in t) / ticks, 3) if ticks else None,
        wall_s=round(sum(r["wall_s"] for r in rows), 1),
        whys=list(judge.WHYS),
    )
