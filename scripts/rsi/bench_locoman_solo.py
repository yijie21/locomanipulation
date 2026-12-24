"""The rows of the LocoMan solo adapter (`locomani.bench.locoman_solo`): an episode is one stored student failure, the
teacher package takes over at its root and finishes the task itself; nothing goes back to the student. Builds on
bench_locoman.py (the handback adapter's rows: the `teacher` and `judge` dicts, the judge line, the skill package) and
bench_seeded.py (the scalar fields, the marks-to-steps rule); what this module adds:

- the row's `solo` dict in its allow-listed form: how the package ended (`end`: returned, budget, episode_end, error),
  the tick it returned at, its ticks, the legacy blocks' ticks, the harness's hold ticks, and two failure records
  (`locomani.locoman.solo.failure`): the student's failing run at this root and the teacher's own part when it failed.
  A record names object events and ticks, no scene and no seed;
- the failure classes: error, fall, timeout (the package was still at work when the clock ended), returned_early (the
  package returned and the hold ended without the success), budget, idle_ok (the judge's success with no package tick:
  not a win), short;
- the leak patterns and forbidden paths: bench_locoman's plus the solo pools.

Nothing here starts a simulator.
"""

from __future__ import annotations

import json

import bench_common as C
import bench_locoman as L
import bench_rows as R
import bench_seeded as S
from bench_seeded import SkillPackage, load_skills, package_parameters  # noqa: F401 - the same package protocol

ROW_KEY = "locoman_solo"
CONTROLLER = "native"
STANCE = S.STANCE
HERE = S.HERE
CLASS_SUGGEST = {
    "error": "the run raised: read the error text, a package that raises ends the episode",
    "timeout": "the package was still at work when the episode's clock ended: find the phase that took the clock (the card's phase seconds) and shorten it",  # noqa: E501
    "returned_early": "the package returned and the task was not done when the hold ended: read the judge line and the teacher's failure record (what was still missing), and finish that before returning",  # noqa: E501
    "budget": "the teacher's tick budget ran out before the package returned: a phase waits or repeats, find it in the phase seconds",  # noqa: E501
    "fall": "the robot fell: speeds, turns, crouch height, a hand pulling or pushing against the walk, the release",
    "idle_ok": "the judge succeeded with no package tick: nothing was done by the package, so it is no win; act from the takeover on",  # noqa: E501
    "short": "the episode ended with the task failed: look at the last mark reached and at what the flow did next",
}
LEAK = [*L.LEAK, r"locoman_solo_pools"]
FORBIDDEN_PATHS = (*L.FORBIDDEN_PATHS, "outputs/locoman_solo_pools*")
ENDS = ("returned", "budget", "episode_end", "error")
_SOLO_INTS = ("return_tick", "package_ticks", "block_ticks", "hold_ticks")
# A failure record's fields a role may read (locomani.locoman.solo.failure): scalars, then the capped lists
_RECORD_SCALARS = (
    "class",
    "stop",
    "end_tick",
    "stage",
    "stages",
    "fell",
    "official_tick",
    "placed_ticks",
    "lifted",
    "touch_tick",
    "lift_tick",
    "carry_ticks",
    "drop_tick",
    "held_at_end",
    "max_rise_m",
    "box_moved_m",
    "target_gap_m",
)
_RECORD_XYZ = ("box_start", "box_end")

teacher = L.teacher
judged = L.judged
judge_line = L.judge_line


def failure_record(rec) -> dict:
    """One failure record in its allow-listed form: the scalars, at most 6 failing checks, 5 loss ticks, two points."""
    rec = rec if isinstance(rec, dict) else {}
    out = {k: rec[k] for k in _RECORD_SCALARS if k in rec and (rec[k] is None or isinstance(rec[k], (str, int, float, bool)))}  # fmt: skip
    if isinstance(rec.get("failing_checks"), list):
        out["failing_checks"] = [str(x) for x in rec["failing_checks"][:6]]
    if isinstance(rec.get("loss_ticks"), list):
        out["loss_ticks"] = [int(x) for x in rec["loss_ticks"][:5] if R.sf(x) is not None]
    for k in _RECORD_XYZ:
        v = rec.get(k)
        if isinstance(v, list) and len(v) == 3 and all(R.sf(x) is not None for x in v):
            out[k] = [round(float(x), 3) for x in v]
    return out


def solo(rec: dict) -> dict:
    """The row's solo dict in its allow-listed form."""
    s = rec.get("solo") if isinstance(rec.get("solo"), dict) else {}
    out: dict = {"end": s["end"] if s.get("end") in ENDS else ""}
    for k in _SOLO_INTS:
        v = s.get(k)
        out[k] = None if v is None or isinstance(v, bool) or R.sf(v) is None else int(v)
    out["student_failure"] = failure_record(s.get("student_failure"))
    out["teacher_failure"] = failure_record(s.get("teacher_failure"))
    return out


def public(rec: dict) -> dict:
    """bench_locoman's allow-listed form plus the solo dict; the root's scene and seed (`student`) are not kept."""
    out = L.public(rec)
    if isinstance(rec.get("solo"), dict):
        out["solo"] = solo(rec)
    return out


def failure_class(rec: dict) -> str | None:
    if rec.get("success"):
        return None
    why = rec.get("why")
    if rec.get("error") or why == "error":
        return "error"
    if rec.get("fell") or why == "fell":
        return "fall"
    if why in ("timeout", "returned_early", "budget", "idle_ok"):
        return why
    return "short"


def to_round(rec: dict, label: str, skills_hash: str, set_: dict, signature: str) -> dict:
    """A bed row as the loop's round dict. Pure. `ok` = the row's `success` (the episode judge's success with at least
    one package tick)."""
    ok = bool(rec.get("success"))
    cls = failure_class(rec)
    pub = public(rec)
    task = rec["id"].split("/")[0] if rec.get("id") else label.rsplit("_s", 1)[0]
    text = S._text(rec.get("error")) or S._text(rec.get("why"))
    why = "" if ok else (f"{cls}: {text}" if text else str(cls))
    steps = R.sf(rec.get("steps"))
    return dict(
        label=label,
        task=task,
        ok=ok,
        why=why,
        fell=bool(rec.get("fell")),
        dropped=False,
        plan_ok=not rec.get("error"),
        plan_why=S._text(rec.get("error")) or "",
        error=S._text(rec.get("error")),
        steps=S._steps(pub, cls, ok),
        t_end=round(0.02 * steps, 2) if steps is not None else None,
        failure_class=cls or "",
        skills=skills_hash,
        set=dict(set_ or {}),
        wall_s=rec.get("wall_s"),
        rule=C.success_rule(),
        controller=CONTROLLER,
        motor=signature,
        teacher=pub.get("teacher", {}),
        locoman_solo=pub,
    )


def _goal(task: str) -> str:
    return R.goal(task, sorted((HERE / "families").glob("*_tasks.jsonl")))


_f = R.f


def record_line(who: str, rec: dict) -> str | None:
    """A card's line on one failure record: the class, then the object events it was read from; None when empty."""
    if not rec:
        return None
    parts = [f"{who}: class {rec.get('class', 'unknown')}; ended by {rec.get('stop')} at tick {rec.get('end_tick')}"]
    if rec.get("stages"):
        parts.append(f"stage {rec.get('stage')}/{rec.get('stages')}")
    if rec.get("lifted") is not None:
        parts.append(
            f"touched at {rec.get('touch_tick')}, lifted at {rec.get('lift_tick')}, carried {rec.get('carry_ticks')} "
            f"ticks, left the robot at {rec.get('loss_ticks') or 'no tick'}, dropped at {rec.get('drop_tick')}, "
            f"held at the end {rec.get('held_at_end')}"
        )
        parts.append(
            f"object rose {_f(rec.get('max_rise_m'), 2)} m, moved {_f(rec.get('box_moved_m'), 2)} m, "
            f"from {rec.get('box_start')} to {rec.get('box_end')}"
            + (
                f", {_f(rec['target_gap_m'], 2)} m from the target's middle"
                if rec.get("target_gap_m") is not None
                else ""
            )
        )
    parts.append(
        f"official success at tick {rec.get('official_tick')}"
        if rec.get("official_tick") is not None
        else "official success never seen"
    )
    if rec.get("failing_checks"):
        parts.append(f"placed checks failing at the end: {', '.join(rec['failing_checks'])}")
    return "; ".join(parts)


def card_text(r: dict) -> list[str]:
    """One failed round as plain text, from the allow-listed row only."""
    raw = public(r.get(ROW_KEY) or {})
    t = raw.get("teacher") or teacher(dict(teacher=r.get("teacher") or {}))
    s = raw.get("solo") or solo({})
    rt = s.get("return_tick")
    lines = [
        f"## {r['label']}  ({r.get('failure_class') or 'unclassified'})",
        f"task: {r.get('task')}",
        f"instruction: {_goal(r.get('task', ''))}",
        f"outcome: {r.get('why') or 'failed'}; t_end {_f(r.get('t_end'))} s ({raw.get('steps')} steps); fell {bool(r.get('fell'))}",
        f"check: the judge {raw.get('bench_success')}, solved {raw.get('success')}",
        f"teacher: takeover at tick {t.get('takeover_tick')}; the package ended by {s.get('end') or 'nothing'}"
        + (f" at tick {rt}" if rt is not None else "")
        + f"; package ticks {s.get('package_ticks') or 0} (of them in legacy blocks {s.get('block_ticks') or 0}), "
        + f"hold ticks after it {s.get('hold_ticks') or 0}",
    ]
    if line := record_line("the student's failing run from this root", s.get("student_failure") or {}):
        lines.append(line)
    if line := record_line("the teacher's part", s.get("teacher_failure") or {}):
        lines.append(line)
    if line := judge_line(raw.get("judge") or {}):
        lines.append(line)
    if t.get("learn_loss") is not None:
        lines.append(f"learnability loss {_f(t['learn_loss'], 3)}")
    bad = [x for x in r.get("steps") or [] if not x.get("ok", True)]
    if bad:
        x = bad[0]
        lines.append(f"failed phase: {x['step']} from {_f(x['t0'])} to {_f(x['t1'])} s")
    seq = " ".join(f"{x['step']}:{_f(x['t1'] - x['t0'])}" for x in r.get("steps") or [])
    if seq:
        lines.append(f"phase seconds: {seq}")
    for k, v in (raw.get("flow") or {}).items():
        lines.append(f"flow {k}: {json.dumps(v, default=str)[:300]}")
    lines.append(R.settings_line(r))
    return lines[:60]
