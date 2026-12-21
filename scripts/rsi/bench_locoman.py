"""The rows of the LocoMan teacher adapter (`locomani.bench.locoman`): an episode is one stored student failure, the teacher
package takes over at its root, hands back (or keeps control) and the student finishes. Builds on bench_seeded.py (the
seed-pool rows): the same scalar fields, the same marks-to-steps rule and the same skill package; what this module adds:

- the row's `teacher` dict (tier, takeover and handback ticks, teacher, fallback and sampled ticks, the controller
  segments, the learnability loss) is kept in the allow-listed raw form and copied to the round's top level (`teacher`),
  where verdict.counts aggregates it for the Q17 B tally and rule (`caps.teacher_caps`); the row's `student` dict (the root's scene
  and policy seed) is never kept;
- the row's `judge` dict (the episode judge's kind; under "placed" whether the official success was seen, the placed
  ticks and the last tick's placed checks) is kept in its allow-listed form: a card says which check kept a box from
  counting as placed;
- the failure classes: error, fall, no_rescue (the teacher handed back and the student failed), timeout (the teacher kept
  control and time ran out), student_ok (the judge's success with no teacher tick: not a rescue), short;
- the leak patterns and forbidden paths: the hidden pools' ids, the official evaluation split, LocoMan's own source, the
  spec's handoff page and the pool files.

Nothing here starts a simulator.
"""

from __future__ import annotations

import json

import bench_common as C
import bench_rows as R
import bench_seeded as S
from bench_seeded import SkillPackage, load_skills, package_parameters  # noqa: F401 - the same package protocol

ROW_KEY = "locoman"
CONTROLLER = "native"
STANCE = S.STANCE
HERE = S.HERE
CLASS_SUGGEST = {
    "error": "the run raised: read the error text, a package that raises ends the episode",
    "no_rescue": "the teacher handed back and the student failed after it: correct the cause before handing back (what the student got wrong at the takeover), or hold longer",  # noqa: E501
    "timeout": "the teacher kept control and the episode ran out of time: find the phase that took the clock, and hand back once the student can finish",  # noqa: E501
    "fall": "the robot fell: speeds, turns, crouch height, a hand pulling or pushing against the walk, the moment of the handback",
    "student_ok": "the judge succeeded with no teacher tick: the student's own success after an immediate handback is no rescue; act before handing back",  # noqa: E501
    "short": "the episode ended with the task failed: look at the last mark reached and at what the flow did next",
}
LEAK = [
    r"\b[A-Za-z0-9_]+/[ASE]/\d+",  # an acceptance, sealed or evaluation episode id; the diagnostic ids are `<key>/P/<n>`
    r"eval_official",  # LocoMan's official evaluation split (never a pool)
    r"eval_official_70k|eval_tasks_six_categories",  # its seed tag and its protocol files
    r"third_party/LocoMan",  # the benchmark's own source
    r"locoman-rsi-teacher-plan|handoff/locoman",  # the spec page (the gate's caps and the pools' design)
    r"locoman_bench_pools",  # the pool files (roots of every pool)
    r"scene_rsi_20261016_hidden",
]
FORBIDDEN_PATHS = (
    "third_party/LocoMan",
    "docs/handoff/locoman-rsi-teacher-plan-*.md",
    "outputs/locoman_bench_pools",
)
_TEACHER_SCALARS = (
    "tier",
    "takeover_tick",
    "handback_tick",
    "teacher_ticks",
    "fallback_ticks",
    "sampled_ticks",
    "learn_loss",
)


def teacher(rec: dict) -> dict:
    """The row's teacher dict in its allow-listed form (scalars and at most 40 segments)."""
    t = rec.get("teacher") if isinstance(rec.get("teacher"), dict) else {}
    out = {k: t[k] for k in _TEACHER_SCALARS if k in t and (t[k] is None or isinstance(t[k], (str, int, float, bool)))}
    segs = t.get("segments")
    if isinstance(segs, list):
        out["segments"] = [
            [str(s[0]), int(s[1]), int(s[2])]
            for s in segs[:40]
            if isinstance(s, (list, tuple)) and len(s) == 3 and R.sf(s[1]) is not None and R.sf(s[2]) is not None
        ]
    return out


def judged(rec: dict) -> dict:
    """The row's judge dict in its allow-listed form: the kind, two scalars and at most 4 dicts of booleans."""
    j = rec.get("judge") if isinstance(rec.get("judge"), dict) else {}
    out = {k: j[k] for k in ("kind", "official_done", "placed_ticks") if isinstance(j.get(k), (str, int, bool))}
    if isinstance(j.get("checks"), list):
        out["checks"] = [{str(k): bool(v) for k, v in c.items()} for c in j["checks"][:4] if isinstance(c, dict)]
    return out


def public(rec: dict) -> dict:
    """bench_seeded's allow-listed form plus the teacher and judge dicts; the root's scene and seed (`student`) are
    not kept."""
    out = S.public(rec)
    if isinstance(rec.get("teacher"), dict):
        out["teacher"] = teacher(rec)
    if isinstance(rec.get("judge"), dict):
        out["judge"] = judged(rec)
    return out


def judge_line(j: dict) -> str | None:
    """A card's line on the placed judge: what was seen and which checks failed at the last tick; None otherwise."""
    if j.get("kind") != "placed":
        return None
    if not j.get("official_done"):
        return "placed judge: the official success was never seen (the task's own check did not pass)"
    bad = sorted({k for c in j.get("checks") or [] for k, v in c.items() if not v})
    return (
        f"placed judge: the official success was seen; placed for {j.get('placed_ticks', 0)} ticks at the end (50 in a "
        f"row make the success); checks failing at the last tick: {', '.join(bad) if bad else 'none'}"
    )


def failure_class(rec: dict) -> str | None:
    if rec.get("success"):
        return None
    why = rec.get("why")
    if rec.get("error") or why == "error":
        return "error"
    if rec.get("fell") or why == "fell":
        return "fall"
    if why in ("no_rescue", "timeout", "student_ok"):
        return why
    return "short"


def fallback_share(t: dict):
    ticks = R.sf(t.get("teacher_ticks"))
    return round((R.sf(t.get("fallback_ticks")) or 0) / ticks, 3) if ticks else None


def to_round(rec: dict, label: str, skills_hash: str, set_: dict, signature: str) -> dict:
    """A bed row as the loop's round dict. Pure. `ok` = the row's `success` (a rescue: the episode judge's success with
    at least one teacher tick)."""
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
        locoman=pub,
    )


def _goal(task: str) -> str:
    return R.goal(task, sorted((HERE / "families").glob("*_tasks.jsonl")))


_f = R.f


def card_text(r: dict) -> list[str]:
    """One failed round as plain text, from the allow-listed row only."""
    raw = public(r.get(ROW_KEY) or {})
    t = raw.get("teacher") or teacher(dict(teacher=r.get("teacher") or {}))
    hb = t.get("handback_tick")
    share = fallback_share(t)
    lines = [
        f"## {r['label']}  ({r.get('failure_class') or 'unclassified'})",
        f"task: {r.get('task')}",
        f"instruction: {_goal(r.get('task', ''))}",
        f"outcome: {r.get('why') or 'failed'}; t_end {_f(r.get('t_end'))} s ({raw.get('steps')} steps); fell {bool(r.get('fell'))}",
        f"check: the judge {raw.get('bench_success')}, rescued {raw.get('success')}",
        f"teacher: tier {t.get('tier', 'none')}; takeover at tick {t.get('takeover_tick')}, "
        + (f"handback at tick {hb}" if hb is not None else "no handback")
        + f"; teacher ticks {t.get('teacher_ticks', 0)} (sampled {t.get('sampled_ticks', 0)}, fallback {t.get('fallback_ticks', 0)}"
        + (f", fallback share {_f(share, 2)}" if share is not None else "")
        + ")",
    ]
    if line := judge_line(raw.get("judge") or {}):
        lines.append(line)
    if t.get("learn_loss") is not None:
        lines.append(f"learnability loss {_f(t['learn_loss'], 3)}")
    segs = t.get("segments") or []
    if segs:
        lines.append("segments: " + " ".join(f"{c}:{a}-{b}" for c, a, b in segs[:12]))
    bad = [s for s in r.get("steps") or [] if not s.get("ok", True)]
    if bad:
        s = bad[0]
        lines.append(f"failed phase: {s['step']} from {_f(s['t0'])} to {_f(s['t1'])} s")
    seq = " ".join(f"{s['step']}:{_f(s['t1'] - s['t0'])}" for s in r.get("steps") or [])
    if seq:
        lines.append(f"phase seconds: {seq}")
    for k, v in (raw.get("flow") or {}).items():
        lines.append(f"flow {k}: {json.dumps(v, default=str)[:300]}")
    lines.append(R.settings_line(r))
    return lines[:60]
