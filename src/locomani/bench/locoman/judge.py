"""Did the teacher rescue the student's failure? The verdict of one LocoMan takeover episode.

An episode starts at a stored student failure (a root, pools.py): the teacher package takes over there, hands back (or
keeps control to the end), and the student finishes. The episode's judge decides it, through `run_takeover`'s result
(`TakeoverResult`): the judge the root was found under (the pool's `judge` setting) -- LocoMan's own task check
("official"), that check and then the object placed and at rest ("placed", PlacedJudge), the stub judge on the stub scene.

    official  the episode judge's success (`result.success`)
    ok        official, and the teacher acted (at least one teacher tick): a rescue. A success with no teacher tick is the
              student's own (its replay from the root differed from the failure that made the root): `student_ok`, not a win
    why       "" or one of
                error        the episode raised (the package, the teacher, the bed)
                fell         the robot fell
                student_ok   official success with no teacher tick
                no_rescue    the teacher handed back and the student failed afterwards
                timeout      the teacher kept control and the episode ran out of time
                not_success  the episode ended otherwise without the judge's success (a task failure)
"""

from __future__ import annotations

WHYS = ("error", "fell", "student_ok", "no_rescue", "timeout", "not_success")


def _get(res, name, default=None):
    return res.get(name, default) if isinstance(res, dict) else getattr(res, name, default)


def verdict(res) -> dict:
    """{ok, official, why} of one TakeoverResult (or its dict)."""
    official = bool(_get(res, "success"))
    acted = int(_get(res, "teacher_ticks") or 0) > 0
    out = dict(official=official, ok=False, why="")
    if _get(res, "error"):
        out["why"] = "error"
    elif _get(res, "fell") or _get(res, "outcome") == "robot_fell":
        out["why"] = "fell"
    elif official and not acted:
        out["why"] = "student_ok"
    elif official:
        out["ok"] = True
    elif _get(res, "handback_tick") is not None:
        out["why"] = "no_rescue"
    elif _get(res, "outcome") in ("timeout", "max_ticks"):
        out["why"] = "timeout"
    else:
        out["why"] = "not_success"
    return out
