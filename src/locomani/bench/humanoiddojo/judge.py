"""Rescue verdict for a single HumanoidDojo takeover episode."""

from __future__ import annotations

from typing import Any

WHYS = ("", "error", "fell", "student_ok", "no_rescue", "timeout", "not_success")


def _get(obj: Any, key: str, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def verdict(res: Any) -> dict:
    """Return `{ok, official, why}` for one `TakeoverResult` (or dict).

    `ok` is True ONLY when the official task check succeeded AND `teacher_ticks > 0` AND no error/fall.
    """
    official = bool(_get(res, "success", False))
    acted = int(_get(res, "teacher_ticks", 0) or 0) > 0
    if _get(res, "error"):
        return {"ok": False, "official": False, "why": "error"}
    if _get(res, "fell") or _get(res, "outcome") == "fell":
        return {"ok": False, "official": False, "why": "fell"}
    if official and not acted:
        return {"ok": False, "official": True, "why": "student_ok"}
    if official:
        return {"ok": True, "official": True, "why": ""}
    if _get(res, "handback_tick") is not None:
        return {"ok": False, "official": False, "why": "no_rescue"}
    if _get(res, "outcome") == "timeout":
        return {"ok": False, "official": False, "why": "timeout"}
    return {"ok": False, "official": False, "why": "not_success"}
