"""The loop's view of a LocoMan row (scripts/rsi/bench_locoman.py): rounds, failure classes, card text, the allow-listed
raw form (no root seed), the leak patterns, and the bed's own row/verdict (record.py, judge.py)."""

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RSI = REPO / "scripts" / "rsi"
sys.path.insert(0, str(RSI))

import backend_bench as BB  # noqa: E402
import bench_locoman as L  # noqa: E402
import bench_rows as R  # noqa: E402

from locomani.bench.locoman import judge, record  # noqa: E402


def result(**kw):
    base = dict(success=False, outcome="timeout", fell=False, takeover_tick=140, handback_tick=140, end_tick=900,
                tier="A", teacher_ticks=0, fallback_ticks=0, sampled_ticks=0, segments=[], marks={}, notes=[],
                alerts=[], screen=None, actions=None, error=None)  # fmt: skip
    return {**base, **kw}


ENTRY = dict(scene_idx=7, rep=1, ep_seed=123456, tick=140, student_outcome="timeout", student_steps=900)


def row(res, eid="bc1/P/3"):
    v = judge.verdict(res)
    base = record.row_fields(eid, eid.split("/")[0], eid.split("/")[1], int(eid.split("/")[2]))
    return record.make_row(base, res, v, ENTRY, {"plan": "reach"}, 12.5, dict(package="abc", setting={}))


def test_the_verdict_names_a_rescue_and_every_failure():
    cases = {
        "": result(success=True, teacher_ticks=120, handback_tick=260, sampled_ticks=100, fallback_ticks=20),
        "student_ok": result(success=True, teacher_ticks=0),
        "no_rescue": result(teacher_ticks=30, handback_tick=170),
        "timeout": result(teacher_ticks=600, handback_tick=None, tier="B"),
        "not_success": result(teacher_ticks=50, handback_tick=None, outcome="task_failure"),
        "fell": result(fell=True, outcome="robot_fell", teacher_ticks=10),
        "error": result(error="Traceback: boom"),
    }
    for why, res in cases.items():
        v = judge.verdict(res)
        assert v["why"] == why and v["ok"] == (why == ""), (why, v)
    assert judge.verdict(cases["student_ok"])["official"] and not judge.verdict(cases["student_ok"])["ok"]


def test_the_row_has_the_seeded_fields_and_the_teacher_dict():
    r = row(result(success=True, teacher_ticks=120, handback_tick=260, sampled_ticks=100, fallback_ticks=20,
                   segments=[("sampled", 140, 240), ("fallback", 240, 260)], marks={"reached": 200, "takeover": 150},
                   screen={"learn_loss": 0.42}, notes=["ok"]))  # fmt: skip
    for k in ("id", "success", "bench_success", "why", "fell", "steps", "marks", "flow", "wall_s", "error"):
        assert k in r
    assert r["task"] == "Bimanual-Coordination/task1" and r["key"] == "bc1" and r["steps"] == 900
    assert list(r["marks"]) == ["takeover", "pkg_takeover", "reached", "handback"]
    assert r["teacher"] == dict(tier="A", takeover_tick=140, handback_tick=260, teacher_ticks=120, fallback_ticks=20,
                                sampled_ticks=100, segments=[["sampled", 140, 240], ["fallback", 240, 260]],
                                learn_loss=0.42)  # fmt: skip
    assert r["student"]["ep_seed"] == 123456 and r["flow"]["notes"] == ["ok"] and r["flow"]["plan"] == "reach"
    e = record.error_row(record.row_fields("bc1/P/0", "bc1", "P", 0), "x" * 900, 1.0, {})
    assert e["why"] == "error" and len(e["error"]) == 600 and e["teacher"]["tier"] == "none"
    s = record.summary([r, e])
    assert s["rescued"] == 1 and s["errors"] == 1 and s["fallback_share"] == round(20 / 120, 3)


def test_to_round_keeps_the_teacher_and_drops_the_root_seed():
    r = row(result(success=True, teacher_ticks=120, handback_tick=260, fallback_ticks=30))
    rnd = BB.to_round(r, "bc1_s3", "h", {"x": 1}, "sig", {"bench": {"name": "locoman"}})
    assert rnd["ok"] and rnd["task"] == "bc1" and rnd["teacher"]["fallback_ticks"] == 30 and "locoman" in rnd
    assert "student" not in rnd["locoman"] and "123456" not in str(rnd) and rnd["failure_class"] == ""
    assert [s["step"] for s in rnd["steps"]] == ["takeover", "handback"] and rnd["t_end"] == 18.0
    f = BB.to_round(row(result(teacher_ticks=30, handback_tick=170)), "bc1_s3", "h", {}, "sig", {"bench": {"name": "locoman"}})  # fmt: skip
    assert not f["ok"] and f["failure_class"] == "no_rescue" and f["why"].startswith("no_rescue")
    assert f["steps"][-1]["step"] == "after_handback" and not f["steps"][-1]["ok"]
    classes = {
        "timeout": result(teacher_ticks=600, handback_tick=None, tier="B"),
        "student_ok": result(success=True, teacher_ticks=0),
        "fall": result(fell=True, teacher_ticks=5),
        "error": result(error="boom"),
        "short": result(teacher_ticks=50, handback_tick=None, outcome="task_failure"),
    }
    for cls, res in classes.items():
        assert L.to_round(row(res), "bc1_s3", "h", {}, "sig")["failure_class"] == cls
    assert set(L.CLASS_SUGGEST) == {"error", "timeout", "fall", "short", "no_rescue", "student_ok"}


def test_card_text_shows_tier_ticks_and_fallback_share():
    r = row(result(teacher_ticks=80, handback_tick=220, fallback_ticks=20, sampled_ticks=60, tier="A",
                   segments=[("sampled", 140, 200)], marks={"reached": 190}))  # fmt: skip
    rnd = L.to_round(r, "bc1_s3", "h", {"walk_speed": 0.3}, "sig")
    text = "\n".join(BB.card_text(rnd))
    assert "tier A" in text and "takeover at tick 140" in text and "handback at tick 220" in text
    assert "fallback share 0.25" in text and "sampled:140-200" in text and "walk_speed=0.3" in text
    assert "123456" not in text and "scene" not in text.split("instruction")[0]
    held = L.to_round(row(result(teacher_ticks=600, handback_tick=None, tier="B")), "bc2_s1", "h", {}, "sig")
    assert "no handback" in "\n".join(L.card_text(held))
    assert "Pick up the box from the table" in "\n".join(L.card_text(rnd))


def test_the_rows_module_is_picked_by_the_round_key():
    rnd = L.to_round(row(result()), "bc1_s3", "h", {}, "sig")
    assert BB.rows_module_of([rnd]) == "bench_locoman"
    blank = R.blank("bc1_s4", "guard: R4", "h", {}, "sig", "guard", L.ROW_KEY, L.CONTROLLER)
    assert BB.rows_module_of([blank]) == "bench_locoman" and L.card_text(blank)[0].startswith("## bc1_s4")
    assert BB.rows_module_of([{"seeded": {}}]) == "bench_seeded" and BB.rows_module_of([{"lml": {}}]) == "bench_lml"
    assert BB.rows_module_of([{"simple": {}}]) == "bench_simple"


@pytest.mark.parametrize(
    "text,leak",
    [
        ("bc1/A/104", True),
        ("bc6/S/140", True),
        ("bc1/E/3", True),
        ("bc1/P/3", False),
        ("split eval_official", True),
        ("third_party/LocoMan/eval", True),
        ("docs/handoff/locoman-rsi-teacher-plan-20261215.md", True),
        ("outputs/locoman_bench_pools/train_raw", True),
        ("the student failed and the teacher handed back", False),
    ],
)
def test_leak_patterns(text, leak):
    assert any(re.search(p, text) for p in L.LEAK) == leak


def test_forbidden_paths_and_roles_files_are_clean():
    assert "third_party/LocoMan" in L.FORBIDDEN_PATHS and "outputs/locoman_bench_pools" in L.FORBIDDEN_PATHS
    assert any(p.startswith("docs/handoff/locoman-rsi-teacher-plan") for p in L.FORBIDDEN_PATHS)
    for f in ("rules_notes/locoman.md", "families/locoman_bc.json", "families/locoman_bc_tasks.jsonl"):
        t = (RSI / f).read_text()
        assert not [p for p in L.LEAK if re.search(p, t)], f


def test_segment_controllers_are_named():
    """The teacher's integer segment ids (0 student ... 4 fallback) reach the row as names; names pass through."""
    t = record.teacher_of(dict(tier="A", segments=[(0, 0, 50), (4, 50, 301), (2, 301, 341), ("sampled", 341, 400)]))
    assert t["segments"] == [["student", 0, 50], ["fallback", 50, 301], ["handback", 301, 341], ["sampled", 341, 400]]


PLACED = dict(judge="placed", official_done=True, placed_ticks=12,
              placed_checks=[dict(valid=True, supported=True, centered=True, released=False, still=False, upright=True)])  # fmt: skip


def test_the_row_and_the_card_say_what_the_placed_judge_missed():
    assert row(result())["judge"] == dict(kind="official")
    # an error row had no episode, so no judge ran
    assert record.error_row(record.row_fields("bc1/P/0", "bc1", "P", 0), "x", 1.0, {})["judge"] == dict(kind="none")
    r = row(result(teacher_ticks=30, handback_tick=170, judge_summary=PLACED))
    assert r["judge"] == dict(kind="placed", official_done=True, placed_ticks=12, checks=PLACED["placed_checks"])
    rnd = L.to_round(r, "bc1_s3", "h", {}, "sig")
    assert rnd["locoman"]["judge"] == r["judge"]
    text = "\n".join(L.card_text(rnd))
    assert "placed judge: the official success was seen; placed for 12 ticks" in text
    assert "checks failing at the last tick: released, still" in text and "check: the judge False" in text
    never = row(result(teacher_ticks=30, handback_tick=170, judge_summary=dict(PLACED, official_done=False)))
    assert "the official success was never seen" in "\n".join(L.card_text(L.to_round(never, "bc1_s3", "h", {}, "sig")))
    assert "placed judge" not in "\n".join(
        L.card_text(L.to_round(row(result(teacher_ticks=30)), "bc1_s3", "h", {}, "sig"))
    )
    odd = dict(r, judge=dict(kind="placed", official_done=True, checks=[{"released": 0, "x": "y"}, "junk"], extra=[1]))
    assert L.public(odd)["judge"] == dict(kind="placed", official_done=True, checks=[{"released": False, "x": True}])
