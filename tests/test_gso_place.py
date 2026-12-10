"""TODO 62 (user 2026-12-09): the place tasks' pieces -- the `released` predicate, the release height a round records,
the carton's clear front in a start, the place rows of the hand-picked scenes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "rsi"))

from locomani.scene_discovery.predicates import compile_goal, parse  # noqa: E402

BOX = {"half_extent": [0.225, 0.16, 0.165], "centre": [0.0, 0.0, 0.0], "wall": 0.01}
META = {
    "surfaces": {"A": {"xy": [0.0, 0.0], "half_extent": [0.6, 0.45], "yaw": 0.0, "top": 0.371}},
    "objects": {
        "X": {"box": {"half_extent": [0.03, 0.03, 0.05]}, "surface": "A"},
        "C": {"box": BOX, "container": True, "surface": "A"},
    },
}
IDENT = [1.0, 0.0, 0.0, 0.0]


def state(x_pos, touching=(), c_pos=(0.0, 0.0, 0.371 + 0.165)):
    return {"objects": {"X": {"pos": list(x_pos), "quat": IDENT, "touching": list(touching), "gripped": []},
                        "C": {"pos": list(c_pos), "quat": IDENT, "touching": [], "gripped": []}}}  # fmt: skip


def test_released_holds_when_no_hand_touches_the_object():
    assert parse("released(X)").args == ("X",)
    check = compile_goal(["released(X)"], META)
    assert check(state((0.0, 0.0, 0.5))) == (True, "")
    ok, why = check(state((0.0, 0.0, 0.5), touching=["right"]))
    assert not ok and why == "[goal] released(X): the right hand touches it"
    ok, why = check(state((0.0, 0.0, 0.5), touching=["left", "right"]))
    assert not ok and "left and right hand" in why
    with pytest.raises(ValueError):
        compile_goal(["released(Nope)"], META)  # the key is checked against the scene file
    with pytest.raises(ValueError):
        parse("released(X, C)")


def test_the_place_goal_is_in_released_and_the_carton_still_on_the_platform():
    goal = ["in(X, C)", "released(X)", "on(C, A)"]
    check = compile_goal(goal, META)
    inside = (0.0, 0.0, 0.371 + 0.01 + 0.05)  # resting on the carton's inner floor
    assert check(state(inside)) == (True, "")
    assert check(state(inside, touching=["left"]))[1].startswith("[goal] released(X)")
    assert check(state((0.5, 0.0, 0.42)))[1].startswith("[goal] in(X, C)")
    fallen = (0.0, 0.0, 0.165)  # the carton on the floor, X in it
    ok, why = check(state((0.0, 0.0, 0.01 + 0.05), c_pos=fallen))
    assert not ok and why.startswith("[goal] on(C, A)")


def test_the_release_height_is_the_underside_above_the_cartons_floor_when_the_last_hand_left():
    from locomani.tasks.scene.episode import ReleaseHeight

    floor = 0.371 + 0.01  # the carton stands on the platform: its inner floor is one wall above the top
    rel = ReleaseHeight(["in(X, C)", "released(X)", "on(C, A)"], META)
    assert (rel.key, rel.box, rel.value) == ("X", "C", None)
    rel.feed(1.0, state((0.5, 0.0, 0.42)))  # never touched yet
    rel.feed(2.0, state((0.5, 0.0, 0.60), touching=["right"]))
    rel.feed(3.0, state((0.0, 0.0, floor + 0.30 + 0.05), touching=["right"]))  # 30 cm above the floor, still held
    assert rel.value is None
    rel.feed(3.1, state((0.0, 0.0, floor + 0.20 + 0.05)))  # let go: the height is the last touched sample's
    assert rel.t == 3.0 and rel.value == pytest.approx(0.30, abs=1e-6)
    rel.feed(5.0, state((0.0, 0.0, floor + 0.05), touching=["left"]))  # touched again and let go again: the last one
    rel.feed(5.1, state((0.0, 0.0, floor + 0.05)))
    assert rel.t == 5.0 and rel.value == pytest.approx(0.0, abs=1e-6)
    other = ReleaseHeight(["held(X)", "lifted(X, 0.20, 60)"], META)  # not a place goal: nothing recorded
    other.feed(1.0, state((0.0, 0.0, 0.5), touching=["right"]))
    assert other.key is None and other.value is None
