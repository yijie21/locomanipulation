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


def test_the_release_height_is_the_underside_above_the_cartons_floor_when_the_carrying_hand_left():
    from locomani.tasks.scene.episode import ReleaseHeight

    floor = 0.371 + 0.01  # the carton stands on the platform: its inner floor is one wall above the top
    goal = ["in(X, C)", "released(X)", "on(C, A)"]
    rel = ReleaseHeight(goal, META)
    assert (rel.key, rel.box, rel.value) == ("X", "C", None)
    rel.feed(1.0, state((0.5, 0.0, 0.42)))  # never touched yet
    rel.feed(1.1, state((0.5, 0.0, 0.42), touching=["right"]))  # a grasp that misses: X stays where it stood
    rel.feed(1.2, state((0.5, 0.0, 0.42)))
    rel.feed(1.3, state((0.5, 0.0, 0.42)))
    assert rel.value is None  # (until 2026-12-10 this wrote a height for an object never picked up)
    rel.feed(2.0, state((0.5, 0.0, 0.60), touching=["right"]))
    rel.feed(2.5, state((0.2, 0.0, 0.80)))  # one sample without contact in the carry: still the same hold
    rel.feed(3.0, state((0.0, 0.0, floor + 0.30 + 0.05), touching=["right"]))  # 30 cm above the floor, still held
    assert rel.value is None
    rel.feed(3.1, state((0.0, 0.0, floor + 0.20 + 0.05)))  # let go: the height is the last touched sample's
    rel.feed(3.2, state((0.0, 0.0, floor + 0.05)))
    assert rel.t == 3.0 and rel.value == pytest.approx(0.30, abs=1e-6)
    rel.feed(5.0, state((0.0, 0.0, floor + 0.05), touching=["left"]))  # the hand brushes X on its way out
    rel.feed(5.1, state((0.0, 0.0, floor + 0.05)))
    rel.feed(5.2, state((0.0, 0.0, floor + 0.05)))
    assert rel.t == 3.0 and rel.value == pytest.approx(0.30, abs=1e-6)  # (until 2026-12-10: 0, the brush's)
    rel.feed(6.0, state((0.0, 0.0, floor + 0.05), touching=["left"]))  # picked again and put down elsewhere in it
    rel.feed(6.5, state((0.1, 0.0, floor + 0.10 + 0.05), touching=["left"]))
    rel.feed(6.6, state((0.1, 0.0, floor + 0.05)))
    rel.feed(6.7, state((0.1, 0.0, floor + 0.05)))
    assert rel.t == 6.5 and rel.value == pytest.approx(0.10, abs=1e-6)  # a second carry is the round's release
    held = ReleaseHeight(goal, META)  # carried and never let go: nothing to record
    held.feed(1.0, state((0.5, 0.0, 0.60), touching=["right"]))
    held.feed(1.1, state((0.3, 0.0, 0.70)))
    held.feed(1.2, state((0.0, 0.0, floor + 0.30 + 0.05), touching=["right"]))
    assert held.value is None
    other = ReleaseHeight(["held(X)", "lifted(X, 0.20, 60)"], META)  # not a place goal: nothing recorded
    other.feed(1.0, state((0.0, 0.0, 0.5), touching=["right"]))
    assert other.key is None and other.value is None


SURF = {"xy": [0.0, 0.0], "half_extent": [0.6, 0.45], "flat_half_extent": [0.6, 0.45], "yaw": 0.0, "top": 0.371}
CARTON = {"surface": "A", "box": BOX, "init_pos": [0.0, 0.0, 0.536], "init_quat": IDENT, "free": True}
MUG = {"surface": "A", "box": {"half_extent": [0.04, 0.04, 0.05]}, "init_pos": [0.0, 0.3, 0.42], "init_quat": IDENT,
       "free": True}  # fmt: skip
START_META = {"surfaces": {"A": SURF}, "objects": {"C": CARTON, "M": MUG}}
WANT = {"depth_m": [0.18, 0.31], "yaw_deg": [85, 90], "edge": "-y", "front_clear": True}


def test_the_front_strip_runs_from_the_cartons_near_face_to_its_edge_as_wide_as_the_carton():
    from locomani.tasks.scene import start as S

    fp = (np.array([0.1, -0.20]), np.array([0.225, 0.16]), 0.0)  # long side along the -y edge, centre 0.25 m in
    ((c, half, yaw),) = S.front_strip(SURF, fp)
    assert np.allclose(c, [0.1, -0.405]) and np.allclose(sorted(half), [0.045, 0.225])  # 9 cm deep, 45 cm wide
    assert S.front_strip(SURF, (np.array([0.1, -0.29]), np.array([0.225, 0.16]), 0.0)) == []  # flush with the edge


def test_a_carton_with_front_clear_is_never_placed_behind_an_object_that_stays():
    from locomani.tasks.scene import start as S

    blocker = (np.array([0.0, -0.44]), np.array([0.6, 0.005]), 0.0)  # a bar along the whole -y edge
    plain_want = {k: v for k, v in WANT.items() if k != "front_clear"}
    for seed in range(5):
        assert S.place_on_surface(START_META, "C", np.random.default_rng(seed), [], WANT, fixed=[blocker]) is None
        spot = S.place_on_surface(START_META, "C", np.random.default_rng(seed), [], WANT, fixed=[])
        assert spot is not None
        # without the option the bar does not matter
        assert S.place_on_surface(START_META, "C", np.random.default_rng(seed), [], plain_want, fixed=[blocker])


def test_the_sampler_takes_front_clear_only_as_an_objects_own_condition():
    from locomani.tasks.scene import start as S

    with pytest.raises(KeyError):
        S.sample_start(START_META, None, None, ["C"], np.random.default_rng(0), seed=0,
                       placement={"front_clear": True})  # fmt: skip
    with pytest.raises(KeyError):
        S.sample_start(START_META, None, None, ["C"], np.random.default_rng(0), seed=0,
                       placement={"objects": {"C": {"front": True}}})  # fmt: skip


def gso_meta(which):
    from test_gso_family import META as FAMILY_META

    meta = json.loads(json.dumps(FAMILY_META))
    meta["gso"].update(picks=which, scene=f"logistics_room_gso_{which}", seed=3)
    meta["surfaces"] = {"A": {}}
    for o in meta["objects"].values():
        o["surface"] = "A"
    return meta


def test_a_place_row_puts_the_object_in_the_carton_lets_go_and_keeps_the_carton_on_the_platform():
    import gso_family as GF

    meta = gso_meta("single_place")
    rows = GF.place_rows(meta, "single", 0.35)
    assert [r["id"] for r in rows] == ["place_gso_0001"]  # not the carton itself, not a two-hand object
    r = rows[0]
    assert r["goal"] == ["in(gso_0001, nor_cal_box)", "released(gso_0001)", "on(nor_cal_box, A)"]
    assert all(parse(g) for g in r["goal"])
    assert (r["hold_s"], r["judge_s"]) == (2.0, 5.0)
    assert r["placement"] == {
        "depth_m": [0.0, 0.35], "shuffle_others": True,
        "objects": {"nor_cal_box": {"depth_m": [0.18, 0.31], "yaw_deg": [85, 90], "front_clear": True}},
    }  # fmt: skip
    assert "red mug" in r["prompts"][0] and "box" in r["prompts"][0] and "one hand" in r["prompts"][0]
    two = GF.place_rows(meta, "bimanual", 0.35)
    assert [r["id"] for r in two] == ["place_gso_0002"] and "both hands" in two[0]["prompts"][0]
    assert two[0]["placement"]["hands_clear_m"] == GF.HANDS_CLEAR_M  # the hugged object's corridors, not the carton's
    assert "hands_clear_m" not in two[0]["placement"]["objects"]["nor_cal_box"]
    del meta["objects"]["nor_cal_box"]
    with pytest.raises(SystemExit, match="nor_cal_box"):  # nothing to put it into
        GF.place_rows(meta, "single", 0.35)
