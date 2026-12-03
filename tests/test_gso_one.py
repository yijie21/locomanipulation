"""scripts/rsi/gso_one.py (TODO 57, user 2026-12-02): mode 4's first step -- the candidate objects of the two
hand-picked families, and the one-task family `make` writes for one of them."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RSI = REPO / "scripts" / "rsi"
sys.path.insert(0, str(RSI))

import gso_one as G  # noqa: E402

KEEP_TAIL = ["scripts/rsi/knowledge.py", "scripts/rsi/knowledge"]


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1) if not isinstance(obj, str) else obj)


def _parent(root: Path, name: str, scene: str, plan: str, base_plan: str, objects: dict, prefix: str) -> None:
    """A parent family as gso_family.write_picked writes it, its tasks file and its scene file."""
    tasks_file = f"scripts/rsi/families/{name}_tasks.jsonl"
    rows = [dict(id=f"{prefix}_{k}", goal=[f"held({k})", f"lifted({k}, 0.20, 60)"], prompts=[f"lift the {k}"],
                 room="logistics_room", placement={"depth_m": [0.0, 0.35], "shuffle_others": True},
                 hold_s=2.0, judge_s=5.0) for k in objects]  # fmt: skip
    _write(root / tasks_file, "".join(json.dumps(r) + "\n" for r in rows))
    keep = ["Makefile", "scripts/rsi/loop.py", *KEEP_TAIL, plan, base_plan, f"scripts/rsi/families/{name}.json",
            tasks_file]  # fmt: skip
    _write(root / "scripts" / "rsi" / "families" / f"{name}.json", dict(
        name=name, about="parent", scene=f"outputs/scene_discovery/{scene}", scene_note=f"{scene} note",
        tasks_file=tasks_file, tasks=[r["id"] for r in rows],
        spawn={"rooms": "all", "distance_m": [0.5, 4.0], "face_target_deg": [-80, 80]}, hold_s=2.0, judge_s=5.0,
        stop_rate=0.95, max_wall_h=20.0, max_run_iters=5, compose="program", stop_no_progress=2,
        pool_per_task={"diag": 3, "accept": 10, "sealed": 10}, pools={}, plan=plan, skills_note="main library",
        sandbox=dict(seed=None, keep=keep, closure=["loop"], strip=["configs/eval"], scene_exclude=["lint.json"])))  # fmt: skip
    meta = {"objects": {k: dict(free=True, semantic=dict(phrase=v[0], mass_kg=v[1], graspable=prefix),
                                box=dict(half_extent=v[2])) for k, v in objects.items()}}  # fmt: skip
    meta["objects"]["A"] = dict(free=False)
    _write(root / "outputs" / "scene_discovery" / scene / "scene_meta.json", meta)


@pytest.fixture
def layout(tmp_path):
    _parent(tmp_path, "gso_single_grasp", "logistics_room_gso_single", "scripts/rsi/plans/gso_single_grasp.md",
            "scripts/rsi/plans/gso_grasp.md",
            {"gso_0001": ("red mug", 0.09, [0.06, 0.045, 0.07]), "gso_0002": ("blue box", 0.3, [0.1, 0.03, 0.05])},
            "pick")  # fmt: skip
    _parent(tmp_path, "gso_bimanual_lift", "logistics_room_gso_bimanual", "scripts/rsi/plans/gso_bimanual_lift.md",
            "scripts/rsi/plans/gso_bimanual.md",
            {"nor_cal_box": ("open cardboard box", 0.3, [0.225, 0.16, 0.165]),
             "gso_0009": ("lunch cooler", 0.3, [0.15, 0.1, 0.1])}, "lift")  # fmt: skip
    return tmp_path, tmp_path / "scripts" / "rsi" / "families"


def test_the_candidates_are_both_parents_tasks_in_order_with_kind_size_and_mass(layout):
    root, fams = layout
    cands = G.candidates(fams, root)
    assert [(c["key"], c["family"], c["kind"], c["task"]) for c in cands] == [
        ("gso_0001", "gso_single_grasp", "single", "pick_gso_0001"),
        ("gso_0002", "gso_single_grasp", "single", "pick_gso_0002"),
        ("nor_cal_box", "gso_bimanual_lift", "bimanual", "lift_nor_cal_box"),
        ("gso_0009", "gso_bimanual_lift", "bimanual", "lift_gso_0009"),
    ]
    assert cands[0]["size_cm"] == [12.0, 9.0, 14.0] and cands[0]["mass_kg"] == 0.09
    assert cands[2]["phrase"] == "open cardboard box"


def test_make_writes_a_one_task_family_from_the_empty_package_with_the_agreed_pools_and_stops(layout):
    root, fams = layout
    out = G.make("gso_0002", fams, root)
    assert out["family"] == "gso_one_gso_0002" and out["parent"] == "gso_single_grasp"
    fam = json.loads((fams / "gso_one_gso_0002.json").read_text())
    parent = json.loads((fams / "gso_single_grasp.json").read_text())
    # the parent's task row as it is, the parent's scene and spawn
    row = [json.loads(x) for x in (fams / "gso_one_gso_0002_tasks.jsonl").read_text().splitlines()]
    parent_rows = [json.loads(x) for x in (fams / "gso_single_grasp_tasks.jsonl").read_text().splitlines()]
    assert row == [r for r in parent_rows if r["id"] == "pick_gso_0002"]
    assert (
        fam["tasks"] == ["pick_gso_0002"] and fam["tasks_file"] == "scripts/rsi/families/gso_one_gso_0002_tasks.jsonl"
    )
    assert (fam["scene"], fam["scene_note"], fam["spawn"]) == (parent["scene"], parent["scene_note"], parent["spawn"])
    assert (fam["hold_s"], fam["judge_s"], fam["compose"]) == (2.0, 5.0, "program")
    # user Q8 and Q9: 15 / 80 / 100 starts, 95 %, 5 iterations, 10 h, 2 iterations without progress
    assert fam["pool_per_task"] == {"diag": 15, "accept": 80, "sealed": 100}
    base = G.POOL_SEED + G.SEED_STEP * 1  # the second candidate
    assert fam["pools"] == {"diag": {"seed": base, "n": 15}, "accept": {"seed": base + 100_000, "n": 80},
                            "sealed": {"seed": base + 200_000, "n": 100}}  # fmt: skip
    assert {k: fam[k] for k in G.STOPS} == {"stop_rate": 0.95, "max_wall_h": 10.0, "max_run_iters": 5,
                                            "stop_no_progress": 2}  # fmt: skip
    # the empty seed, said in the note and the about (rules.md 24: the about names the new skill)
    assert fam["sandbox"]["seed"] == "scripts/rsi/seeds/atomic"
    assert "starts empty" in fam["about"] and fam["about"].endswith("new skills: the one-hand pick and lift")
    assert "gso_0002 = blue box" in fam["about"] and "with one hand" in fam["about"]
    assert "the other 3 objects" not in fam["about"] and "the other 1 objects" in fam["about"]
    assert "seed was empty" in fam["skills_note"]
    # the parent's own plan and files leave the keep list; the base plan, the shared plan and the own files are in
    keep = fam["sandbox"]["keep"]
    assert "scripts/rsi/plans/gso_single_grasp.md" not in keep
    assert "scripts/rsi/families/gso_single_grasp.json" not in keep
    assert "scripts/rsi/families/gso_single_grasp_tasks.jsonl" not in keep
    for k in ("scripts/rsi/plans/gso_grasp.md", G.PLAN, "scripts/rsi/families/gso_one_gso_0002.json",
              "scripts/rsi/families/gso_one_gso_0002_tasks.jsonl", *KEEP_TAIL):  # fmt: skip
        assert keep.count(k) == 1, k
    assert {k: fam["sandbox"][k] for k in ("closure", "strip", "scene_exclude")} == {
        k: parent["sandbox"][k] for k in ("closure", "strip", "scene_exclude")
    }
    assert fam["plan"] == G.PLAN
    assert fam["one_object"] == dict(parent="gso_single_grasp", task="pick_gso_0002", object="gso_0002",
                                     phrase="blue box", kind="single")  # fmt: skip


def test_a_two_hand_object_gets_the_two_hand_base_plan_and_skill(layout):
    root, fams = layout
    G.make("nor_cal_box", fams, root)
    fam = json.loads((fams / "gso_one_nor_cal_box.json").read_text())
    assert fam["one_object"]["kind"] == "bimanual" and fam["tasks"] == ["lift_nor_cal_box"]
    assert "with both hands" in fam["about"] and fam["about"].endswith("new skills: the two-hand lift")
    assert "scripts/rsi/plans/gso_bimanual.md" in fam["sandbox"]["keep"]
    assert "scripts/rsi/plans/gso_grasp.md" not in fam["sandbox"]["keep"]
    assert fam["pools"]["diag"]["seed"] == G.POOL_SEED + G.SEED_STEP * 2


def test_an_unknown_object_is_refused_and_make_is_repeatable(layout):
    root, fams = layout
    with pytest.raises(SystemExit, match="not an object of gso_single_grasp or gso_bimanual_lift"):
        G.make("gso_9999", fams, root)
    G.make("gso_0001", fams, root)
    first = (fams / "gso_one_gso_0001.json").read_text()
    G.make("gso_0001", fams, root)
    assert (fams / "gso_one_gso_0001.json").read_text() == first


def test_list_adds_a_column_per_sealed_summary(layout, tmp_path):
    root, fams = layout
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(dict(final="03_x", versions={"03_x": dict(per_task={"pick_gso_0001": "6/10"})})))
    text = G.table(G.candidates(fams, root), [summary])
    lines = text.splitlines()
    assert lines[0].split()[:6] == ["key", "family", "task", "size_cm", "mass_kg", "sealed[0]"]
    assert lines[1].split()[:6] == ["gso_0001", "gso_single_grasp", "pick_gso_0001", "12x9x14", "0.090", "6/10"]
    assert lines[2].split()[5] == "-"
    assert lines[-1] == f"sealed[0] = {summary} (its final version)"


SCENES = REPO / "outputs" / "scene_discovery"
TRACKED = sorted(p.stem for p in (RSI / "families").glob(f"{G.PREFIX}*.json"))


@pytest.mark.skipif(not (SCENES / "logistics_room_gso_single").is_dir() or not (SCENES / "logistics_room_gso_bimanual").is_dir(),
                    reason="the hand-picked scenes are not built here")  # fmt: skip
@pytest.mark.parametrize("name", TRACKED)
def test_every_tracked_one_object_family_is_what_make_writes_from_the_tracked_parents(name, tmp_path):
    key = name[len(G.PREFIX) :]
    G.make(key, out_dir=tmp_path)
    for f in (f"{name}.json", f"{name}_tasks.jsonl"):
        assert (tmp_path / f).read_text() == (RSI / "families" / f).read_text(), f


def test_the_examples_are_tracked_and_the_one_object_seed_block_is_no_other_familys():
    """Mode 4's pool seeds are POOL_SEED + 1000 x index + 0 / 100000 / 200000: a block of 300000 no other family
    draws from (some older families share seeds with each other on purpose, e.g. grasp_atomic_past)."""
    assert {"gso_one_gso_0016", "gso_one_nor_cal_box"} <= set(TRACKED)
    block = range(G.POOL_SEED, G.POOL_SEED + 300_000)
    own: dict[int, str] = {}
    for p in sorted((RSI / "families").glob("*.json")):
        for pool, spec in (json.loads(p.read_text()).get("pools") or {}).items():
            seed = spec.get("seed")
            if seed is None:
                continue
            if p.stem.startswith(G.PREFIX):
                assert seed in block and seed not in own, f"{p.stem} {pool} seed {seed} ({own.get(seed)})"
                own[seed] = f"{p.stem} {pool}"
            else:
                assert seed not in block, f"{p.stem} {pool} seed {seed} is in the one-object block"


def test_the_shared_plan_has_the_sections_the_role_prompts_cite():
    text = (REPO / G.PLAN).read_text()
    assert [int(n) for n in re.findall(r"^## (\d+)\.", text, re.M)] == [0, 2, 3, 4, 7, 8]
    for base in G.BASE_PLAN.values():
        assert Path(base).name in text and (REPO / base).is_file()
    assert "seeds/atomic" in text and "squeeze" in text
