"""The solo bed is registered beside the handback bed: its switches resolve, the loop's adapter table and family file agree
with it, its rows module turns a solo row into a round and a card (the two failure records, no root seed), its leak
patterns cover both beds' pools, and its rules note reads as the roles' sections."""

import copy
import io
import json
import re
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RSI = REPO / "scripts" / "rsi"
sys.path.insert(0, str(RSI))

import backend_bench as BB  # noqa: E402
import bench_locoman as L  # noqa: E402
import bench_locoman_solo as LS  # noqa: E402
import bench_pools as BP  # noqa: E402
import bench_rows as R  # noqa: E402
import rules_build as RB  # noqa: E402

from locomani import profiles  # noqa: E402
from locomani.bench import BENCHES, registry, resolve  # noqa: E402
from locomani.bench import __main__ as bench_cli  # noqa: E402
from locomani.bench.locoman import record  # noqa: E402
from locomani.bench.locoman.config import KINDS, POOLS, TASKS, check_scope, pool_size  # noqa: E402
from locomani.bench.locoman_solo import SPEC  # noqa: E402
from locomani.bench.locoman_solo import run as RUN  # noqa: E402

FAM = {"bench": {"name": "locoman_solo"}}
STUDENT = dict(
    **{"class": "dropped"}, stop="timeout", end_tick=1000, stage=1, stages=2, fell=False, official_tick=None,
    placed_ticks=0, lifted=True, touch_tick=210, lift_tick=260, carry_ticks=140, drop_tick=420, held_at_end=False,
    max_rise_m=0.31, box_moved_m=0.52, target_gap_m=0.874, failing_checks=["centered", "supported"],
    loss_ticks=[400, 401, 402, 403, 404, 405, 406], box_start=[0.5, 0.0, 0.82], box_end=[0.71234, 0.2, 0.1],
    scene_idx=7, ep_seed=123456, note={"x": 1},
)  # fmt: skip
PLACED = dict(judge="placed", official_done=True, placed_ticks=12,
              placed_checks=[dict(valid=True, supported=True, centered=True, released=False, still=False, upright=True)])  # fmt: skip
ENTRY = dict(scene_idx=7, rep=1, ep_seed=123456, tick=140, student_outcome="timeout", student_steps=900)


def result(**kw):
    base = dict(success=False, outcome="timeout", fell=False, takeover_tick=140, handback_tick=None, end_tick=1000,
                tier="B", teacher_ticks=300, fallback_ticks=0, sampled_ticks=0, segments=[(0, 0, 140), (3, 140, 1000)],
                marks={"lifted": 300}, notes=[], alerts=[], screen=None, actions=None, error=None, end="returned",
                return_tick=440, block_ticks=0, hold_ticks=560, student_failure=STUDENT,
                teacher_failure={"class": "not_placed", "stop": "timeout", "end_tick": 1000, "official_tick": 600,
                                 "failing_checks": ["released", "still"]},
                judge_summary=PLACED)  # fmt: skip
    return {**base, **kw}


def row(res, eid="bc1/P/3"):
    key, letter, n = eid.split("/")
    base = record.row_fields(eid, key, letter, int(n))
    extra = dict(package="abc", setting={}, mode="solo", solo=RUN.solo_of(res))
    return record.make_row(base, res, RUN.verdict(res), ENTRY, {"plan": "lift"}, 12.5, extra)


def test_the_bench_is_registered_beside_the_handback_bed():
    assert {"locoman", "locoman_solo"} <= set(BENCHES) and profiles.names("bench") == sorted(BENCHES)
    assert registry.spec("locoman_solo") is SPEC and registry.spec("locoman") is not SPEC
    o = resolve("locoman_solo").options
    assert (o.bench, o.target, o.sensor, o.self_pose, o.controller_root, o.controller) == (
        "locoman_solo",
        "truth",
        "none",
        "truth",
        "truth",
        "native",
    )
    check_scope(o)
    out = io.StringIO()
    with redirect_stdout(out):
        bench_cli.main(["table"])
    assert "LocoMan solo (locoman_solo)" in out.getvalue() and "LocoMan (locoman)" in out.getvalue()


def test_the_adapter_entry_matches_the_bed():
    ad, old = BB.ADAPTERS["locoman_solo"], BB.ADAPTERS["locoman"]
    assert ad["module"] == "locomani.bench.locoman_solo" and ad["rows"] == "bench_locoman_solo" and ad["units"] == 1
    assert ad["pool_mode"] == "seeds" and ad["stub_file"] == "skill.py"
    assert ad["pool_sizes"] == {k: pool_size(k) for k in KINDS} == old["pool_sizes"]
    assert set(ad["tasks"]) == set(TASKS) and set(ad["own"]) == set(old["own"])
    assert (REPO / ad["seed"]).resolve() == RUN.SEED_DIR.resolve() and (REPO / ad["guard"]).is_file()
    assert ad["seed"] != old["seed"] and ad["guard"] != old["guard"]
    for pattern in (*ad["files"], *ad["hash_files"]):
        assert list(REPO.glob(pattern)), pattern
    assert any("locoman/solo/" in p for p in ad["files"]) and "configs/bench/locoman_solo.yaml" in ad["hash_files"]
    assert BP.id_refusal(ad, "bc1/E/0") and BP.id_refusal(ad, "bc1/P/60") and BP.id_refusal(ad, "nope/P/0")
    assert BP.id_refusal(ad, "bc1/P/59") is None and BP.id_refusal(ad, "bc6/S/159") is None
    assert RB.BENCH_NAME["locoman_solo"] != RB.BENCH_NAME["locoman"] and "solo" in RB.BENCH_NAME["locoman_solo"]
    # one LocoMan bed at a time, whichever the mode: the loop's jobs of both families wait on the same lock file
    locks = [
        [s for s in BB.bench_sets(BB.load(name), "/x/run", full) if s.startswith("lock_file=")]
        for name in ("locoman_solo", "locoman_bc")
        for full in (False, True)
    ]
    assert len(locks[0]) == 1 and locks[0][0].endswith("/locoman.lock") and all(x == locks[0] for x in locks)


def test_the_family_file_and_the_hidden_blocks(tmp_path):
    fam = json.loads((RSI / "families" / "locoman_solo.json").read_text())
    old = json.loads((RSI / "families" / "locoman_bc.json").read_text())
    assert fam["name"] == "locoman_solo" and fam["backend"] == "bench" and fam["bench"]["name"] == "locoman_solo"
    assert fam["tasks"] == ["bc1", "bc3", "bc6"] and fam["bench"]["python"] == old["bench"]["python"]
    assert "docs/locoman_solo.md" in fam["bench"]["about_python"]
    assert fam["caps"] == old["caps"] and fam["pools"] == old["pools"]  # the gate and the pool blocks are the same
    assert fam["rules"] == "scripts/rsi/rules_notes/locoman_solo.md" and fam["tasks_file"].endswith(
        "locoman_solo_tasks.jsonl"
    )
    assert (RSI / "families" / "locoman_solo_tasks.jsonl").read_text() == (
        RSI / "families" / "locoman_bc_tasks.jsonl"
    ).read_text()
    assert BB.seeded(fam)
    BB.check_bench(fam)
    assert BB.rows_module(BB.load("locoman_solo")) is LS
    ad = BB.ADAPTERS["locoman_solo"]
    for pool, letter in (("diag", "P"), ("accept", "A"), ("sealed", "S")):
        out = tmp_path / pool
        res = BP.draw(fam, ad, pool, out)
        ids = [json.loads(p.read_text())["episode_id"] for p in sorted(out.glob("*_s*.json"))]
        assert res["written"] == fam["pools"][pool]["n"] == len(ids)
        first, size = POOLS[letter]
        for eid in ids:
            task, let, n = eid.split("/")
            assert let == letter and first <= int(n) < first + size and task in fam["tasks"], eid
    keep = fam["sandbox"]["keep"]
    for f in (
        "scripts/rsi/bench_locoman_solo.py",
        "scripts/rsi/bench_locoman.py",
        "scripts/rsi/bench_seeded.py",
        "scripts/rsi/rules_notes/locoman_solo.md",
        "scripts/rsi/families/locoman_solo.json",
        "scripts/rsi/families/locoman_solo_tasks.jsonl",
    ):
        assert f in keep and (REPO / f).exists(), f
    for f in ("scripts/rsi/rules_notes/locoman.md", "scripts/rsi/families/locoman_bc.json"):
        assert f not in keep, f  # the handback family's note and file stay out of a solo sandbox


def test_a_later_round_starts_from_an_earlier_solo_rounds_final_package(tmp_path, monkeypatch):
    from locomani.bench.locoman_solo import guard

    fam = copy.deepcopy(BB.load("locoman_solo"))
    root = tmp_path / "root"
    root.mkdir()
    for d in ("src", "configs"):
        (root / d).symlink_to(REPO / d)
    fam["bench"]["root"] = str(root)
    assert BB.base_rel(fam) == BB.ADAPTERS["locoman_solo"]["seed"]
    seed = REPO / BB.ADAPTERS["locoman_solo"]["seed"]
    rel = "outputs/locoman/solo/round1/teacher_final/skills"
    shutil.copytree(seed, root / rel, ignore=shutil.ignore_patterns("__pycache__"))
    (root / rel / "skill.py").write_text((seed / "skill.py").read_text() + "\n# solo round 1 final package\n")
    fam["bench"]["seed"] = rel
    BB.check_bench(fam)
    assert BB.base_dir(fam) == (root / rel).resolve()
    monkeypatch.setenv("RSI_PACKAGE_ROOT", str(tmp_path / "state"))
    pkg = BB.ensure_package(fam)
    assert "# solo round 1 final package" in (pkg / "skill.py").read_text()
    assert guard.check(BB.base_dir(fam), pkg)["ok"]
    dest = tmp_path / "sandbox"
    (dest / "scripts/rsi/families").mkdir(parents=True)
    (dest / "scripts/rsi/families/locoman_solo.json").write_text(json.dumps(fam))
    BB.sandbox(dest, fam)
    nest = dest / fam["sandbox"]["dir"]
    assert "# solo round 1 final package" in (nest / rel / "skill.py").read_text()
    for f in ("src/locomani/locoman/solo/facade.py", "src/locomani/locoman/solo/failure.py",
              "src/locomani/bench/locoman_solo/run.py", "src/locomani/locoman/teacher/motor.py"):  # fmt: skip
        assert (nest / f).is_file() and (nest / f).stat().st_mode & 0o222 == 0, f
    assert not (nest / "src/locomani/bench/locoman_solo/__main__.py").exists()
    assert BB.audit(dest) == []  # the roles' copy names no pool file and no hidden id
    (nest / "notes.txt").write_text("see outputs/locoman_solo_pools_round1/train_raw\n")
    (dest / "outputs/locoman_solo_pools_round1").mkdir(parents=True)
    found = BB.audit(dest)
    assert any("notes.txt" in x for x in found) and any(
        x.startswith("path outputs/locoman_solo_pools_round1") for x in found
    )


def test_to_round_keeps_the_solo_dict_and_drops_the_root_seed():
    win = row(result(success=True, outcome="success", end_tick=490, hold_ticks=50, teacher_failure={}))
    rnd = BB.to_round(win, "bc1_s3", "h", {"x": 1}, "sig", FAM)
    assert rnd["ok"] and rnd["task"] == "bc1" and rnd["failure_class"] == "" and rnd["why"] == ""
    assert rnd["teacher"]["tier"] == "B" and rnd["teacher"]["handback_tick"] is None and rnd["controller"] == "native"
    pub = rnd["locoman_solo"]
    assert "student" not in pub and "123456" not in json.dumps(rnd) and "scene_idx" not in json.dumps(rnd)
    s = pub["solo"]
    assert (s["end"], s["return_tick"], s["package_ticks"], s["block_ticks"], s["hold_ticks"]) == (
        "returned",
        440,
        300,
        0,
        50,
    )
    assert s["student_failure"]["class"] == "dropped" and s["student_failure"]["loss_ticks"] == [
        400,
        401,
        402,
        403,
        404,
    ]
    assert s["student_failure"]["box_end"] == [0.712, 0.2, 0.1] and "note" not in s["student_failure"]
    assert s["teacher_failure"] == {} and [x["step"] for x in rnd["steps"]] == ["takeover", "lifted"]
    lost = BB.to_round(row(result()), "bc1_s3", "h", {}, "sig", FAM)
    assert not lost["ok"] and lost["failure_class"] == "returned_early" and lost["why"].startswith("returned_early")
    assert lost["steps"][-1]["step"] == "after_lifted" and not lost["steps"][-1]["ok"] and lost["t_end"] == 20.0
    assert lost["locoman_solo"]["solo"]["teacher_failure"]["failing_checks"] == ["released", "still"]
    assert BB.rows_module_of([rnd]) == "bench_locoman_solo" and BB.rows_module_of([{"locoman": {}}]) == "bench_locoman"
    blank = R.blank("bc1_s4", "guard: R10", "h", {}, "sig", "guard", LS.ROW_KEY, LS.CONTROLLER)
    assert BB.rows_module_of([blank]) == "bench_locoman_solo" and LS.card_text(blank)[0].startswith("## bc1_s4")


def test_every_why_has_a_class_and_a_suggestion():
    cases = {
        "returned_early": result(),
        "budget": result(end="budget", teacher_ticks=2000),
        "timeout": result(end="episode_end", teacher_ticks=860),
        "short": result(end="episode_end", outcome="task_failure"),
        "fall": result(end="episode_end", outcome="robot_fell", fell=True),
        "error": result(end="error", outcome="error", error="Traceback: boom", tier="none"),
        "idle_ok": result(success=True, outcome="success", teacher_ticks=0, tier="none"),
    }
    for cls, res in cases.items():
        assert LS.to_round(row(res), "bc1_s3", "h", {}, "sig")["failure_class"] == cls, cls
    assert set(LS.CLASS_SUGGEST) == set(cases)
    assert {RUN.verdict(r)["why"] for r in cases.values()} == set(RUN.WHYS)  # every why of the bed is classed


def test_the_card_tells_both_failure_records_and_no_root():
    rnd = LS.to_round(row(result()), "bc1_s3", "h", {"walk_speed": 0.3}, "sig")
    text = "\n".join(BB.card_text(rnd))
    assert "## bc1_s3  (returned_early)" in text and "Pick up the box from the table" in text
    assert "takeover at tick 140; the package ended by returned at tick 440; package ticks 300" in text
    assert "(of them in legacy blocks 0), hold ticks after it 560" in text
    assert "the student's failing run from this root: class dropped; ended by timeout at tick 1000; stage 1/2" in text
    assert "touched at 210, lifted at 260, carried 140 ticks" in text and "dropped at 420" in text
    assert "0.87 m from the target's middle" in text and "official success never seen" in text
    assert "placed checks failing at the end: centered, supported" in text
    assert "the teacher's part: class not_placed" in text and "official success at tick 600" in text
    assert "placed judge: the official success was seen; placed for 12 ticks" in text and "walk_speed=0.3" in text
    assert "123456" not in text and "handback" not in text and "scene" not in text.split("instruction")[0]
    bare = LS.to_round(row(result(student_failure={}, teacher_failure={})), "bc1_s3", "h", {}, "sig")
    bare_text = "\n".join(LS.card_text(bare))
    assert "failing run from this root" not in bare_text and "the teacher's part" not in bare_text
    assert LS.record_line("x", {}) is None and LS.failure_record("junk") == {} and LS.solo({})["end"] == ""
    odd = LS.solo(dict(solo=dict(end="handback", return_tick=True, package_ticks="many", hold_ticks=3.0, extra=1)))
    assert odd == dict(end="", return_tick=None, package_ticks=None, block_ticks=None, hold_ticks=3,
                       student_failure={}, teacher_failure={})  # fmt: skip


@pytest.mark.parametrize(
    "text,leak",
    [
        ("bc1/A/104", True),
        ("bc1/P/3", False),
        ("split eval_official", True),
        ("outputs/locoman_bench_pools_placed/train_raw", True),
        ("outputs/locoman_solo_pools_round2/train_raw", True),
        ("the student dropped the box and the teacher finished alone", False),
    ],
)
def test_leak_patterns(text, leak):
    assert any(re.search(p, text) for p in LS.LEAK) == leak


def test_forbidden_paths_and_the_roles_files_are_clean():
    assert set(L.FORBIDDEN_PATHS) < set(LS.FORBIDDEN_PATHS) and "outputs/locoman_solo_pools*" in LS.FORBIDDEN_PATHS
    assert set(L.LEAK) < set(LS.LEAK)
    for f in ("rules_notes/locoman_solo.md", "families/locoman_solo.json", "families/locoman_solo_tasks.jsonl"):
        t = (RSI / f).read_text()
        assert not [p for p in LS.LEAK if re.search(p, t)], f


def test_the_rules_note_reads_as_the_roles_sections():
    note = (RSI / "rules_notes" / "locoman_solo.md").read_text()
    assert note.startswith("## ")
    heads = [x[3:].strip() for x in note.splitlines() if x.startswith("## ")]
    assert len(heads) == len(set(heads)) >= 8
    assert any(re.search("class", h, re.I) for h in heads)  # the section the engineer does not get
    assert any(re.search("task|compl|win", h, re.I) for h in heads)  # the section the task notes are read from
    for word in ("env.view.obstacles", "env.view.contacts", "env.view.checks", "env.view.failure", "arms_home",
                 "never_lifted", "not_placed", "not_at_target", "5.5 cm"):  # fmt: skip
        assert word in note, word
    assert "env.handback" not in note.replace("no `env.handback`", "").replace("There is no env.handback", "")
