"""The fixes of the mode 6 bug check (user 2026-12-10): what a run of several task families would have hit.

* the roles' scratch directory is per run for an alternating run's sandboxes, and try.py's budget ledger per role;
* the driver takes a turn up again after a block without counting the family as stopped, and the time limit ends a
  run only before a turn;
* `knowledge.py build` with one `--other`;
* the sealed set of a family whose gate was never called, and the Engineer's and the Porter's load check.

The other fixes are tested beside the code they change (test_rsi_knowledge_multi.py, test_rsi_knowledge_transfer.py,
test_rsi_try.py, test_rsi_records.py, test_rsi_verdict.py, test_rsi_stage.py, test_scene_past.py, test_gso_place.py).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))
sys.path.insert(0, str(REPO / "tests"))

import records as RC  # noqa: E402
import test_rsi_alternate_multi as T  # noqa: E402  (fake_run, FakeRunner, F4)

AL, KN = T.AL, T.KN


def _scene_loop():
    """scripts/rsi/loop.py under a private name (test_rsi_knowledge.py's way)."""
    names = ("gate", "batch", "family", "scene_round", "digest", "diag_pool", "design", "sealed", "loop")
    saved = {k: sys.modules.pop(k, None) for k in names}
    spec = importlib.util.spec_from_file_location("rsi_scene_loop_mode6_fixes", REPO / "scripts" / "rsi" / "loop.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v
    return mod


LP = _scene_loop()


# -- the roles' scratch directory ---------------------------------------------------------------------------------------


def test_an_alternating_runs_sandboxes_get_a_scratch_directory_of_their_run(tmp_path):
    for run in ("gso-four-a", "gso-four-b"):
        (tmp_path / run / "a").mkdir(parents=True)
        (tmp_path / run / "alternate.json").write_text(json.dumps(dict(families=["f1", "f2"], scratch="run")))
    assert RC.scratch_name(tmp_path / "gso-four-a" / "a") == "rsi_scene_gso-four-a-a"
    assert RC.scratch_name(tmp_path / "gso-four-b" / "a") == "rsi_scene_gso-four-b-a"


def test_a_run_from_before_and_a_single_sandbox_keep_their_scratch_directory(tmp_path):
    (tmp_path / "gso-alt-seed" / "a").mkdir(parents=True)
    (tmp_path / "gso-alt-seed" / "alternate.json").write_text(json.dumps(dict(families=["f1", "f2"])))
    (tmp_path / "gso-single-seed-20261130").mkdir()
    assert RC.scratch_name(tmp_path / "gso-alt-seed" / "a") == "rsi_scene_a"  # its scratch rounds are still found
    assert RC.scratch_name(tmp_path / "gso-single-seed-20261130") == "rsi_scene_gso-single-seed-20261130"
    (tmp_path / "broken" / "a").mkdir(parents=True)
    (tmp_path / "broken" / "alternate.json").write_text("not json")
    assert RC.scratch_name(tmp_path / "broken" / "a") == "rsi_scene_a"


def test_the_loops_scratch_directory_is_the_sandboxes(tmp_path, monkeypatch):
    sb = tmp_path / "run1" / "b"
    sb.mkdir(parents=True)
    (tmp_path / "run1" / "alternate.json").write_text(json.dumps(dict(scratch="run")))
    monkeypatch.setattr(LP, "REPO", sb)
    monkeypatch.setattr(LP, "SCRATCH_ROOT", tmp_path / "tmp")
    assert LP.role_tmp() == tmp_path / "tmp" / "rsi_scene_run1-b"


def test_the_driver_marks_a_new_run_for_per_run_scratch_directories():
    src = (REPO / "scripts" / "rsi" / "alternate.py").read_text()
    assert 'scratch="run"' in src  # init's state: what records.scratch_name reads


def test_every_role_has_its_own_try_budget_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(LP, "REPO", tmp_path / "sb")
    monkeypatch.setattr(LP, "SCRATCH_ROOT", tmp_path / "tmp")
    it = tmp_path / "loop" / "iter_03"
    led = {r: LP.try_ledger(r, it) for r in ("reviewer", "composer", "porter", "engineer_1", "engineer_2")}
    assert len(set(led.values())) == 5  # the Reviewer's rounds no longer come off the Composer's budget
    assert led["reviewer"] == LP.role_tmp() / "try_reviewer_iter_03.jsonl"
    assert led["engineer_2"] == LP.role_tmp() / "engineer_2" / "try_iter_03.jsonl"  # its own directory, as before


# -- the driver ------------------------------------------------------------------------------------------------------------


class LoopLike(T.FakeRunner):
    """Writes the rows the real loop writes: a failed call a `stop` row with the failure (exit 3), a turn of one
    iteration a `pause` row."""

    def __init__(self, run, fail=None, reason="role call failed: engineer_2: exit 1"):
        super().__init__(run)
        self.fail, self.reason = fail, reason

    def loop(self, sb, family, tag):
        self.calls.append(("loop", family))
        led = sb / AL.VISIBLE / family / "loop" / "ledger.jsonl"
        led.parent.mkdir(parents=True, exist_ok=True)
        with led.open("a") as fh:
            if family == self.fail:
                self.fail = None
                fh.write(json.dumps(dict(step="review", iter=0)) + "\n")
                fh.write(json.dumps(dict(step="stop", reason=self.reason)) + "\n")
                return 3
            fh.write(json.dumps(dict(step="gate", iter=0, accepted=True)) + "\n")
            fh.write(json.dumps(dict(step="pause", reason="--max-iters 1 done")) + "\n")
        return 0


def test_a_turn_taken_up_again_after_a_block_does_not_stop_the_family(tmp_path):
    for reason in ("role call failed: engineer_2: exit 1", "gate error: exit 2", "audit: 2 iterations voided",
                   "terminated", "crashed: KeyError('x')"):  # fmt: skip
        run = T.fake_run(tmp_path / reason.split(":")[0].replace(" ", "_"), T.F4)
        why = AL.run_all(run, 2, LoopLike(run, fail="f2", reason=reason))
        assert why.startswith("blocked: f2's loop exited 3: " + reason.split(":")[0]), why
        r2 = LoopLike(run)
        assert AL.run_all(run, 2, r2) == "2 iterations done"
        st = json.loads((run / AL.STATE_FILE).read_text())
        assert st["stopped"] == {}, reason
        assert r2.calls.count(("loop", "f2")) == 2  # the blocked turn again, then iteration 2's
        loops = [e for e in st["events"] if e.get("family") == "f2" and e["step"] == "loop"]
        assert [(e["rc"], bool(e["stop"])) for e in loops] == [(3, True), (0, False), (0, False)]


def test_a_stop_that_is_a_finish_still_stops_the_family(tmp_path):
    run = T.fake_run(tmp_path, T.F4)
    r = T.FakeRunner(run, stops={"f3": "no progress: iterations 0, 1 had no candidate past stage 1 (2 in a row)"})
    assert AL.run_all(run, 2, r) == "2 iterations done"
    st = json.loads((run / AL.STATE_FILE).read_text())
    assert list(st["stopped"]) == ["f3"]


def test_the_drivers_abnormal_stops_are_the_loops():
    for why in ("role call failed: reviewer: exit 1", "gate error: exit 2", "audit: voided", "x named off-limits y"):
        assert LP.is_abnormal(why) and AL.abnormal_stop(why), why
    src = (REPO / "scripts" / "rsi" / "loop.py").read_text()
    assert 'reason="terminated"' in src and 'reason=f"crashed: ' in src  # cmd_run's two, which exit 3 as well
    assert AL.abnormal_stop("terminated") and AL.abnormal_stop("crashed: KeyError('x')")
    for why in ("stop rate: 190/200 >= 0.95", "no progress: iterations 3, 4", None, ""):
        assert not AL.abnormal_stop(why), why


def test_the_time_limit_ends_a_run_only_before_a_turn():
    st = dict(blocked=None, families=["f1", "f2"], stopped={}, iter=0, active_s=11 * 3600, phase="build")
    assert AL.done(st, 5, 10) is None  # the turn under way rebuilds its entries first
    assert AL.done(dict(st, phase="next"), 5, 10) is None
    assert AL.done(dict(st, phase="loop"), 5, 10).startswith("time limit")


# -- knowledge.py build ----------------------------------------------------------------------------------------------


def test_build_takes_one_other_family_as_a_pair_or_as_a_list_of_one(tmp_path):
    sb = tmp_path / "sb"
    (sb / KN.VISIBLE / "fp" / "loop").mkdir(parents=True)
    (sb / KN.VISIBLE / "fp" / "loop" / "ledger.jsonl").write_text("")
    for other in ((tmp_path / "a", "fa"), [(tmp_path / "a", "fa")], [(tmp_path / "a", "fa"), (tmp_path / "c", "fc")]):
        got = KN.build(sb, "fp", tmp_path / "lib", stub=True, ctx_root=tmp_path / "ctx", other=other)
        assert got["entries"] == 0
    # the command line's form for a run of two families: build <sandbox> <family> --other <sandbox> <family>
    assert KN.main(["build", str(sb), "fp", "--out", str(tmp_path / "lib"), "--stub", "--ctx-root",
                    str(tmp_path / "ctx"), "--other", str(tmp_path / "a"), "fa"]) == 0  # fmt: skip


# -- the sealed set of a family that never reached the gate; the roles' load check ---------------------------------------


def _sealed():
    saved = {k: sys.modules.pop(k, None) for k in ("gate", "batch", "family", "sealed")}
    spec = importlib.util.spec_from_file_location("rsi_sealed_mode6_fixes", REPO / "scripts" / "rsi" / "sealed.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v
    return mod


def test_the_sealed_set_of_a_family_whose_gate_was_never_called_ends_without_a_version(tmp_path, monkeypatch, capsys):
    SE = _sealed()
    monkeypatch.setattr(SE, "REPO", tmp_path)
    monkeypatch.setattr(SE.F, "draw", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no pool is drawn")))
    assert SE.main(["fam"]) == 0  # (was: FileNotFoundError on gate/ledger.jsonl, exit 1)
    assert "the gate was never called" in capsys.readouterr().out
    hidden = tmp_path / "outputs" / "scene_rsi_20261016_hidden" / "fam"
    assert not (hidden / "sealed").exists() and not (hidden / "pool_sealed").exists()
    gate = hidden / "gate"
    (gate / "incumbent_seed").mkdir(parents=True)
    assert SE.versions(gate) == [("seed", gate / "incumbent_seed")]  # a seed and no verdict yet: the seed alone
    (gate / "ledger.jsonl").write_text(json.dumps(dict(call=1, hash="abc", accepted=True)) + "\n"
                                       + json.dumps(dict(call=2, hash="def", accepted=False)) + "\n")  # fmt: skip
    assert [n for n, _ in SE.versions(gate)] == ["seed", "01_abc"]


def test_status_names_a_family_without_a_version(tmp_path):
    run = T.fake_run(tmp_path, T.F4)
    st = json.loads((run / AL.STATE_FILE).read_text())
    st["sealed"] = {T.F4[0]: dict(rc=0, final="01_abc", ok=7, n=10, missing={}),
                    T.F4[1]: dict(rc=0, final=None, ok=None, n=None, missing={})}  # fmt: skip
    (run / AL.STATE_FILE).write_text(json.dumps(st))
    line = next(x for x in AL.status(run).splitlines() if x.startswith("sealed: "))
    assert f"{T.F4[0]}: 01_abc 7/10 (exit 0)" in line
    assert f"{T.F4[1]}: no version (the gate was never called)" in line


def test_the_load_check_plans_a_task_of_the_family_not_a_held_goal():
    """A place family's goal is in(...), released(...), on(...): the check asked every package for a plan to
    `held(<object>)`, which a place package need not cover."""
    for name in ("engineer.md", "porter.md"):
        text = (REPO / "scripts" / "rsi" / "prompts" / name).read_text()
        assert "p.plan_for(F.task(F.load('{FAMILY}'), '<a task id from the diagnostic starts>'))" in text, name
        assert "held(<an object key" not in text and "SimpleNamespace" not in text, name
