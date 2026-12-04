"""Mode 3 of the scene RSI inner loop, scripts/rsi/alternate.py (user 2026-11-18): two families take turns, one
iteration each, share one knowledge library and one skills package. The merge (three-way, the receiver's side kept
where both changed the same lines), the folding of the sender's overrides, the sync candidate, the driver's state
machine with a fake runner (turns, stops, blocks, resumes, a failed build, a rejected or broken sync gate), the lock,
publishing; gate.py's non-inferior rule and loop.py's `sync` ledger row."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))

import knowledge as KN  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "rsi" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


AL = _load("rsi_alternate_under_test", "alternate.py")


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


BASE = {"pick.py": "A = 1\nB = 2\nC = 3\n", "place.py": "def f():\n    return 1\n", "bimanual.py": "D = 4\n"}


class Merge(unittest.TestCase):
    def merge(self, ours: dict, theirs: dict, base: dict = BASE) -> dict:
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rep = AL.merge_trees(write(root / "b", base), write(root / "o", ours), write(root / "t", theirs))
        return rep

    def test_a_file_only_the_sender_changed_comes_over_and_its_additions_and_deletions_too(self):
        theirs = dict(BASE, **{"pick.py": "A = 10\nB = 2\nC = 3\n", "new.py": "X = 1\n"})
        del theirs["place.py"]
        rep = self.merge(dict(BASE), theirs)
        self.assertEqual(rep["texts"], {"pick.py": "A = 10\nB = 2\nC = 3\n", "new.py": "X = 1\n", "place.py": None})
        self.assertEqual((rep["merged"], rep["copied"], rep["deleted"], rep["conflicts"]),
                         (["pick.py"], ["new.py"], ["place.py"], []))  # fmt: skip

    def test_a_file_only_the_receiver_changed_stays(self):
        rep = self.merge(dict(BASE, **{"bimanual.py": "D = 40\n"}), dict(BASE))
        self.assertEqual(rep["texts"], {})

    def test_both_changing_different_lines_merges_cleanly(self):
        rep = self.merge(dict(BASE, **{"pick.py": "A = 1\nB = 2\nC = 30\n"}),
                         dict(BASE, **{"pick.py": "A = 10\nB = 2\nC = 3\n"}))  # fmt: skip
        self.assertEqual(rep["texts"], {"pick.py": "A = 10\nB = 2\nC = 30\n"})
        self.assertEqual(rep["conflicts"], [])

    def test_both_changing_the_same_lines_keeps_the_receivers_and_records_it(self):
        base = {"pick.py": "A = 1\n\n\n\nB = 2\n"}
        rep = self.merge({"pick.py": "A = 7\n\n\n\nB = 2\n"}, {"pick.py": "A = 9\n\n\n\nB = 20\n"}, base)
        self.assertEqual(rep["texts"]["pick.py"], "A = 7\n\n\n\nB = 20\n")  # A: the receiver's; B: the sender's
        self.assertEqual(rep["conflicts"], ["pick.py: 1 hunk(s) changed on both sides"])

    def test_deleted_on_one_side_and_changed_on_the_other_keeps_the_receivers_whole(self):
        theirs = dict(BASE)
        del theirs["place.py"]
        rep = self.merge(dict(BASE, **{"place.py": "def f():\n    return 2\n"}), theirs)
        self.assertEqual(rep["texts"], {})
        self.assertEqual(rep["conflicts"], ["place.py: deleted on one side, changed on the other"])

    def test_the_same_change_on_both_sides_is_no_change(self):
        same = dict(BASE, **{"pick.py": "A = 5\nB = 2\nC = 3\n"})
        self.assertEqual(self.merge(same, dict(same))["texts"], {})


class Fold(unittest.TestCase):
    def test_overrides_are_written_into_the_constants_and_a_package_level_one_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            skills = write(Path(d), {"pick.py": 'LIFT_M = 0.10  # lift\nTABLE = {"k": 1}\n'})
            texts, unfolded = AL.fold_set(skills, {"pick.LIFT_M": 0.3, "pick.TABLE.k": 2, "PLAN": "x"}, "fam")
        self.assertIn("LIFT_M = 0.3", texts["pick.py"])
        self.assertIn('"k": 2', texts["pick.py"])
        self.assertEqual(unfolded, ["override PLAN: a package-level parameter has no module"])


def git_init(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                                                 "--allow-empty", "-m", "x"]):  # fmt: skip
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def fake_run(root: Path, fams=("fa", "fb"), sync: bool | None = None) -> Path:
    """A run directory as init leaves it, without building real sandboxes: two git sandboxes with the skills package,
    the empty library, the merge base and the state. `sync` None writes a state from before the switch (TODO 60): no
    `sync` key, so the run syncs, as those runs did; False leaves out the merge base, as init does without --sync."""
    run = root / "run"
    for side in AL.SIDES:
        sb = run / side
        write(sb / AL.SKILLS_REL, BASE)
        (sb / ".gitignore").write_text("scripts/rsi/knowledge/KNOWLEDGE.md\noutputs/\n")
        git_init(sb)
    (run / "knowledge").mkdir()
    if sync is not False:
        AL.copy_skills(run / "a" / AL.SKILLS_REL, run / "sync" / "base" / "skills")
    st = dict(families=list(fams), tags=["single", "bimanual"], ref="x", created="t", iter=0, turn=0, phase="loop",
              loop_mark=None, stopped={}, blocked=None, events=[])  # fmt: skip
    if sync is not None:
        st["sync"] = sync
    AL.jdump(run / AL.STATE_FILE, st)
    return run


def set_incumbent(run: Path, side: str, fam: str, files: dict, overrides: dict | None = None) -> Path:
    """The family's gate incumbent: a candidate directory with these skills files (on top of BASE)."""
    d = run / side / AL.HIDDEN / fam / "gate" / "01_x" / "cand"
    write(d / "skills", dict(BASE, **files))
    (d / "candidate.json").write_text(json.dumps({"set": overrides or {}}))
    (run / side / AL.HIDDEN / fam / "gate" / "incumbent.json").write_text(json.dumps({"dir": str(d)}))
    return d


class Sync(unittest.TestCase):
    def test_the_candidate_is_the_receivers_package_with_the_senders_folded_changes_and_its_own_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            st = json.loads((run / AL.STATE_FILE).read_text())
            set_incumbent(run, "a", "fa", {"pick.py": "A = 1\nB = 2\nC = 3\nE = 5\n"}, {"pick.A": 11})
            set_incumbent(run, "b", "fb", {"bimanual.py": "D = 44\n"}, {"bimanual.D": 45})
            prep = AL.prepare_sync(run, st, 0, 1)
            cand = Path(prep["cand"])
            self.assertIn("A = 11", (cand / "skills/pick.py").read_text())  # the sender's override, folded
            self.assertIn("E = 5", (cand / "skills/pick.py").read_text())
            self.assertEqual((cand / "skills/bimanual.py").read_text(), "D = 44\n")  # the receiver's own code
            self.assertEqual(json.loads((cand / "candidate.json").read_text()), {"set": {"bimanual.D": 45}})
            self.assertEqual(prep["report"]["merged"], ["pick.py"])

    def test_both_changing_the_same_lines_fails_the_sync_and_names_the_conflict(self):
        """Rules 40, version 28 (user 2026-11-23): until then the merge kept the receiver's side and the sender's work
        there was lost without a word (the 2026-11-19 smoke run: the candidate was the receiver's own incumbent and
        the gate refused it). Now there is no candidate, the base stays, and `failed` says where they differ."""
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            st = json.loads((run / AL.STATE_FILE).read_text())
            set_incumbent(run, "a", "fa", {"pick.py": "A = 13\nB = 2\nC = 3\n"})
            set_incumbent(run, "b", "fb", {"pick.py": "A = 14\nB = 2\nC = 3\n", "bimanual.py": "D = 18\n"})
            prep = AL.prepare_sync(run, st, 1, 0)  # b -> a: bimanual.py would merge, pick.py conflicts
            base = (run / "sync/base/skills/pick.py").read_text()
        self.assertIsNone(prep["cand"])
        self.assertEqual(prep["failed"], "conflict: pick.py: 1 hunk(s) changed on both sides")
        self.assertEqual(prep["report"]["conflicts"], ["pick.py: 1 hunk(s) changed on both sides"])
        self.assertEqual(base, BASE["pick.py"])
        self.assertIn(
            "both families changed these lines", KN._sync_line(dict(iter=1, skipped=prep["failed"], **prep["report"]))
        )

    def test_an_override_that_cannot_be_folded_fails_the_sync(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            st = json.loads((run / AL.STATE_FILE).read_text())
            set_incumbent(run, "a", "fa", {"pick.py": "A = 1\nB = 2\nC = 3\nE = 5\n"}, {"NAME": 11})
            prep = AL.prepare_sync(run, st, 0, 1)
        self.assertIsNone(prep["cand"])
        self.assertTrue(prep["failed"].startswith("conflict: override NAME"), prep["failed"])

    def test_nothing_to_merge_gives_no_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            st = json.loads((run / AL.STATE_FILE).read_text())
            set_incumbent(run, "b", "fb", {"bimanual.py": "D = 44\n"})
            self.assertIsNone(AL.prepare_sync(run, st, 0, 1)["cand"])  # fa has no incumbent: the base, unchanged


class FakeRunner:
    """Records the calls; `loops` maps a family to the exit code and an optional stop reason per call."""

    def __init__(self, run: Path, stops=None, rc=None, gate=None, build_error=False, tests_fail=False, sealed_ok=True):
        self.run, self.calls = run, []
        self.stops, self.rc, self.gate, self.build_error = stops or {}, rc or {}, gate, build_error
        self.tests_fail, self.sealed_ok = tests_fail, sealed_ok

    def sealed(self, sb: Path, family: str, tag: str):
        self.calls.append(("sealed", family))
        assert sb == self.run / ("a" if family == "fa" else "b")
        if not self.sealed_ok:
            return 1, {}
        return 0, dict(final="03_x", versions={"03_x": dict(ok=5, n=10), "seed": dict(ok=1, n=10)}, missing={})

    def loop(self, sb: Path, family: str, tag: str) -> int:
        self.calls.append(("loop", family))
        # what the knowledge step will read: the library is in the sandbox and committed
        assert (sb / "scripts/rsi/knowledge").is_dir()
        led = sb / AL.VISIBLE / family / "loop" / "ledger.jsonl"
        led.parent.mkdir(parents=True, exist_ok=True)
        n = sum(1 for c in self.calls if c == ("loop", family)) - 1
        with led.open("a") as fh:
            fh.write(json.dumps(dict(step="gate", iter=n, accepted=True)) + "\n")
            if family in self.stops:
                fh.write(json.dumps(dict(step="stop", reason=self.stops[family])) + "\n")
        if family == "fa":  # fa's iteration changes pick.py
            set_incumbent(self.run, "a", "fa", {"pick.py": f"A = {n + 100}\nB = 2\nC = 3\n"})
        return self.rc.get(family, 0)

    def build(self, sb: Path, family: str, other: tuple[Path, str] | None = None) -> dict:
        self.calls.append(("build", family))
        self.others = getattr(self, "others", []) + [other]
        if self.build_error:
            raise RuntimeError("consolidator down")
        lib = self.run / "knowledge"
        KN.save_entries(lib, [e for e in KN.entries(lib) if KN.source_family(e) != family]
                        + [dict(id=f"{family}/m", tag="single" if family == "fa" else "bimanual",
                                source=dict(family=family))])  # fmt: skip
        return dict(entries=1, cost_usd=0.0, tag="x")

    def tests(self, sb: Path, family: str, cand: Path, tag: str):
        self.calls.append(("tests", family))
        assert (cand / "skills").is_dir()
        return (False, "1 failed, 3 passed") if self.tests_fail else (True, "4 passed")

    def sync_gate(self, sb: Path, family: str, cand: Path, source: dict, tag: str):
        self.calls.append(("sync", family))
        if self.gate == "error":
            return 3, {"error": "gate error"}
        accepted = self.gate != "reject"
        if accepted:  # as gate.py: the accepted candidate is the receiver's incumbent
            inc = sb / AL.HIDDEN / family / "gate" / "incumbent.json"
            inc.parent.mkdir(parents=True, exist_ok=True)
            inc.write_text(json.dumps({"dir": str(cand)}))
        return (0 if accepted else 1), dict(accepted=accepted, reason="ok" if accepted else "losses 2 > wins 0",
                                            result=dict(b=0, c=0 if accepted else 2), hash="h")  # fmt: skip


class Driver(unittest.TestCase):
    def test_one_iteration_is_a_half_of_each_family_with_build_and_sync_after_each(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            r = FakeRunner(run)
            why = AL.run_all(run, 1, r)
            st = json.loads((run / AL.STATE_FILE).read_text())
            syncs = KN.jl(run / "knowledge" / KN.SYNCS)
            base = (run / "sync/base/skills/pick.py").read_text()
            in_b = (run / "b/scripts/rsi/knowledge/knowledge.jsonl").read_text()
            git_clean = subprocess.run(["git", "status", "--porcelain"], cwd=run / "b", capture_output=True,
                                       text=True).stdout  # fmt: skip
        self.assertEqual(why, "1 iterations done")
        # fa's half: loop, build, sync into fb (fa changed pick.py); fb's half: loop, build, nothing to merge back;
        # the run has ended: both sealed sets (TODO 55.4)
        self.assertEqual(r.calls, [("loop", "fa"), ("build", "fa"), ("tests", "fb"), ("sync", "fb"), ("loop", "fb"),
                                   ("build", "fb"), ("sealed", "fa"), ("sealed", "fb")])  # fmt: skip
        self.assertEqual((st["iter"], st["turn"], st["phase"]), (1, 0, "loop"))
        self.assertEqual([(s["from"], s.get("accepted"), s.get("skipped")) for s in syncs],
                         [("fa", True, None), ("fb", None, "the merge changes nothing")])  # fmt: skip
        self.assertEqual(base, "A = 100\nB = 2\nC = 3\n")  # the accepted merge is the next base
        self.assertIn("fa/m", in_b)  # fb's loop read fa's entries
        self.assertEqual(git_clean.strip(), "")  # the installed library is committed: no stray for the loop

    def test_without_the_code_sync_a_half_is_its_loop_and_build_and_the_knowledge_still_crosses(self):
        """TODO 60 (user 2026-12-03: a switch for the code sync, off by default): no merge, no tests, no sync gate,
        no sync.jsonl line, and the other family's package is never touched; fb's loop still reads fa's entries."""
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d), sync=False)
            r = FakeRunner(run)
            why = AL.run_all(run, 2, r)
            st = json.loads((run / AL.STATE_FILE).read_text())
            in_b = (run / "b/scripts/rsi/knowledge/knowledge.jsonl").read_text()
            synced = (run / "knowledge" / KN.SYNCS).exists() or (run / "sync").exists()
            b_incumbent = (run / "b" / AL.HIDDEN / "fb" / "gate" / "incumbent.json").exists()
        self.assertEqual(why, "2 iterations done")
        self.assertEqual(r.calls, [("loop", "fa"), ("build", "fa"), ("loop", "fb"), ("build", "fb")] * 2
                         + [("sealed", "fa"), ("sealed", "fb")])  # fmt: skip
        self.assertNotIn("sync", [e.get("step") for e in st["events"]])
        self.assertFalse(synced)
        self.assertFalse(b_incumbent)  # fa's pick.py never reached fb
        self.assertIn("fa/m", in_b)
        # TODO 61 Q4: each build is told the other family's sandbox, whose rounds mark the shared columns
        self.assertEqual(r.others[:2], [(run / "b", "fb"), (run / "a", "fa")])

    def test_a_state_from_before_the_switch_keeps_the_sync_it_ran_with(self):
        self.assertTrue(AL.sync_on({}))
        self.assertTrue(AL.sync_on({"sync": True}))
        self.assertFalse(AL.sync_on({"sync": False}))

    def test_a_rejected_sync_leaves_the_base_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            AL.run_all(run, 1, FakeRunner(run, gate="reject"))
            syncs = KN.jl(run / "knowledge" / KN.SYNCS)
            base = (run / "sync/base/skills/pick.py").read_text()
        self.assertEqual((syncs[0]["accepted"], syncs[0]["reason"]), (False, "losses 2 > wins 0"))
        self.assertEqual(base, BASE["pick.py"])

    def test_a_merged_package_that_fails_its_tests_is_not_gated(self):
        """Rule 40 (version 28): the merged package's own tests run in the receiving sandbox before the gate."""
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            r = FakeRunner(run, tests_fail=True)
            why = AL.run_all(run, 1, r)
            syncs = KN.jl(run / "knowledge" / KN.SYNCS)
            base = (run / "sync/base/skills/pick.py").read_text()
        self.assertEqual(why, "1 iterations done")
        self.assertNotIn(("sync", "fb"), r.calls)
        self.assertEqual(syncs[0]["skipped"], "the merged package fails its tests: 1 failed, 3 passed")
        self.assertEqual(base, BASE["pick.py"])

    def test_a_conflict_is_recorded_for_both_families_and_the_run_goes_on(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            set_incumbent(run, "b", "fb", {"pick.py": "A = 7\nB = 2\nC = 3\n"})  # fb changed the line fa will change
            r = FakeRunner(run)
            why = AL.run_all(run, 1, r)
            syncs = KN.jl(run / "knowledge" / KN.SYNCS)
            shown = run / "b/scripts/rsi/knowledge/KNOWLEDGE.md"
            text = shown.read_text() if shown.exists() else ""
        self.assertEqual(why, "1 iterations done")
        self.assertNotIn(("sync", "fb"), r.calls)
        self.assertTrue(syncs[0]["skipped"].startswith("conflict: pick.py"), syncs[0])
        self.assertEqual(syncs[0]["conflicts"], ["pick.py: 1 hunk(s) changed on both sides"])
        self.assertTrue(not text or "both families changed these lines" in text)

    def test_a_stopped_family_skips_its_halves_and_nothing_is_merged_into_it(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            r = FakeRunner(run, stops={"fb": "the incumbent wins 34/40 >= 80%: sealed set"})
            AL.run_all(run, 2, r)
            st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertEqual(list(st["stopped"]), ["fb"])
        self.assertEqual(r.calls.count(("loop", "fb")), 1)
        self.assertEqual(r.calls.count(("loop", "fa")), 2)
        self.assertEqual(r.calls.count(("sync", "fb")), 1)  # iteration 2: fb has stopped, fa's code is not merged in

    def test_an_abnormal_loop_exit_blocks_the_run_and_a_new_run_takes_it_up_again(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            r = FakeRunner(run, rc={"fa": 3})
            why = AL.run_all(run, 1, r)
            self.assertTrue(why.startswith("blocked: fa's loop exited 3"))
            st = json.loads((run / AL.STATE_FILE).read_text())
            self.assertEqual((st["phase"], st["turn"]), ("loop", 0))
            r2 = FakeRunner(run)
            self.assertEqual(AL.run_all(run, 1, r2), "1 iterations done")
            self.assertEqual(r2.calls[0], ("loop", "fa"))  # the blocked half runs again

    def test_a_failed_build_is_recorded_and_the_run_goes_on(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            why = AL.run_all(run, 1, FakeRunner(run, build_error=True))
            st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertEqual(why, "1 iterations done")
        self.assertTrue(any("consolidator down" in (e.get("error") or "") for e in st["events"]))

    def test_a_broken_sync_gate_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            why = AL.run_all(run, 1, FakeRunner(run, gate="error"))
            st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertTrue(why.startswith("blocked: fb's sync gate failed"))
        self.assertEqual(st["phase"], "sync")  # run again: the sync is tried again

    def test_the_lock_refuses_a_second_driver(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "alternate.lock").write_text(str(os.getpid()))
            with self.assertRaises(SystemExit):
                with AL.Lock(run):
                    pass
            (run / "alternate.lock").write_text("999999999")  # a dead driver's lock is taken over
            with AL.Lock(run):
                self.assertEqual((run / "alternate.lock").read_text(), str(os.getpid()))

    def test_the_citations_reach_the_sandbox_and_the_published_library(self):
        """User 2026-11-18: usage.jsonl (each entry's citations and their outcomes) goes into each sandbox with the
        library and into the repository's on publish, beside other runs' citations, never twice."""
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            KN.update_usage(run / "knowledge", "/runs/a", "fa", [dict(entry="fb/m", run="/runs/a", family="fa", iter=0,
                                                                    hypothesis="H1", outcome="helped")])  # fmt: skip
            AL.install_knowledge(run, run / "b")
            self.assertEqual(len(KN.jl(run / "b/scripts/rsi/knowledge" / KN.USAGE)), 1)
            clean = subprocess.run(["git", "status", "--porcelain"], cwd=run / "b", capture_output=True, text=True)
            self.assertEqual(clean.stdout.strip(), "")
            out = Path(d) / "lib"
            KN.update_usage(out, "/runs/old", "fz", [dict(entry="fz/q", run="/runs/old", family="fz", iter=3,
                                                          hypothesis="H2", outcome="failed")])  # fmt: skip
            AL.publish(run, out)
            AL.publish(run, out)  # again: nothing counted twice
            rows = KN.jl(out / KN.USAGE)
        self.assertEqual(sorted((r["run"], r["entry"]) for r in rows), [("/runs/a", "fb/m"), ("/runs/old", "fz/q")])

    def test_publish_replaces_the_run_families_entries_and_keeps_the_others(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            KN.save_entries(run / "knowledge", [dict(id="fa/new", tag="single", source=dict(family="fa"),
                                                     generality="multi_object", status="candidate", condition={},
                                                     evidence=dict(by_object={}), signature={})])  # fmt: skip
            out = Path(d) / "lib"
            KN.save_entries(out, [dict(id="fa/old", source=dict(family="fa")), dict(id="zz/keep", source=dict(family="zz"),
                                                                                   generality="g", status="c", condition={},
                                                                                   evidence=dict(by_object={}), signature={})])  # fmt: skip
            AL.publish(run, out)
            ids = sorted(e["id"] for e in KN.entries(out))
        self.assertEqual(ids, ["fa/new", "zz/keep"])


class Limits(unittest.TestCase):
    """User 2026-11-18: the run stops after --iters iterations, after --max-hours of both families together, or once
    both families reach the stop rate; one that reaches it stops and the other goes on."""

    def test_the_hours_of_both_families_add_up_and_stop_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            AL.run_all(run, 1, FakeRunner(run), max_hours=10)
            st = json.loads((run / AL.STATE_FILE).read_text())
            self.assertGreater(st["active_s"], 0.0)
            st["active_s"] = 10 * 3600 + 1  # as if both families had run ten hours
            AL.jdump(run / AL.STATE_FILE, st)
            r = FakeRunner(run)
            why = AL.run_all(run, 5, r, max_hours=10)
        self.assertTrue(why.startswith("time limit"), why)
        self.assertEqual(r.calls, [])

    def test_the_iteration_limit_counts_one_half_of_each_family(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            r = FakeRunner(run)
            self.assertEqual(AL.run_all(run, 2, r, max_hours=10), "2 iterations done")
        self.assertEqual((r.calls.count(("loop", "fa")), r.calls.count(("loop", "fb"))), (2, 2))

    def test_both_families_at_the_stop_rate_stop_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            rate = "the incumbent wins 32/40 >= 80%: sealed set"
            why = AL.run_all(run, 5, FakeRunner(run, stops={"fa": rate, "fb": rate}), max_hours=10)
        self.assertTrue(why.startswith("both families have stopped"), why)

    def test_each_loop_runs_alternating_with_the_stop_rate(self):
        seen = []
        orig = AL.subprocess.run
        AL.subprocess.run = lambda cmd, **kw: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0)
        try:
            with tempfile.TemporaryDirectory() as d:
                AL.Runner(Path(d), stop_rate=0.8).loop(Path(d), "fa", "01_a_fa")
        finally:
            AL.subprocess.run = orig
        cmd = seen[0]
        self.assertIn("--alternating", cmd)
        self.assertEqual(cmd[cmd.index("--stop-rate") + 1], "0.8")
        self.assertEqual(cmd[cmd.index("--max-iters") + 1], "1")

    def test_the_sealed_set_runs_for_both_families_once_the_run_has_ended_and_not_when_blocked(self):
        """TODO 55.4 (user 2026-11-27): a then b, kept in the state and as events, shown by status; a blocked run
        has no result to seal."""
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            r = FakeRunner(run, rc={"fa": 3})
            self.assertTrue(AL.run_all(run, 1, r).startswith("blocked"))
            self.assertNotIn(("sealed", "fa"), r.calls)
            r2 = FakeRunner(run)
            self.assertEqual(AL.run_all(run, 1, r2), "1 iterations done")
            st = json.loads((run / AL.STATE_FILE).read_text())
            shown = AL.status(run)
        self.assertEqual(r2.calls[-2:], [("sealed", "fa"), ("sealed", "fb")])
        rec = st["sealed"]["fa"]
        self.assertEqual((rec["rc"], rec["final"], rec["ok"], rec["n"], rec["missing"]), (0, "03_x", 5, 10, {}))
        ev = [e for e in st["events"] if e.get("step") == "sealed"]
        self.assertEqual([(e["family"], e["final"], e["ok"], e["n"]) for e in ev],
                         [("fa", "03_x", 5, 10), ("fb", "03_x", 5, 10)])  # fmt: skip
        self.assertEqual(st["events"][-1]["step"], "end")
        self.assertIn("sealed: fa: 03_x 5/10 (exit 0); fb: 03_x 5/10 (exit 0)", shown)

    def test_run_again_on_an_ended_run_fills_in_only_an_incomplete_sealed_set(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            r = FakeRunner(run, sealed_ok=False)
            self.assertEqual(AL.run_all(run, 1, r), "1 iterations done")
            st = json.loads((run / AL.STATE_FILE).read_text())
            self.assertEqual((st["sealed"]["fa"]["rc"], st["sealed"]["fa"]["final"]), (1, None))
            st["sealed"]["fb"] = dict(rc=0, final="02_y", ok=4, n=10, missing={})  # as if fb's had completed
            AL.jdump(run / AL.STATE_FILE, st)
            r2 = FakeRunner(run)
            self.assertEqual(AL.run_all(run, 1, r2), "1 iterations done")  # no half runs again: the run had ended
            st = json.loads((run / AL.STATE_FILE).read_text())
            finals = (st["sealed"]["fa"]["final"], st["sealed"]["fb"]["final"])
            del st["sealed"]  # a run that ended before this phase existed (gso-alt-seed)
            AL.jdump(run / AL.STATE_FILE, st)
            r3 = FakeRunner(run)
            AL.run_all(run, 1, r3)
        self.assertEqual(r2.calls, [("sealed", "fa")])
        self.assertEqual(finals, ("03_x", "02_y"))
        self.assertEqual(r3.calls, [("sealed", "fa"), ("sealed", "fb")])

    def test_a_sealed_set_is_complete_only_with_exit_0_a_final_version_and_nothing_missing(self):
        self.assertFalse(AL.sealed_done(None))
        self.assertFalse(AL.sealed_done(dict(rc=0, final="03_x", missing={"03_x": ["a_s1"]})))
        self.assertFalse(AL.sealed_done(dict(rc=1, final="03_x", missing={})))
        self.assertFalse(AL.sealed_done(dict(rc=0, final=None, missing={})))
        self.assertTrue(AL.sealed_done(dict(rc=0, final="03_x", ok=5, n=10, missing={})))

    def test_stub_loop_args_skip_the_sealed_set(self):
        with tempfile.TemporaryDirectory() as d:
            run = fake_run(Path(d))
            r = FakeRunner(run)
            r.loop_args = ["--stub"]
            AL.run_all(run, 1, r)
            st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertNotIn(("sealed", "fa"), r.calls)
        self.assertEqual([e.get("skipped") for e in st["events"] if e.get("step") == "sealed"], ["stub", "stub"])
        self.assertEqual(st.get("sealed"), {})

    def test_the_runner_runs_sealed_py_in_the_familys_sandbox_and_reads_its_summary(self):
        from unittest import mock

        seen = []
        fake = lambda cmd, **kw: seen.append((cmd, kw)) or subprocess.CompletedProcess(cmd, 0)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            summary = run / "a" / AL.HIDDEN / "fa" / "sealed" / "summary.json"
            summary.parent.mkdir(parents=True)
            summary.write_text(json.dumps(dict(final="03_x", versions={"03_x": dict(ok=5, n=10)}, missing={})))
            with mock.patch.object(AL.subprocess, "run", fake):
                rc, s = AL.Runner(run).sealed(run / "a", "fa", "sealed_a_fa")
            logged = (run / "logs" / "sealed_a_fa.log").exists()
        self.assertEqual((rc, s["final"]), (0, "03_x"))
        self.assertEqual(seen[0][0][1:], ["scripts/rsi/sealed.py", "fa", "--all"])
        self.assertEqual(seen[0][1]["cwd"], run / "a")
        self.assertTrue(logged)


class SyncTests(unittest.TestCase):
    """Runner.tests with a real pytest. gso-alt-seed (2026-11-25) lost 8 of its 9 syncs: the merged package's tests
    import `locomani.tasks.scene.skills` absolutely, and run from the candidate directory that read the receiving
    sandbox's own package."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.run = root / "run"
        self.sb = write(root / "sb", {f"src/locomani/{p}__init__.py": "" for p in ("", "tasks/", "tasks/scene/")})
        self.skills = write(self.sb / AL.SKILLS_REL, {"__init__.py": "OLD = 1\n"})
        self.cand = write(root / "cand", {
            "skills/__init__.py": "OLD = 1\nNEW = 2\n",
            "skills/test_new.py": "import locomani.tasks.scene.skills as skills\n\nfrom . import NEW\n\n\n"
                                  "def test_the_merged_code():\n    assert skills.NEW == NEW == 2\n",
        })  # fmt: skip

    def tearDown(self):
        self.tmp.cleanup()

    def own_package_back(self):
        self.assertEqual((self.skills / "__init__.py").read_text(), "OLD = 1\n")
        self.assertEqual(sorted(p.name for p in self.skills.iterdir() if p.name != "__pycache__"), ["__init__.py"])
        self.assertFalse([p for p in self.skills.parent.iterdir() if p.name.endswith(AL.SYNC_ASIDE)])

    def test_an_absolute_import_reads_the_merged_code_and_the_sandbox_gets_its_own_package_back(self):
        ok, last = AL.Runner(self.run).tests(self.sb, "fb", self.cand, "t")
        self.assertTrue(ok, last)
        self.assertIn("1 passed", last)
        self.own_package_back()

    def test_a_failing_test_fails_the_sync_and_the_sandbox_still_gets_its_own_package_back(self):
        write(self.cand, {"skills/test_new.py": "def test_broken():\n    assert False\n"})
        ok, last = AL.Runner(self.run).tests(self.sb, "fb", self.cand, "t")
        self.assertFalse(ok)
        self.assertIn("1 failed", last)
        self.own_package_back()

    def test_a_package_with_no_tests_passes(self):
        """A run from the empty seed scripts/rsi/seeds/atomic (TODO 59.3, user 2026-12-02): the package has no
        skills/test_*.py until an Engineer writes one, and pytest exits 5 when it collects nothing."""
        (self.cand / "skills" / "test_new.py").unlink()
        ok, last = AL.Runner(self.run).tests(self.sb, "fb", self.cand, "t")
        self.assertTrue(ok, last)
        self.assertIn("no tests ran", last)
        self.own_package_back()

    def test_a_package_an_interrupted_call_left_aside_is_put_back_first(self):
        self.skills.rename(self.skills.with_name(self.skills.name + AL.SYNC_ASIDE))
        write(self.skills, {"__init__.py": "LEFT_INSTALLED = 1\n"})  # the merged copy that call had installed
        ok, last = AL.Runner(self.run).tests(self.sb, "fb", self.cand, "t")
        self.assertTrue(ok, last)
        self.own_package_back()


class Init(unittest.TestCase):
    """TODO 60 (user 2026-12-03): the code sync is a switch of `init`, off by default. It decides what the family
    files tell the Reviewer and the Engineer (shares_skills_with), so it is fixed when the sandboxes are made and kept
    in alternate.json for every later `run`."""

    def init(self, *flags: str) -> Path:
        def build(sb: Path, fam: str, sha: str, fresh: bool = True, seed=None) -> None:
            write(sb / AL.SKILLS_REL, BASE)
            write(sb, {"scripts/rsi/knowledge.py": "", f"scripts/rsi/families/{fam}.json": json.dumps({"name": fam})})
            git_init(sb)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = Path(tmp.name) / "run"
        tags = {"fa": "single", "fb": "bimanual"}
        with (mock.patch.object(AL.SB, "build", build), mock.patch.object(AL.KN, "tag_of", lambda sb, f: tags[f]),
              mock.patch("builtins.print")):  # fmt: skip
            self.assertEqual(AL.main(["init", str(run), "fa", "fb", *flags]), 0)
        return run

    @staticmethod
    def note(run: Path, side: str, fam: str):
        return json.loads((run / side / f"scripts/rsi/families/{fam}.json").read_text()).get("shares_skills_with")

    def test_by_default_there_is_no_sync_no_merge_base_and_no_shared_package_in_the_prompts(self):
        run = self.init()
        self.assertIs(json.loads((run / AL.STATE_FILE).read_text())["sync"], False)
        self.assertEqual((self.note(run, "a", "fa"), self.note(run, "b", "fb")), (None, None))
        self.assertFalse((run / "sync").exists())
        self.assertIn("code sync off", AL.status(run))

    def test_with_sync_the_family_files_name_each_other_and_the_base_is_the_common_start(self):
        run = self.init("--sync")
        self.assertIs(json.loads((run / AL.STATE_FILE).read_text())["sync"], True)
        self.assertEqual((self.note(run, "a", "fa")["other"], self.note(run, "b", "fb")["other"]), ("fb", "fa"))
        self.assertEqual((run / "sync/base/skills/pick.py").read_text(), BASE["pick.py"])
        self.assertIn("code sync on", AL.status(run))


class Cli(unittest.TestCase):
    def test_loop_args_that_start_with_a_dash_reach_the_loop(self):
        """2026-11-19 smoke run: `--loop-args "--stub"` stopped argparse (a value starting with `-` read as an
        option); the runbook's `--loop-args "--candidates 3"` did too."""
        seen = {}
        orig = AL.run_all
        AL.run_all = lambda run, iters, runner, max_hours=None: (
            seen.update(args=runner.loop_args, iters=iters) or "done"
        )
        try:
            with tempfile.TemporaryDirectory() as d:
                run = fake_run(Path(d))
                for form in (["--loop-args", "--stub --candidates 1"], ["--loop-args=--stub --candidates 1"]):
                    self.assertEqual(AL.main(["run", str(run), "--iters", "2", *form]), 0)
                    self.assertEqual(seen, dict(args=["--stub", "--candidates", "1"], iters=2))
        finally:
            AL.run_all = orig


class NonInferiorGate(unittest.TestCase):
    def test_c_at_most_b_passes(self):
        GA = _load("rsi_gate_under_test", "gate.py")
        self.assertEqual(GA.non_inferior_fails(dict(b=0, c=0)), [])
        self.assertEqual(GA.non_inferior_fails(dict(b=2, c=2)), [])
        self.assertEqual(GA.non_inferior_fails(dict(b=1, c=2)), ["losses 2 > wins 1"])
        self.assertNotEqual(GA.SYNC_RULE, GA.GATE_RULE)


def _loop_module(name: str):
    names = ("gate", "batch", "family", "scene_round", "digest", "diag_pool", "design", "sealed", "loop")
    saved = {k: sys.modules.pop(k, None) for k in names}
    try:
        return _load(name, "loop.py")
    finally:
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


class LoopSync(unittest.TestCase):
    def test_an_alternating_family_stops_only_on_the_stop_rate(self):
        LP = _loop_module("rsi_loop_alternating_under_test")
        import time as _t

        with tempfile.TemporaryDirectory() as d:
            orig = (LP.REPO, LP.ALTERNATING, LP.MAX_RUN_ITERS, LP.STOP_RATE, LP.MAX_WALL_H)
            LP.REPO = Path(d)
            LP.configure("fam")
            try:
                pool = LP.HIDDEN / "pool_accept"
                pool.mkdir(parents=True)
                for i in range(40):
                    (pool / f"t_s{i}.json").write_text("{}")
                LP.STATE.mkdir(parents=True)
                meta = dict(started="2026-01-01T00:00:00Z", started_s=_t.time() - 30 * 3600)
                LP.MAX_RUN_ITERS, LP.STOP_RATE, LP.MAX_WALL_H = 2, 0.8, 5.0
                with (LP.STATE / "ledger.jsonl").open("a") as fh:
                    for i in range(12):  # twelve rejected gate calls in three iterations, 30 h of wall clock
                        fh.write(json.dumps(dict(t="2026-01-02T00:00:00Z", step="gate", iter=i // 4, accepted=False,
                                                 pool=str(pool), result=dict(candidate_ok=10, incumbent_ok=20))) + "\n")  # fmt: skip
                LP.ALTERNATING = False
                self.assertTrue(LP.stop_reason(meta).startswith("gate calls 12"))
                LP.ALTERNATING = True
                self.assertIsNone(LP.stop_reason(meta))  # no gate-call cap, no wall clock, no iteration cap
                with (LP.STATE / "ledger.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(t="2026-01-02T00:00:00Z", step="gate", accepted=True, pool=str(pool),
                                             sync={"from": "other"}, result=dict(candidate_ok=32, incumbent_ok=20))) + "\n")  # fmt: skip
                self.assertEqual(LP.stop_reason(meta), "the incumbent wins 32/40 >= 80%: sealed set")
            finally:
                LP.REPO, LP.ALTERNATING, LP.MAX_RUN_ITERS, LP.STOP_RATE, LP.MAX_WALL_H = orig

    def test_an_alternating_family_ignores_a_manager_stop_and_takes_second_shots_past_the_cap(self):
        import inspect

        LP = _loop_module("rsi_loop_alternating_src_under_test")
        self.assertIn('step="manager_stop_ignored"', inspect.getsource(LP))
        self.assertIn("if not ALTERNATING and len(run_gates(", inspect.getsource(LP.second_shot))

    def test_the_sync_verdict_is_a_gate_row_without_an_iteration(self):
        LP = _loop_module("rsi_loop_sync_under_test")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            orig = (LP.REPO, LP.subprocess.run)
            LP.REPO = root
            LP.configure("fam")
            (LP.HIDDEN / "pool_accept").mkdir(parents=True)
            cand = write(root / "cand", {"skills/pick.py": "A = 1\n", "candidate.json": '{"set": {}}'})
            h = LP.candidate_hash(cand)

            def fake(args, **kw):  # gate.py: one verdict line in the gate's ledger
                LP.GATE_DIR.mkdir(parents=True, exist_ok=True)
                with (LP.GATE_DIR / "ledger.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(hash=h, accepted=True, reason="accepted (non-inferior)", rule="sync",
                                             result=dict(b=1, c=0, n=40, candidate_ok=20, incumbent_ok=19))) + "\n")  # fmt: skip
                assert "--non-inferior" in args
                return subprocess.CompletedProcess(args, 0, "", "")

            LP.subprocess.run = fake
            try:
                rc = LP.main(["sync", "fam", "--candidate", str(cand), "--source", json.dumps({"from": "other"})])
            finally:
                LP.REPO, LP.subprocess.run = orig
            rows = [json.loads(x) for x in (LP.STATE / "ledger.jsonl").read_text().splitlines()]
        self.assertEqual(rc, 0)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["step"], rows[0]["accepted"], rows[0]["sync"], rows[0]["rule"]),
                         ("gate", True, {"from": "other"}, "sync"))  # fmt: skip
        self.assertNotIn("iter", rows[0])  # a gate call, not an iteration


if __name__ == "__main__":
    unittest.main()
