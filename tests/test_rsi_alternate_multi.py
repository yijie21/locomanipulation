"""scripts/rsi/alternate.py with three and more families (TODO 62.6, user 2026-12-09): the sandboxes a, b, c, ..., the
rotation in the order given, a build that reads every other family, the stops, the sealed sets in order, `init`'s
checks, and a two-family state from before. The two-family paths are tests/test_rsi_alternate.py's, unchanged."""

from __future__ import annotations

import importlib.util
import json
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


AL = _load("rsi_alternate_multi_under_test", "alternate.py")

BASE = {"__init__.py": "def plan_for(task):\n    return None\n"}
F3 = ("f1", "f2", "f3")
F4 = ("f1", "f2", "f3", "f4")


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def git_init(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                                                 "--allow-empty", "-m", "x"]):  # fmt: skip
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def fake_run(root: Path, fams, tasks: bool = True) -> Path:
    """A run directory as init leaves it without the code sync: one git sandbox per family with the skills package,
    the empty library and the state. `tasks` False writes a state from before TODO 62 (no `tasks`)."""
    run = root / "run"
    for side in AL.sides(len(fams)):
        sb = run / side
        write(sb / AL.SKILLS_REL, BASE)
        (sb / ".gitignore").write_text("scripts/rsi/knowledge/KNOWLEDGE.md\noutputs/\n")
        git_init(sb)
    (run / "knowledge").mkdir()
    st = dict(families=list(fams), tags=["single", "bimanual"] * (len(fams) // 2) + ["single"] * (len(fams) % 2),
              ref="x", sync=False, created="t", iter=0, turn=0, phase="loop", loop_mark=None, stopped={}, blocked=None,
              events=[])  # fmt: skip
    if tasks:
        st["tasks"] = ["grasp"] * len(fams)
    AL.jdump(run / AL.STATE_FILE, st)
    return run


class FakeRunner:
    """Records the calls; a family in `stops` writes a stop row at its first loop."""

    def __init__(self, run: Path, stops=None):
        self.run, self.calls, self.others, self.stops = run, [], [], stops or {}
        self.loop_args: list[str] = []

    def loop(self, sb: Path, family: str, tag: str) -> int:
        self.calls.append(("loop", family))
        assert (sb / "scripts/rsi/knowledge").is_dir()
        led = sb / AL.VISIBLE / family / "loop" / "ledger.jsonl"
        led.parent.mkdir(parents=True, exist_ok=True)
        n = sum(1 for c in self.calls if c == ("loop", family)) - 1
        with led.open("a") as fh:
            fh.write(json.dumps(dict(step="gate", iter=n, accepted=True)) + "\n")
            if family in self.stops:
                fh.write(json.dumps(dict(step="stop", reason=self.stops[family])) + "\n")
        return 0

    def build(self, sb: Path, family: str, other=None) -> dict:
        self.calls.append(("build", family))
        self.others.append(other)
        lib = self.run / "knowledge"
        KN.save_entries(lib, [e for e in KN.entries(lib) if KN.source_family(e) != family]
                        + [dict(id=f"{family}/m", tag="single", source=dict(family=family))])  # fmt: skip
        return dict(entries=1, cost_usd=0.0, tag="single")

    def sealed(self, sb: Path, family: str, tag: str):
        self.calls.append(("sealed", family, sb.name))
        return 0, dict(final="01_x", versions={"01_x": dict(ok=5, n=10)}, missing={})


class Turns(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_of(self, fams, **kw) -> Path:
        return fake_run(Path(self.tmp.name), fams, **kw)

    def test_sides_are_letters_in_order(self):
        self.assertEqual(AL.sides(2), AL.SIDES)
        self.assertEqual(AL.sides(4), ("a", "b", "c", "d"))
        for n in (1, 27):
            with self.assertRaises(SystemExit):
                AL.sides(n)

    def test_four_families_take_one_turn_each_in_the_order_given(self):
        run = self.run_of(F4)
        r = FakeRunner(run)
        self.assertEqual(AL.run_all(run, 1, r), "1 iterations done")
        want = [(s, f) for f in F4 for s in ("loop", "build")] + [("sealed", f, side) for f, side in zip(F4, "abcd")]
        self.assertEqual(r.calls, want)
        st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertEqual((st["iter"], st["turn"], st["phase"]), (1, 0, "loop"))
        self.assertEqual(list(st["sealed"]), list(F4))
        self.assertEqual({e["step"] for e in st["events"]}, {"loop", "build", "sealed", "end"})  # no sync phase

    def test_build_gets_every_other_familys_sandbox_in_order(self):
        run = self.run_of(F3)
        r = FakeRunner(run)
        AL.run_all(run, 1, r)
        self.assertEqual(r.others[1], [(run / "a", "f1"), (run / "c", "f3")])
        self.assertEqual(r.others[2], [(run / "a", "f1"), (run / "b", "f2")])

    def test_a_stopped_family_is_skipped_and_the_others_go_on(self):
        run = self.run_of(F3)
        r = FakeRunner(run, stops={"f2": "the incumbent wins 19/20 >= 95%"})
        self.assertEqual(AL.run_all(run, 2, r), "2 iterations done")
        self.assertEqual([c for c in r.calls if c[0] == "loop"],
                         [("loop", "f1"), ("loop", "f2"), ("loop", "f3"), ("loop", "f1"), ("loop", "f3")])  # fmt: skip
        st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertIn(("f2", "skip"), [(e.get("family"), e["step"]) for e in st["events"]])
        self.assertIn("f2/m", [e["id"] for e in KN.entries(run / "knowledge")])  # its entries stay
        self.assertEqual([c for c in r.calls if c[0] == "sealed"],
                         [("sealed", "f1", "a"), ("sealed", "f2", "b"), ("sealed", "f3", "c")])  # fmt: skip

    def test_the_run_ends_when_every_family_has_stopped(self):
        run = self.run_of(F3)
        why = AL.run_all(run, 5, FakeRunner(run, stops=dict.fromkeys(F3, "no progress: 2 iterations")))
        self.assertTrue(why.startswith("all 3 families have stopped: f1: no progress"), why)

    def test_a_run_resumes_at_the_family_whose_turn_it_was(self):
        run = self.run_of(F4)
        st = json.loads((run / AL.STATE_FILE).read_text())
        AL.jdump(run / AL.STATE_FILE, dict(st, turn=2))
        r = FakeRunner(run)
        AL.run_all(run, 1, r)
        self.assertEqual([c[1] for c in r.calls if c[0] == "loop"], ["f3", "f4"])

    def test_a_stub_run_skips_every_sealed_set(self):
        run = self.run_of(F3)
        r = FakeRunner(run)
        r.loop_args = ["--stub"]
        AL.run_all(run, 1, r)
        st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertEqual([(e["family"], e["skipped"]) for e in st["events"] if e["step"] == "sealed"],
                         [(f, "stub") for f in F3])  # fmt: skip

    def test_a_two_family_state_from_before_has_no_tasks_and_still_runs(self):
        run = self.run_of(("fa", "fb"), tasks=False)
        r = FakeRunner(run)
        self.assertEqual(AL.run_all(run, 1, r), "1 iterations done")
        self.assertEqual(r.others, [(run / "b", "fb"), (run / "a", "fa")])  # one other family: a tuple, as before
        self.assertIn("families ['fa', 'fb']", AL.status(run))
        self.assertIn("fa's half, phase loop", AL.status(run))

    def test_status_names_the_tasks_and_every_familys_loop(self):
        run = self.run_of(F3)
        AL.run_all(run, 1, FakeRunner(run))
        shown = AL.status(run)
        self.assertIn("tasks ['grasp', 'grasp', 'grasp']", shown)
        self.assertIn(f"{F3[0]}'s turn, phase loop", shown)  # three families take turns; two keep "half"
        for f in F3:
            self.assertIn(f"\n{f} ", shown)


class Init(unittest.TestCase):
    """`init` with any number of families: one sandbox each, all from the first one's package, no code sync."""

    TAGS = {"fa": "single", "fb": "bimanual", "fc": "single"}

    def init(self, *args: str, other_package: str | None = None) -> Path:
        def build(sb: Path, fam: str, sha: str, fresh: bool = True, seed=None) -> None:
            write(sb / AL.SKILLS_REL, dict(BASE, **({"extra.py": "X = 1\n"} if fam == other_package else {})))
            spec = dict(name=fam, **({"knowledge_task": "place"} if fam == "fc" else {}))
            write(sb, {"scripts/rsi/knowledge.py": "", f"scripts/rsi/families/{fam}.json": json.dumps(spec)})
            git_init(sb)

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = run = Path(tmp.name) / "run"
        with (mock.patch.object(AL.SB, "build", build), mock.patch.object(AL.KN, "tag_of", lambda sb, f: self.TAGS[f]),
              mock.patch("builtins.print") as out):  # fmt: skip
            self.assertEqual(AL.main(["init", str(run), *args]), 0)
        self.printed = json.loads(out.call_args[0][0])
        return run

    def test_three_families_get_sandboxes_a_b_c_and_the_state_keeps_tags_and_tasks(self):
        run = self.init("fa", "fb", "fc")
        st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertEqual((st["families"], st["tags"], st["tasks"], st["sync"]),
                         (["fa", "fb", "fc"], ["single", "bimanual", "single"], ["grasp", "grasp", "place"], False))  # fmt: skip
        self.assertTrue(all((run / s / AL.SKILLS_REL).is_dir() for s in "abc"))
        self.assertFalse((run / "sync").exists())
        self.assertEqual(self.printed["tasks"], ["grasp", "grasp", "place"])

    def test_sync_is_for_two_families_only(self):
        with self.assertRaises(SystemExit) as cm:
            self.init("fa", "fb", "fc", "--sync")
        self.assertIn("--sync", str(cm.exception))
        self.assertFalse(self.run_dir.exists())

    def test_a_family_named_twice_or_alone_is_refused(self):
        for fams in (("fa", "fb", "fa"), ("fa",)):
            with self.assertRaises(SystemExit):
                self.init(*fams)
            self.assertFalse(self.run_dir.exists())

    def test_every_sandbox_must_start_from_the_first_ones_package(self):
        with self.assertRaises(SystemExit) as cm:
            self.init("fa", "fb", "fc", other_package="fc")
        self.assertIn("fa and fc start from different skills packages", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
