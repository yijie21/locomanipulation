"""TODO 57.7 (user 2026-12-04): a file a role leaves outside the skills copies is charged to the role that made it.

In gso-one-gso_0154-20261203 iteration 3 the Reviewer ran `eval ... records.py query $q` with `>=` in `$q`; eval made it
a redirect and wrote a file `=` at the sandbox root. The driver took `base_changes` before the Reviewer and checked
for strays only after the Engineers, so `revert_strays` charged `=` to them and all three drafts were void (rules.md
28: the Engineers share the sandbox, a stray voids every draft). Now the Reviewer's strays are put back and recorded
in its review row, and anything still left when the Engineers start is put back in a `stray` row of its own."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "scripts" / "rsi"


def _load(name: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _scene_loop():
    names = ("gate", "batch", "family", "scene_round", "digest", "loop")
    saved = {k: sys.modules.pop(k, None) for k in names}
    sys.path.insert(0, str(HERE))
    try:
        return _load("scene_rsi_loop_57_7", HERE / "loop.py")
    finally:
        sys.path.remove(str(HERE))
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


class StrayAttribution(unittest.TestCase):
    def setUp(self):
        self.lp = _scene_loop()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        # a commit hook's GIT_DIR / GIT_INDEX_FILE must not reach the test's own repository (TODO 29.8)
        for k in [k for k in os.environ if k.startswith("GIT_")]:
            self.addCleanup(os.environ.__setitem__, k, os.environ.pop(k))
        self.sandbox = self.tmp / "sandbox"
        self.sandbox.mkdir()
        git = lambda *a: subprocess.run(["git", *a], cwd=self.sandbox, capture_output=True, text=True, check=True)  # noqa: E731
        git("init", "-q")
        git("config", "user.email", "t@t")
        git("config", "user.name", "t")
        (self.sandbox / "a.txt").write_text("1")
        git("add", "a.txt")
        git("commit", "-qm", "base")
        self.st = self.tmp / "state"
        self.st.mkdir()
        self.it_dir = self.st / "iter_03"
        self.it_dir.mkdir()
        inc_dir = self.tmp / "inc"
        (inc_dir / "skills").mkdir(parents=True)
        (inc_dir / "skills" / "__init__.py").write_text("X = 1\n")
        (inc_dir / "candidate.json").write_text('{"set": {}}')
        self.inc = dict(dir=str(inc_dir), hash=self.lp.candidate_hash(inc_dir), set={})
        self.hyps = dict(notes="n", hypotheses=[dict(id="H1", claim="c", instead="i", delta={"set": {}})])
        self.rows: list[dict] = []

    def test_a_file_the_reviewer_writes_is_put_back_and_recorded_in_its_row(self):
        lp, seen = self.lp, {}

        def fake_claude(role, prompt, schema, it_dir, tools, stub=None, stop=None):
            self.assertEqual(role, "reviewer")
            (self.sandbox / "=").write_text("")  # what `eval ... query feature >= 0.08` leaves behind
            return self.hyps, dict(cost_usd=1.0, session="sr", seconds=1)

        def fake_after_review(n, it_dir, inc, base, base_changes, hyps, common, extra, stub):
            seen.update(base_changes=list(base_changes), exists=(self.sandbox / "=").exists())
            return None

        with (
            mock.patch.multiple(lp, REPO=self.sandbox, STATE=self.st, LOOP=self.tmp, FAMILY="fam", SCOPED=False,
                                STOP_AFTER=None, snapshot=lambda n: None, incumbent=lambda: self.inc,
                                put_skills=lambda p: None, diag_incumbent=lambda inc, it: self.tmp / "diag",
                                refresh_diag_pool=lambda *a: None, unpark=lambda *a: None,
                                knowledge_step=lambda *a: None, attribute=lambda *a: None, prompt_vars=lambda: {},
                                role_tmp=lambda: self.tmp / "scratch", summarize=lambda b: {},
                                parameters_of=lambda inc: {}, round_features=lambda b: [],
                                context=lambda *a, **k: {}, fill=lambda text, **k: "prompt", claude=fake_claude,
                                transcript_leaks=lambda s, samples=None: [], ledger=self.rows.append,
                                after_review=fake_after_review),
            mock.patch.object(lp.DG, "build", lambda base, fam: ""),
        ):  # fmt: skip
            lp.iterate(3, {}, stub=False)
        self.assertFalse((self.sandbox / "=").exists())
        review = [r for r in self.rows if r["step"] == "review"]
        self.assertEqual(len(review), 1)
        self.assertEqual(review[0]["stray"], ["="])
        self.assertFalse(review[0]["void"])  # the Reviewer writes no code: its hypotheses still stand
        self.assertEqual(seen, dict(base_changes=[], exists=False))
        self.assertIn("review stray ['=']", lp.iteration_line(3, self.rows))

    def _engineers(self, own_stray: str | None) -> None:
        lp = self.lp
        dec = dict(decision="engineer", hypotheses=["H1", "H1", "H1"], reason="r")

        def fake_claude(role, prompt, schema, it_dir_, tools, stub=None, stop=None):
            if role.startswith("engineer_"):
                k = int(role.split("_")[1])
                (self.it_dir / f"cand_{k}" / "skills" / "__init__.py").write_text(f"X = {k + 1}\n")
                if own_stray and k == 2:
                    (self.sandbox / own_stray).write_text("x")
                return (dict(mechanism=f"m{k}", files_changed=["__init__.py"], set={}, tests="t"),
                        dict(cost_usd=1.0, session=f"s{k}", seconds=1))  # fmt: skip
            if role == "composer":
                return (dict(decision="adopt", adopted=1, notes="n", mechanism="m1"),
                        dict(cost_usd=1.0, session="sc", seconds=1))  # fmt: skip
            raise AssertionError(role)

        common = dict(RULES="r", PLAN="p", SIM_PY="py", POOL="pool", FAMILY="fam", FAMILY_FILE="ff", N_DIAG=15,
                      LIBRARY="", DIAG_INC="d", TMP="t")  # fmt: skip
        with (
            mock.patch.multiple(self.lp, REPO=self.sandbox, STATE=self.st, LOOP=self.tmp, FAMILY="fam", CANDIDATES=3,
                                claude=fake_claude, ledger=self.rows.append,
                                transcript_leaks=lambda s, samples=None: [], put_skills=lambda p: None,
                                named_objects=lambda s, names=None: [], context=lambda *a, **k: {},
                                pool_view=lambda *a, **k: [], hide_void=lambda *a, **k: None,
                                gate_candidate=lambda n, it, cand, stub, **k: None),
            mock.patch.object(lp.B, "run_jobs", lambda *a, **k: {}),
            mock.patch.object(lp, "flips", lambda a, b: dict(ok=0, incumbent_ok=0, n=0, fixed=[], broken=[])),
        ):  # fmt: skip
            lp.engineer_step(3, self.it_dir, self.inc, self.hyps, [], dec, common, [], stub=False)

    def test_a_file_left_before_the_engineers_is_not_charged_to_their_drafts(self):
        (self.sandbox / "=").write_text("")  # left by a step before the Engineers (a probe, a design, the Manager)
        self._engineers(own_stray=None)
        self.assertFalse((self.sandbox / "=").exists())
        self.assertEqual([r["files"] for r in self.rows if r["step"] == "stray"], [["="]])
        eng = [r for r in self.rows if r["step"] == "engineer"]
        self.assertEqual([(r["candidate"], r["void"], r["stray"]) for r in eng],
                         [(1, False, []), (2, False, []), (3, False, [])])  # fmt: skip
        self.assertEqual([r["decision"] for r in self.rows if r["step"] == "compose"], ["adopt"])
        self.assertIn("stray before the engineers ['=']", self.lp.iteration_line(3, self.rows))

    def test_an_engineers_own_stray_still_voids_every_draft(self):
        self._engineers(own_stray="junk.txt")  # rules.md 28: whose it is cannot be told, so every draft is void
        self.assertFalse((self.sandbox / "junk.txt").exists())
        self.assertEqual([r for r in self.rows if r["step"] == "stray"], [])
        eng = [r for r in self.rows if r["step"] == "engineer"]
        self.assertEqual([(r["void"], r["stray"]) for r in eng], [(True, ["junk.txt"])] * 3)
        self.assertEqual([r["reason"] for r in self.rows if r["step"] == "compose"], ["no valid candidate"])


if __name__ == "__main__":
    unittest.main()
