"""The knowledge library with more than one task and more than two families (TODO 62.7, user 2026-12-09): an entry's
`task`, the put-in's stages, the columns of several other families (all / some / own), KNOWLEDGE.md's sections by
distance from the reader, and the build's `--other` given more than once."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))

import knowledge as KN  # noqa: E402


def E(eid: str, tag: str, task: str | None) -> dict:
    e = dict(id=eid, version=1, status="candidate", tag=tag, generality="multi_object",
             condition={"all": [{"feature": "start.obj_min_width_m", "op": "<=", "value": 0.02}]},
             signature=dict(reads_as="the jaw closes above the thin section"),
             repair=dict(works="in grip, change grip's height", does_not=[], stage=["grip"], calls=["grip"]),
             evidence=dict(by_object={}), source=dict(family=eid.split("/")[0], iters=[1]))  # fmt: skip
    return dict(e, task=task) if task else e


def family_file(root: Path, name: str, **spec) -> Path:
    f = root / "scripts" / "rsi" / "families" / f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(spec))
    return root


class Vocabulary(unittest.TestCase):
    def test_the_stages_cover_the_put_in_and_the_format_moved(self):
        self.assertEqual(KN.STAGES[KN.STAGES.index("hold_still") + 1 :], ("carry", "place", "release", "recover"))
        self.assertEqual(KN.FORMAT, 3)
        self.assertEqual(KN.form_problems(dict(stage=["carry", "release"], calls=["release"])), [])

    def test_task_of_reads_the_family_file_and_an_old_entry_is_a_grasp(self):
        with tempfile.TemporaryDirectory() as d:
            root = family_file(family_file(Path(d), "put", knowledge_task="place"), "pick")
            self.assertEqual([KN.task_of(root, f) for f in ("put", "pick", "missing")], ["place", "grasp", "grasp"])
        self.assertEqual((KN.entry_task({}), KN.entry_task(dict(task="place"))), ("grasp", "place"))


class Columns(unittest.TestCase):
    ROWS = {"fa": [dict(label="a", **{"start.obj_min_width_m": 0.03, "failure_class": "fell"})],
            "fc": [dict(label="c", **{"start.obj_min_width_m": 0.05, "failure_class": "slip", "posture.slipped": 1})]}  # fmt: skip

    def shared(self, *fams: str):
        with mock.patch.object(KN, "diag_rows", lambda sb, f: self.ROWS[f]):
            return KN.shared_of([(Path("x"), f) for f in fams])

    def test_three_families_mark_all_some_and_own(self):
        s = self.shared("fa", "fc")
        self.assertEqual((s.families, s.owners["posture.slipped"]), (["fa", "fc"], ["fc"]))
        self.assertEqual(KN.column_mark("start.obj_min_width_m", s), " all")
        self.assertEqual(KN.column_mark("failure_class", s), " all (their values: fell, slip)")
        self.assertEqual(KN.column_mark("posture.slipped", s), " some: fc")
        self.assertEqual(KN.column_mark("walk.blocking.role", s), " own")

    def test_a_clause_is_own_only_when_no_other_family_can_meet_it(self):
        s = self.shared("fa", "fc")
        cond = {
            "all": [
                {"feature": "failure_class", "op": "==", "value": "slip"},  # fc's rounds take it
                {"feature": "posture.slipped", "op": ">", "value": 0},  # fc has the column
                {"feature": "failure_class", "op": "==", "value": "tipped"},  # no other family takes it
                {"feature": "walk.blocking.role", "op": "==", "value": "x"},  # no other family has it
            ]
        }
        self.assertEqual(KN.own_only(cond, s), ["failure_class == tipped", "walk.blocking.role == x"])  # fmt: skip

    def test_one_other_family_keeps_both_and_own(self):
        s = self.shared("fa")
        self.assertEqual(KN.column_mark("failure_class", s), " both (other family's values: fell)")
        self.assertEqual(KN.column_mark("start.obj_min_width_m", s), " both")
        self.assertEqual(KN.column_mark("posture.slipped", s), " own")

    def test_the_evidence_key_follows_the_task(self):
        m = dict(key="k", slug="k", ids=[[0, "H1"]], claims=[], insteads=[], flips={}, gate=None)
        with mock.patch.object(KN, "render_evidence", lambda *a: "t"):
            key = lambda task: KN.evidence_key(m, [], [], "note", "single", True, task=task)  # noqa: E731
            self.assertNotEqual(key("grasp"), key("place"))
            self.assertEqual(key("grasp"), key("grasp"))

    def test_a_family_without_rounds_is_unknown_not_one_without_columns(self):
        # bug check 2026-12-10: the first family's first build marked every column `own`
        rows = dict(self.ROWS, fb=[], fd=[])
        with mock.patch.object(KN, "diag_rows", lambda sb, f: rows[f]):
            self.assertIsNone(KN.shared_of([(Path("x"), "fb"), (Path("x"), "fd")]))
            s = KN.shared_of([(Path("x"), "fb"), (Path("x"), "fa"), (Path("x"), "fd")])
        self.assertEqual(s.families, ["fa"])
        self.assertEqual(KN.column_mark("failure_class", s), " both (other family's values: fell)")
        self.assertEqual(KN.own_only({"all": [{"feature": "walk.blocking.role", "op": "==", "value": "x"}]}, None), [])

    def test_a_kept_entry_follows_the_other_families_columns_without_a_new_text(self):
        # bug check 2026-12-10: the other families' columns were in the cache key and rebuilt every entry
        slip = {"feature": "failure_class", "op": "==", "value": "slip"}
        role = {"feature": "walk.blocking.role", "op": "==", "value": "x"}
        e = dict(id="fp/m", condition={"all": [slip, role]}, signature=dict(reads_as="s"), repair=dict(text="r"),
                 audit=dict(warnings=["kept after a retry: x"]))  # fmt: skip
        self.assertIs(KN.keep_reach(e, None), e)  # the others are unknown: as it is
        self.assertIsNone(KN.keep_reach(e, self.shared("fa")))  # built before they had rounds: two own-only clauses
        both = dict(e, condition=dict(e["condition"], own_only=["failure_class == slip", "walk.blocking.role == x"]))
        self.assertIs(KN.keep_reach(both, self.shared("fa")), both)  # as when it was built
        got = KN.keep_reach(both, self.shared("fa", "fc"))  # fc's rounds take `slip` now: one clause less
        self.assertEqual(got["condition"]["own_only"], ["walk.blocking.role == x"])
        self.assertEqual(got["audit"]["warnings"], ["kept after a retry: x",
                                                    "own-only clauses without own_only_why: walk.blocking.role == x"])  # fmt: skip
        self.assertEqual(KN.fingerprint(got), KN.fingerprint(both))  # the same entry for a transfer test
        self.assertEqual(KN.fingerprint(got), KN.fingerprint(e))
        self.assertNotEqual(KN.fingerprint(dict(e, repair=dict(text="other"))), KN.fingerprint(e))
        one = dict(e, condition={"all": [slip], "own_only": ["failure_class == slip"]},
                   audit=dict(warnings=["own-only clauses without own_only_why: failure_class == slip"]))  # fmt: skip
        free = KN.keep_reach(one, self.shared("fc"))
        self.assertEqual((free["condition"], free["audit"]["warnings"]), ({"all": [slip]}, []))


class Build(unittest.TestCase):
    def test_entries_carry_the_familys_task_and_the_build_reads_every_other_family(self):
        seen = {}

        def consolidate(mech, table, ranked, ctx, scene_note, stub=None, problems=None, shared=None):
            seen["shared"] = shared
            return {}, dict(cost_usd=0.0, outside=[])

        body = dict(E("x", "single", None), generality_why="w", evidence=dict(by_object={}, separation=dict(p=1.0)))
        del body["id"], body["tag"]
        m = dict(key="i00_H1", slug="H1", ids=[(0, "H1")], claims=[], insteads=[], flips={}, gate=None, drafts=[])
        with tempfile.TemporaryDirectory() as d:
            root = family_file(Path(d) / "sb", "fp", knowledge_task="place")
            out = Path(d) / "lib"
            patches = dict(mechanisms=lambda loop, iters=None: [m], evidence_table=lambda m, rows: [dict(label="r")],
                           rank_columns=lambda t, allowed=None: [], render_evidence=lambda *a: "t",
                           consolidate=consolidate, validate=lambda *a, **k: (dict(body, warnings=[]), []),
                           design_gates=lambda loop, iters=None: [], usage_rows=lambda *a: [],
                           _stub_output=lambda table: {},
                           diag_rows=lambda sb, f: Columns.ROWS.get(f, []))  # fmt: skip
            with mock.patch.multiple(KN, **patches):
                summary = KN.build(root, "fp", out, stub=True, ctx_root=Path(d) / "ctx",
                                   other=[(Path(d) / "a", "fa"), (Path(d) / "c", "fc")])  # fmt: skip
            [entry] = KN.entries(out)
            index = (out / "INDEX.md").read_text()
        self.assertEqual((summary["task"], entry["task"], entry["id"]), ("place", "place", "fp/i00_H1"))
        self.assertEqual(seen["shared"].families, ["fa", "fc"])
        self.assertIn("| task | id | tag |", index)
        self.assertIn("| place | fp/i00_H1 | mixed |", index)

    def test_another_familys_new_value_keeps_the_entries_and_their_fingerprints(self):
        # bug check 2026-12-10: fd's rounds show a new failure class; fp's build must not call the Consolidator again
        calls = []

        def consolidate(mech, table, ranked, ctx, scene_note, stub=None, problems=None, shared=None):
            calls.append(sorted(shared["failure_class"]) if shared is not None else None)
            return {}, dict(cost_usd=0.0, outside=[])

        def validate(so, table, flips, names, shared, last=False):
            cond = {"all": [{"feature": "failure_class", "op": "==", "value": "fell"}]}
            return dict(body, condition=cond, signature=dict(reads_as=f"text {len(calls)}"), warnings=[]), []

        body = dict(E("x", "single", None), generality_why="w", evidence=dict(by_object={}, separation=dict(p=1.0)))
        del body["id"], body["tag"]
        m = dict(key="i00_H1", slug="H1", ids=[(0, "H1")], claims=[], insteads=[], flips={}, gate=None, drafts=[])
        rows = {"fa": [dict(label="a", failure_class="fell")], "fd": []}
        with tempfile.TemporaryDirectory() as d:
            root = family_file(Path(d) / "sb", "fp")
            out = Path(d) / "lib"
            patches = dict(mechanisms=lambda loop, iters=None: [m], evidence_table=lambda m, rows: [dict(label="r")],
                           rank_columns=lambda t, allowed=None: [], render_evidence=lambda *a: "t",
                           consolidate=consolidate, validate=validate,
                           design_gates=lambda loop, iters=None: [], usage_rows=lambda *a: [],
                           _stub_output=lambda table: {}, diag_rows=lambda sb, f: rows.get(f, []))  # fmt: skip
            prints = []
            with mock.patch.multiple(KN, **patches):
                for new in (None, "slip", "tipped"):
                    if new:
                        rows["fd"] = rows["fd"] + [dict(label=new, failure_class=new)]
                    KN.build(root, "fp", out, stub=True, ctx_root=Path(d) / "ctx",
                             other=[(Path(d) / "a", "fa"), (Path(d) / "d", "fd")])  # fmt: skip
                    prints.append(KN.fingerprint(KN.entries(out)[0]))
        self.assertEqual(calls, [["fell"]])  # one model call in three builds
        self.assertEqual(len(set(prints)), 1)

    def test_the_cli_takes_other_more_than_once(self):
        with tempfile.TemporaryDirectory() as d:
            sb = Path(d) / "sb"
            (sb / KN.VISIBLE / "fp" / "loop").mkdir(parents=True)
            (sb / KN.VISIBLE / "fp" / "loop" / "ledger.jsonl").write_text("")
            with mock.patch.object(KN, "build", return_value={}) as build, mock.patch("builtins.print"):
                KN.main(["build", str(sb), "fp", "--out", str(Path(d) / "lib"), "--stub",
                         "--other", str(Path(d) / "a"), "fa", "--other", str(Path(d) / "c"), "fc"])  # fmt: skip
            other = build.call_args[0][7]
            self.assertEqual(other, [((Path(d) / "a").resolve(), "fa"), ((Path(d) / "c").resolve(), "fc")])


class Sections(unittest.TestCase):
    ENTS = [E("gs/x", "single", None), E("gb/x", "bimanual", None), E("ps/x", "single", "place"),
            E("pb/x", "bimanual", "place")]  # fmt: skip

    @staticmethod
    def order(md: str) -> list[tuple[str, str]]:
        return re.findall(r"^## .*\(task (\w+), tag (\w+)\)", md, flags=re.M)

    def test_the_readers_own_group_comes_first_then_its_hands_then_its_task(self):
        md = KN.render_library(self.ENTS, [], reader="ps", reader_tag="single", reader_task="place")
        self.assertEqual(self.order(md), [("place", "single"), ("grasp", "single"), ("place", "bimanual"),
                                          ("grasp", "bimanual")])  # fmt: skip
        self.assertIn("## One-hand place (task place, tag single): 1 entry", md)
        self.assertIn("## Two-hand pick (task grasp, tag bimanual): 1 entry", md)
        for line in ("This family's own kind of task.", "The same hands on another task.",
                     "The same task with the other hands.", "Another task with the other hands."):  # fmt: skip
            self.assertIn(line, md)
        md = KN.render_library(self.ENTS, [], reader="gb", reader_tag="bimanual", reader_task="grasp")
        self.assertEqual(self.order(md), [("grasp", "bimanual"), ("place", "bimanual"), ("grasp", "single"),
                                          ("place", "single")])  # fmt: skip

    def test_without_a_reader_the_groups_follow_task_then_hands(self):
        md = KN.render_library(self.ENTS, [])
        self.assertEqual(self.order(md), [("grasp", "single"), ("grasp", "bimanual"), ("place", "single"),
                                          ("place", "bimanual")])  # fmt: skip
        self.assertNotIn("This family's own kind of task.", md)

    def test_a_library_of_grasp_entries_read_by_a_grasp_family_keeps_todays_layout(self):
        md = KN.render_library(self.ENTS[:2], [], reader="gb", reader_tag="bimanual", reader_task="grasp")
        self.assertLess(md.index("## One-hand pick (tag single): 1 entry"), md.index("## Two-hand pick (tag bimanual)"))
        self.assertNotIn("(task ", md)
        self.assertEqual(md, KN.render_library(self.ENTS[:2], [], reader="gb"))

    def test_a_place_reader_sees_groups_even_when_the_library_has_only_grasp_entries(self):
        md = KN.render_library(self.ENTS[:2], [], reader="ps", reader_tag="single", reader_task="place")
        self.assertEqual(self.order(md), [("grasp", "single"), ("grasp", "bimanual")])

    def test_write_hits_reads_the_readers_task_and_hands_from_its_family_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = family_file(Path(d), "ps", knowledge_task="place", knowledge_tag="single")
            lib = root / "scripts" / "rsi" / "knowledge"
            KN.save_entries(lib, self.ENTS)
            with mock.patch.object(KN.RC, "scan", lambda *a, **k: []):
                KN.write_hits(root, root / "rounds", root / "it", "ps", pool=root / "pool")
            md = (lib / KN.ROLE_FILE).read_text()
        self.assertEqual(self.order(md)[0], ("place", "single"))


if __name__ == "__main__":
    unittest.main()
