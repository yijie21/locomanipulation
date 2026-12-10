"""TODO 61 (user 2026-12-03, /grill-me Q1-Q23): how the shared knowledge library is built and tested across families --
no_plan rounds as evidence, thin entries, a repair's stages and motor calls, shared and own-only columns, design
notes, the transfer test (loop.py port_step) and how its verdicts are counted and shown."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "rsi"))

import knowledge as KN  # noqa: E402
import records as RC  # noqa: E402


def _scene_loop():
    """scripts/rsi/loop.py under a private name (test_rsi_knowledge.py's way): the modules it pulls in share their
    names with the scalebfm experiment's, so they are put back out of sys.modules afterwards."""
    names = ("gate", "batch", "family", "scene_round", "digest", "diag_pool", "design", "sealed", "loop")
    saved = {k: sys.modules.pop(k, None) for k in names}
    spec = importlib.util.spec_from_file_location("rsi_scene_loop_transfer", REPO / "scripts" / "rsi" / "loop.py")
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
NAMES = {"Wolf_1", "Wolf_1_object", "Wolf", "Mug_2", "Mug_2_object", "Mug"}


def row(label, ok, version="inc0", **cols):
    return dict(label=label, task=label.rsplit("_s", 1)[0], ok=int(ok), version=version, **cols)


def so(cond, **rep):
    return dict(condition=cond, signature=dict(reads_as="the jaw closes above the thin section"),
                repair=dict(dict(works="in grip, change grip's height to the section's middle", does_not=[],
                                 stage=["grip"], calls=["grip"]), **rep))  # fmt: skip


THIN_TABLE = [
    dict(row("pick_Wolf_1_s1", False, **{"start.obj_min_width_m": 0.015}), flip="fixed"),
    dict(row("pick_Wolf_1_s2", False, **{"start.obj_min_width_m": 0.06}), flip="unchanged"),
    dict(row("pick_Mug_2_s3", True, **{"start.obj_min_width_m": 0.09}), flip="unchanged"),
]
THIN_FLIPS = {"inc0:pick_Wolf_1_s1": "fixed"}
THIN_COND = {"all": [{"feature": "start.obj_min_width_m", "op": "<=", "value": 0.02}]}


class NoPlanRounds(unittest.TestCase):
    def test_a_refused_round_is_a_row_only_when_asked(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "pick_Wolf_1_s1.json").write_text(json.dumps(dict(label="pick_Wolf_1_s1", task="pick_Wolf_1", ok=False,
                                                                   failure_class="no_plan")))  # fmt: skip
            (p / "pick_Wolf_1_s2.json").write_text(json.dumps(dict(label="pick_Wolf_1_s2", task="pick_Wolf_1", ok=False,
                                                                   failure_class="fell")))  # fmt: skip
            self.assertEqual(RC.scan([(p, "fam")], "h"), [])
            self.assertEqual([r["label"] for r in RC.scan([(p, "fam")], "h", no_plan=True)], ["pick_Wolf_1_s1"])


class ThinEntries(unittest.TestCase):
    def test_one_fixed_round_gives_a_thin_entry_without_a_separation_test(self):
        entry, problems = KN.validate(so(THIN_COND), THIN_TABLE, THIN_FLIPS, NAMES)
        self.assertEqual(problems, [])
        self.assertEqual(entry["generality"], "thin")
        self.assertEqual(entry["evidence"]["diag_rounds"], ["pick_Wolf_1_s1"])

    def test_a_thin_condition_must_hold_on_its_round(self):
        cond = {"all": [{"feature": "start.obj_min_width_m", "op": ">=", "value": 0.05}]}
        entry, problems = KN.validate(so(cond), THIN_TABLE, THIN_FLIPS, NAMES)
        self.assertIsNone(entry)
        self.assertTrue(any("fewer than 1" in p for p in problems), problems)

    def test_two_flipped_rounds_are_not_thin(self):
        t = [dict(THIN_TABLE[0]), dict(THIN_TABLE[1], flip="broken"), THIN_TABLE[2]]
        entry, problems = KN.validate(so(THIN_COND), t, dict(THIN_FLIPS, **{"inc0:pick_Wolf_1_s2": "broken"}), NAMES)
        self.assertIsNone(entry)
        self.assertTrue(any("fewer than 2" in p for p in problems), problems)


class RepairForm(unittest.TestCase):
    def test_stage_calls_and_code_names_send_a_first_attempt_back(self):
        bad = so(THIN_COND, stage=["fly"], calls=["grasp"], works="call pick.top_axis( with a lower height")
        entry, problems = KN.validate(bad, THIN_TABLE, THIN_FLIPS, NAMES, last=False)
        self.assertIsNone(entry)
        self.assertTrue(any("stage 'fly'" in p for p in problems), problems)
        self.assertTrue(any("call 'grasp'" in p for p in problems), problems)
        self.assertTrue(any("names code" in p for p in problems), problems)

    def test_the_last_attempt_is_cleaned_and_kept_with_warnings(self):
        bad = so(THIN_COND, stage=["fly", "grip"], calls=["grasp", "grip"])
        entry, problems = KN.validate(bad, THIN_TABLE, THIN_FLIPS, NAMES, last=True)
        self.assertEqual(problems, [])
        self.assertEqual(entry["repair"]["stage"], ["grip"])
        self.assertEqual(entry["repair"]["calls"], ["grip"])
        self.assertTrue(any("fly" in w for w in entry["warnings"]))

    def test_code_name_spares_goals_and_plain_words(self):
        self.assertIsNone(KN.CODE_NAME.search("until lifted(X, 0.05, 2) holds, in lift change hold's duration"))
        for s in ("edit grasp_common.py", "call top_axis(obj)", "use pick.pick(ctx)"):
            self.assertIsNotNone(KN.CODE_NAME.search(s), s)


class SharedColumns(unittest.TestCase):
    OTHER = [dict(label=f"x{i}", **{"start.obj_min_width_m": 0.03, "failure_class": "fell"}) for i in range(9)] + [
        dict(label="x9", **{"posture.ok": 1})
    ]

    def test_columns_set_on_a_tenth_of_the_other_familys_rows_are_shared(self):
        shared = KN.shared_columns(self.OTHER)
        self.assertIsNone(shared["start.obj_min_width_m"])  # numeric
        self.assertEqual(shared["failure_class"], {"fell"})
        self.assertNotIn("walk.blocking.role", shared)
        self.assertEqual(KN.column_mark("start.obj_min_width_m", shared), " both")
        self.assertEqual(KN.column_mark("failure_class", shared), " both (other family's values: fell)")
        self.assertEqual(KN.column_mark("walk.blocking.role", shared), " own")
        self.assertEqual(KN.column_mark("walk.blocking.role", None), "")

    def test_own_only_clauses_are_marked_and_warned_without_a_reason(self):
        shared = KN.shared_columns(self.OTHER)
        cond = {"all": [*THIN_COND["all"], {"feature": "failure_class", "op": "==", "value": "slip"}]}
        t = [dict(r, failure_class="slip") for r in THIN_TABLE]
        entry, _ = KN.validate(so(cond), t, THIN_FLIPS, NAMES, shared)
        self.assertEqual(entry["condition"]["own_only"], ["failure_class == slip"])
        self.assertTrue(any("own_only_why" in w for w in entry["warnings"]))
        cond = dict(cond, own_only_why="the slip is what the shared columns do not see")
        entry, _ = KN.validate(so(cond), t, THIN_FLIPS, NAMES, shared)
        self.assertFalse(any("own_only_why" in w for w in entry["warnings"]))
        self.assertEqual(KN.own_only(cond, None), [])


def design_loop(root: Path, incumbent_ok: int = 0) -> Path:
    loop = root / "outputs/scene_rsi_20261016/fam/loop"
    it = loop / "iter_00"
    (it / "candidate" / "skills").mkdir(parents=True)
    (it / "candidate" / "skills" / "__init__.py").write_text("def plan_for(task):\n    return None\n")
    (it / "candidates.json").write_text(json.dumps([dict(number=1, hypothesis="H1", mechanism="a side grasp",
                                                         fixed=["a"], broken=[])]))  # fmt: skip
    (it / "composer.json").write_text(json.dumps(dict(decision="adopt", adopted=1, mechanism="draft 1 as it stands")))
    res = dict(n=20, candidate_ok=17, incumbent_ok=incumbent_ok, b=17, c=0,
               per_task={"pick_Wolf_1": dict(n=10, b=9), "pick_Mug_2": dict(n=10, b=8)})  # fmt: skip
    rows = [dict(step="gate", iter=0, hash="h1", accepted=True, void=False, result=res),
            dict(step="gate", iter=0, hash="h2", accepted=True, void=False, sync={"from": "x"}, result=res)]  # fmt: skip
    (loop / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return loop


class DesignNotes(unittest.TestCase):
    def test_only_an_own_gate_over_an_incumbent_with_no_win_is_a_design_gate(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual([g["hash"] for g in KN.design_gates(design_loop(Path(d)))], ["h1"])
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(KN.design_gates(design_loop(Path(d), incumbent_ok=3)), [])

    def test_the_note_reads_the_package_the_gate_judged(self):
        # bug check 2026-12-10: only iter_NN/candidate/ was read -- no note for an adopted draft, the rejected merge
        # after a second shot
        def loop_of(root, dirs, gate_hash):
            loop = root / "outputs/scene_rsi_20261016/fam/loop"
            it = loop / "iter_00"
            for name, body in dirs.items():
                (it / name / "skills").mkdir(parents=True)
                (it / name / "skills" / "__init__.py").write_text(f"# {body}\n")
            (it / "candidates.json").write_text(json.dumps([
                dict(number="1", hash="h1", dir=str(Path("/moved/away/iter_00/candidate_1")), mechanism="m1"),
                dict(number="2", hash="h2", dir=str(it / "candidate_2"), mechanism="m2")]))  # fmt: skip
            res = dict(n=20, candidate_ok=9, incumbent_ok=0, b=9, c=0, per_task={})
            (loop / "ledger.jsonl").write_text(json.dumps(dict(step="gate", iter=0, hash=gate_hash, accepted=True,
                                                               result=res)) + "\n")  # fmt: skip
            return loop

        def package(loop, ctx):
            [g] = KN.design_gates(loop)
            return (ctx / "package" / "__init__.py").read_text().strip() if KN.design_context(g, loop, ctx) else None

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            adopted = loop_of(root / "adopt", {"candidate_1": "draft 1", "candidate_2": "draft 2"}, "h1")
            self.assertEqual(package(adopted, root / "c1"), "# draft 1")  # no candidate/: the Composer adopted draft 1
            shot = loop_of(root / "shot", {"candidate": "the merge", "candidate_1": "draft 1",
                                           "candidate_2": "draft 2"}, "h2")  # fmt: skip
            self.assertEqual(package(shot, root / "c2"), "# draft 2")  # the second shot's draft, not the rejected merge
            merged = loop_of(root / "merge", {"candidate": "the merge", "candidate_1": "draft 1"}, "hm")
            self.assertEqual(package(merged, root / "c3"), "# the merge")
            gone = loop_of(root / "gone", {"candidate": "the merge"}, "h2")  # draft 2 was gated and is not there
            self.assertIsNone(package(gone, root / "c4"))
            [g] = KN.design_gates(adopted)
            entry, why, _, _ = KN.design_entry(g, adopted, NAMES, root / "ctx", "in a room", "single", "fam", root,
                                               True, {})  # fmt: skip
            self.assertEqual(entry["kind"], "design", why)

    def test_a_family_judged_by_stages_gets_one_note_at_its_first_success(self):
        # bug check 2026-12-10: every accepted gate before the first goal success was a "first package"
        with tempfile.TemporaryDirectory() as d:
            loop = Path(d) / "outputs/scene_rsi_20261016/fam/loop"
            (loop / "iter_01" / "candidate" / "skills").mkdir(parents=True)
            stage = dict(wins=5, losses=0)
            gates = [(0, True, 0, 0), (1, True, 3, 0), (2, False, 4, 3), (3, True, 4, 3)]
            rows = [dict(step="gate", iter=n, hash=f"h{n}", accepted=acc,
                         result=dict(n=40, candidate_ok=ok, incumbent_ok=inc, b=5, c=0, stage=stage,
                                     per_task={"place_Wolf_1": dict(n=10, b=4)}))
                    for n, acc, ok, inc in gates]  # fmt: skip
            (loop / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual([(g["iter"], g["hash"]) for g in KN.design_gates(loop)], [(1, "h1")])
            self.assertEqual(KN.design_gates(loop, {0}), [])  # the one note's iteration is not among those asked for
            self.assertEqual(len(KN.design_gates(loop, {1, 2})), 1)
            self.assertTrue(KN.design_context(KN.design_gates(loop)[0], loop, Path(d) / "ctx"))
            results = (Path(d) / "ctx" / "results.md").read_text()
        self.assertIn("acceptance pool: 3 of 40 rounds succeed", results)
        self.assertIn("| task | rounds | rounds carried a stage further |", results)

    def test_a_stub_design_note_and_its_context(self):
        with tempfile.TemporaryDirectory() as d:
            loop = design_loop(Path(d))
            g = KN.design_gates(loop)[0]
            entry, why, cost, key = KN.design_entry(g, loop, NAMES, Path(d) / "ctx", "in a room", "single", "fam",
                                                    Path(d), True, {})  # fmt: skip
            ctx = Path(d) / "ctx" / "design_i00"
            self.assertTrue((ctx / "package" / "__init__.py").exists())
            self.assertIn("| pick_Wolf_1 | 10 | 9 |", (ctx / "results.md").read_text())
            self.assertIn("a side grasp", (ctx / "drafts.md").read_text())
        self.assertEqual(entry["kind"], "design")
        self.assertEqual(entry["id"], "fam/design_i00")
        self.assertEqual(entry["generality"], "design")
        self.assertEqual(entry["repair"]["stage"], [KN.DESIGN_STAGE])
        self.assertEqual(entry["evidence"]["acceptance"], dict(n=20, ok=17))
        self.assertTrue(key.startswith("design_"))
        self.assertEqual(KN.hits([entry], [dict(label="a", ok=0)]), [])  # no condition: never a hit

    def test_a_design_note_naming_an_object_or_code_is_checked(self):
        r = dict(chooses_by="the Wolf_1 width", stages=["grip"], calls=["grip"], checks="x", result="y")
        self.assertIn("names an object: Wolf_1", KN.design_problems(dict(summary="s", routes=[r]), NAMES))
        r = dict(r, chooses_by="call top_axis(obj)", stages=["fly"])
        probs = KN.design_problems(dict(summary="s", routes=[r]), NAMES)
        self.assertTrue(any("names code" in p for p in probs) and any("fly" in p for p in probs), probs)
        self.assertEqual(KN.design_problems(dict(summary="s", routes=[]), NAMES), ["no route"])


ENTRY = dict(id="fa/thin_grip", version=1, status="candidate", tag="single", generality="thin",
             condition=THIN_COND, signature=dict(reads_as="the jaw closes above the thin section"),
             repair=dict(works="in grip, change grip's height", does_not=[], stage=["grip"], calls=["grip"]),
             evidence=dict(by_object={}), source=dict(family="fa", iters=[1]))  # fmt: skip
DESIGN = dict(id="fa/design_i00", kind="design", version=1, status="candidate", tag="single", generality="design",
              condition={"all": []}, signature=dict(reads_as="side first"),
              repair=dict(works="side grasp first, top pinch for thin objects", does_not=[], stage=["package"],
                          calls=["reach", "grip"]),
              routes=[dict(chooses_by="width under 6 cm", stages=["pregrasp", "grip"], calls=["reach", "grip"],
                           checks="a reach check", result="8 of 9 objects")],
              evidence=dict(by_object={}, acceptance=dict(n=20, ok=17)), source=dict(family="fa", iters=[0]))  # fmt: skip
HROWS = [dict(label="pick_Wolf_1_s1", ok=0, **{"start.obj_min_width_m": 0.01}),
         dict(label="pick_Wolf_1_s2", ok=0, **{"start.obj_min_width_m": 0.015}),
         dict(label="pick_Mug_2_s3", ok=1, **{"start.obj_min_width_m": 0.012})]  # fmt: skip


def port_row(verdict, fp=None, family="fb", accepted=None):
    return dict(entry=ENTRY["id"], run="r", family=family, iter=2, hypothesis=None, kind="port",
                fingerprint=fp or KN.fingerprint(ENTRY), verdict=verdict, fixed=2, broken=0, accepted=accepted,
                outcome=KN.PORT_OUTCOME[verdict])  # fmt: skip


class Standing(unittest.TestCase):
    def test_a_transfer_is_one_helped_and_no_use(self):
        st = KN.entry_stats([port_row("transfers", accepted="draft"), port_row("not_transferable"),
                             port_row("port_failed")])  # fmt: skip
        self.assertEqual(st[ENTRY["id"]], dict(uses=0, helped=1, failed=0, unclear=0, accepted=1, ports=3, transfers=1))
        self.assertEqual(KN.status_of(st[ENTRY["id"]]), "tested")
        self.assertIn("transferred in 1 transfer test", KN._uses_text(st[ENTRY["id"]]))

    def test_not_transferable_is_the_reading_familys_only_and_only_for_this_text(self):
        usage = [port_row("not_transferable")]
        self.assertEqual(KN.last_ports(usage, "fb", [ENTRY])[ENTRY["id"]]["verdict"], "not_transferable")
        self.assertEqual(KN.last_ports(usage, "fc", [ENTRY]), {})
        self.assertEqual(KN.last_ports([port_row("not_transferable", fp="old")], "fb", [ENTRY]), {})
        md_fb = KN.render_library([ENTRY], KN.hits([ENTRY], HROWS), usage=usage, reader="fb")
        md_fc = KN.render_library([ENTRY], KN.hits([ENTRY], HROWS), usage=usage, reader="fc")
        self.assertIn("- fa/thin_grip (not_transferable):", md_fb)
        self.assertIn("did not transfer (fixed 2, broken 0)", md_fb)
        self.assertIn("### fa/thin_grip", md_fc)

    def test_a_design_note_is_never_resolved(self):
        self.assertEqual(KN.reader_status(DESIGN, dict(rounds=[["a", True]], failed=0), None), "candidate")

    def test_the_fingerprint_follows_the_text(self):
        other = dict(ENTRY, repair=dict(ENTRY["repair"], works="in grip, change grip's force"))
        self.assertNotEqual(KN.fingerprint(ENTRY), KN.fingerprint(other))
        self.assertEqual(KN.fingerprint(ENTRY), KN.fingerprint(dict(ENTRY, status="tested", version=2)))


class Rendering(unittest.TestCase):
    def test_design_first_thin_marked_stages_shown_port_line(self):
        normal = dict(ENTRY, id="fa/normal", generality="multi_object")
        own = dict(ENTRY, id="fa/own", generality="multi_object",
                   condition=dict(THIN_COND, own_only=["failure_class == slip"], own_only_why="slips only here"))  # fmt: skip
        usage = [port_row("transfers")]
        ents = [ENTRY, normal, DESIGN, own]
        md = KN.render_library(ents, KN.hits(ents, HROWS), usage=usage, reader="fb")
        self.assertLess(md.index("### fa/design_i00"), md.index("### fa/normal"))
        plain = KN.render_library(ents, KN.hits(ents, HROWS))  # no port: both candidates, thin after the other
        self.assertLess(plain.index("### fa/normal"), plain.index("### fa/thin_grip"))
        self.assertLess(md.index("### fa/thin_grip"), md.index("### fa/normal"))  # its transfer made it tested
        self.assertIn("(thin: 1 flipped round, v1", md)
        self.assertIn("(stage grip; calls grip)", md)
        self.assertIn("Route 1: chosen by width under 6 cm; stages pregrasp, grip", md)
        self.assertIn("succeeded on 17 of 20 acceptance rounds", md)
        self.assertIn("only fa's rounds have: failure_class == slip; why: slips only here", md)
        self.assertIn("Tried in this family (iteration 2): transfers (fixed 2, broken 0)", md)

    def test_an_older_entry_shows_its_where(self):
        old = dict(ENTRY, generality="multi_object", repair=dict(works="filter stances", where="stance choice"))
        self.assertIn("filter stances (where: stance choice)", KN.render_library([old], []))


def port_loop(root: Path, accepted: bool) -> Path:
    loop = root / "loop"
    it = loop / "iter_02"
    it.mkdir(parents=True)
    (it / "candidates.json").write_text(json.dumps([dict(number=1, hypothesis="H1", hash="d1"),
                                                    dict(number=4, hypothesis=None, port_of=ENTRY["id"], hash="p1")]))  # fmt: skip
    rows = [dict(step="port", iter=2, entry=ENTRY["id"], fingerprint="f", verdict="transfers", fixed=["a", "b"],
                 broken=[], labels=["a", "b", "c"]),
            dict(step="compose", iter=2, decision="adopt", adopted=4),
            dict(step="gate", iter=2, hash="zz", accepted=accepted, b=3, c=0)]  # fmt: skip
    (loop / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return loop


class PortRows(unittest.TestCase):
    def test_a_port_row_with_its_drafts_gate_credit(self):
        with tempfile.TemporaryDirectory() as d:
            rows = KN.usage_rows(port_loop(Path(d), True), "fb", "run1")
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(
            (r["kind"], r["verdict"], r["fixed"], r["broken"], r["accepted"]), ("port", "transfers", 2, 0, "draft")
        )
        self.assertIsNone(r["hypothesis"])
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(KN.usage_rows(port_loop(Path(d), False), "fb", "run1")[0]["accepted"])

    def test_usage_with_port_rows_sorts_and_recounts(self):
        with tempfile.TemporaryDirectory() as d:
            lib = Path(d) / "lib"
            cite = dict(entry=ENTRY["id"], run="run1", family="fb", iter=2, hypothesis="H1", outcome="unclear")
            KN.update_usage(lib, "run1", "fb", [cite, port_row("transfers")])
            self.assertEqual(len(KN.jl(lib / KN.USAGE)), 2)
            KN.index(lib)  # no entry: an empty table, no error


class PortStep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.saved = (LP.REPO, LP.STATE, LP.FAMILY)
        LP.REPO, LP.STATE, LP.FAMILY = self.root, self.root / "state", "fb"
        self.lib = self.root / "scripts" / "rsi" / "knowledge"
        self.it = self.root / "state" / "iter_02"
        self.it.mkdir(parents=True)

    def tearDown(self):
        LP.REPO, LP.STATE, LP.FAMILY = self.saved
        self.tmp.cleanup()

    def hits(self, ents):
        (self.it / "knowledge_hits.json").write_text(json.dumps(KN.hits(ents, HROWS)))

    def test_the_other_familys_entry_with_two_failed_rounds_is_picked(self):
        own = dict(ENTRY, id="fb/own", source=dict(family="fb"))
        KN.save_entries(self.lib, [ENTRY, DESIGN, own])
        self.hits([ENTRY, DESIGN, own])
        e, h = LP.port_pick(self.it, dict(hypotheses=[]))
        self.assertEqual((e["id"], h["failed"]), (ENTRY["id"], 2))

    def test_with_three_families_the_entry_with_the_most_failed_rounds_wins_whichever_family_wrote_it(self):
        narrow = dict(ENTRY, id="fc/narrow", source=dict(family="fc"),
                      condition={"all": [{"feature": "start.obj_min_width_m", "op": "<=", "value": 0.011}]})  # fmt: skip
        wide = dict(ENTRY, id="fc/wide", source=dict(family="fc"))
        own = dict(ENTRY, id="fb/own", source=dict(family="fb"))
        KN.save_entries(self.lib, [ENTRY, narrow, wide, own])
        self.hits([ENTRY, narrow, wide, own])
        e, h = LP.port_pick(self.it, dict(hypotheses=[]))
        self.assertEqual((e["id"], h["failed"]), ("fa/thin_grip", 2))  # fa's and fc's wide both hold on 2: the lower id
        e, _ = LP.port_pick(self.it, dict(hypotheses=[dict(id="H1", knowledge_refs=["fa/thin_grip"])]))
        self.assertEqual(e["id"], "fc/wide")  # fa's is cited: the next family's

    def test_not_picked_when_cited_tried_doubtful_or_short_of_k(self):
        KN.save_entries(self.lib, [ENTRY])
        self.hits([ENTRY])
        self.assertIsNone(LP.port_pick(self.it, dict(hypotheses=[dict(id="H1", knowledge_refs=[ENTRY["id"]])])))
        LP.ledger(
            dict(step="port", iter=1, entry=ENTRY["id"], fingerprint=KN.fingerprint(ENTRY), verdict="port_failed")
        )
        self.assertIsNone(LP.port_pick(self.it, dict(hypotheses=[])))
        (LP.STATE / "ledger.jsonl").unlink()
        self.assertIsNotNone(LP.port_pick(self.it, dict(hypotheses=[])))
        bad = [
            dict(entry=ENTRY["id"], run="r", family="fb", iter=i, hypothesis=f"H{i}", outcome="failed") for i in (0, 1)
        ]
        KN.update_usage(self.lib, "r", "fb", bad)
        self.assertIsNone(LP.port_pick(self.it, dict(hypotheses=[])))  # doubtful
        (self.lib / KN.USAGE).unlink()
        narrow = dict(ENTRY, condition={"all": [{"feature": "start.obj_min_width_m", "op": "<=", "value": 0.011}]})
        KN.save_entries(self.lib, [narrow])
        self.hits([narrow])  # holds on one failed round only
        self.assertIsNone(LP.port_pick(self.it, dict(hypotheses=[])))

    def test_the_verdict_counts_stages_as_the_gate_does(self):
        base, rounds = self.root / "base", self.root / "rounds"
        base.mkdir()
        rounds.mkdir()
        for lab, a, b in (("a", False, True), ("b", False, True), ("c", True, False), ("d", True, True)):
            (base / f"{lab}.json").write_text(json.dumps(dict(ok=a)))
            (rounds / f"{lab}.json").write_text(json.dumps(dict(ok=b)))
        self.assertEqual(LP.port_verdict(base, rounds), ("transfers", ["a", "b"], ["c"]))
        (rounds / "a.json").write_text(json.dumps(dict(ok=False)))
        self.assertEqual(LP.port_verdict(base, rounds)[0], "not_transferable")  # 1 fixed, 1 broken
        empty = self.root / "empty"
        empty.mkdir()
        self.assertEqual(LP.port_verdict(base, empty), ("port_failed", [], []))

    def test_a_transferring_port_joins_the_drafts_only_from_the_incumbent(self):
        cand = self.it / "candidate_port"
        (cand / "skills").mkdir(parents=True)
        (cand / "candidate.json").write_text('{"set": {}}')
        LP.jdump(self.it / "port.json", dict(entry=ENTRY["id"], verdict="transfers", dir=str(cand), hash="p1",
                                             mechanism="m", patch="x"))  # fmt: skip
        saved = LP.LOOP
        LP.LOOP = self.root / "loop"
        try:
            cands, jobs = [], []
            LP.port_draft(2, self.it, None, 4, cands, jobs, {})
            self.assertEqual([(c["number"], c["port_of"], c["hypothesis"]) for c in cands], [(4, ENTRY["id"], None)])
            self.assertEqual(len(jobs), 1)
            cands, jobs = [], []
            LP.port_draft(2, self.it, dict(hash="pool1"), 4, cands, jobs, {})
            self.assertEqual(cands, [])
            rows = [json.loads(x) for x in (LP.STATE / "ledger.jsonl").read_text().splitlines()]
            self.assertIn("pool1", rows[-1]["skipped"])
        finally:
            LP.LOOP = saved

    def test_the_manager_reads_a_brief(self):
        b = LP.port_brief(dict(entry="fa/x", source="fa", verdict="transfers", why="fixed 2", labels=["a", "b"],
                               fixed=["a", "b"], broken=[], mechanism="m", session="s", cost_usd=1.0))  # fmt: skip
        self.assertEqual(b["rounds"], 2)
        self.assertIn("one more draft", b["note"])
        self.assertNotIn("session", b)


if __name__ == "__main__":
    unittest.main()
