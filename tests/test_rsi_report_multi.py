"""The two report pages over a run of three or more families (user 2026-12-09, TODO 62.8): run_report.py pairs every
sandbox with its family and sets each object's grasp against its place; knowledge_report.py tells which family read
which family's entries. From synthetic run records; a two-family run keeps its page."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("knowledge_report",
                                               REPO / "scripts" / "rsi" / "report" / "knowledge_report.py")  # fmt: skip
KR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(KR)
RR = KR.RR

T0 = datetime(2026, 12, 9, tzinfo=timezone.utc)
# family: (sandbox, tag, task, {task: (object key in the scene, its catalog name)}, {task: the final version's rounds})
FAMILIES = {
    "fa": ("a", "single", "grasp", {"pick_o1": ("o1", "Red_Mug"), "pick_o2": ("o2", "Thin_Pen")},
           {"pick_o1": [(True, None)] * 2, "pick_o2": [(True, None), (False, None)]}),
    "fb": ("b", "bimanual", "grasp", {"lift_o3": ("o3", "Big_Bin"), "lift_carton": ("carton", "Carton")},
           {"lift_o3": [(True, None), (False, None)], "lift_carton": [(True, None)] * 2}),
    "fc": ("c", "single", "place", {"place_o1": ("o1", "Red_Mug")}, {"place_o1": [(True, 4), (False, 1)]}),
    "fd": ("d", "bimanual", "place", {"place_o3": ("o3", "Big_Bin")}, {"place_o3": [(False, 3), (False, 0)]}),
}  # fmt: skip


def at(minute: float) -> str:
    return (T0 + timedelta(minutes=minute)).strftime("%Y-%m-%dT%H:%M:%SZ")


def write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def write_jl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def rounds(d: Path, per: dict) -> None:
    """{task: [(ok, stage or None)]} as round files; a place family's rounds carry the stage."""
    for task, rs in per.items():
        for i, (ok, stage) in enumerate(rs):
            rec = dict(task=task, ok=ok)
            if stage is not None:
                rec.update(stage=stage, stage_name=("none", "picked", "over_opening", "in_container", "goal")[stage])
            write(d / f"{task}_s{i}.json", rec)


def entry(family: str, tag: str, task: str) -> dict:
    return dict(id=f"{family}/e", tag=tag, task=task, generality="multi_object", version=1, status="candidate",
                condition={"all": []}, signature=dict(reads_as=f"What {family} saw."),
                repair=dict(works="Do it lower.", stage=["grip"], calls=["grip"]), evidence=dict(by_object={"o": {}}),
                source=dict(family=family, gate=dict(accepted=True, via="draft")))  # fmt: skip


def cite(eid: str, family: str, hyp: str, accepted, outcome: str) -> dict:
    return dict(entry=eid, run="x", family=family, iter=0, hypothesis=hyp, status="verified", picked=True,
                accepted=accepted, outcome=outcome)  # fmt: skip


def make_run(run: Path, names: list[str]) -> None:
    """One iteration of each family in `names`, each with one accepted gate; the library has one entry per family."""
    events = []
    for k, name in enumerate(names):
        _, tag, task, objects, final = FAMILIES[name]
        sb = run / "abcdefgh"[k]
        write(sb / "scripts" / "rsi" / "families" / f"{name}.json",
              dict(scene="scene", tasks_file=f"scripts/rsi/families/{name}_tasks.jsonl", tasks=list(objects),
                   knowledge_task=task))  # fmt: skip
        write_jl(sb / "scripts" / "rsi" / "families" / f"{name}_tasks.jsonl",
                 [dict(id=t, goal=[f"held({o})"]) for t, (o, _) in objects.items()])  # fmt: skip
        write(sb / "scene" / "scene_meta.json",
              dict(objects={o: dict(free=True, gso=dict(name=n)) for o, n in objects.values()}))  # fmt: skip
        loop, hidden = sb / RR.OUT_REL / name / "loop", sb / RR.HIDDEN_REL / name
        ledger = [dict(t=at(10 * k + 8), step="gate", iter=0, hash=f"h{name}", accepted=True, reason="accepted",
                       result=dict(incumbent_ok=0, candidate_ok=1, n=2))]  # fmt: skip
        if name == "fc":  # fc's transfer test of fb's entry
            ledger.insert(0, dict(t=at(10 * k + 3), step="port", iter=0, entry="fb/e", fingerprint="f",
                                  verdict="not_transferable", labels=["s1", "s2"], failed_rounds=2, fixed=[], broken=[],
                                  why="fixed 0, broken 0", cost_usd=1.0))  # fmt: skip
        write_jl(loop / "ledger.jsonl", ledger)
        write_jl(hidden / "gate" / "ledger.jsonl",
                 [dict(call=1, hash=f"h{name}", accepted=True, reason="accepted", started=at(10 * k + 5))])  # fmt: skip
        rounds(hidden / "gate" / "incumbent_seed_rounds", {t: [(False, None if task == "grasp" else 0)] for t in final})
        rounds(hidden / "gate" / f"01_h{name}" / "candidate", final)
        events += [dict(t=at(10 * k + 1), iter=1, family=name, step="loop", stop=None),
                   dict(t=at(10 * k + 9), iter=1, family=name, step="build", entries=1, cost_usd=0.0)]  # fmt: skip
    events.append(dict(t=at(60), iter=2, step="end", why="1 iterations done"))
    write(run / "alternate.json",
          dict(families=names, tags=[FAMILIES[n][1] for n in names], tasks=[FAMILIES[n][2] for n in names], ref="abc",
               seed="scripts/rsi/seeds/atomic", sync=False, stopped={}, events=events))  # fmt: skip
    lib = run / "knowledge"
    write_jl(lib / "knowledge.jsonl", [entry(n, FAMILIES[n][1], FAMILIES[n][2]) for n in names])
    uses = [cite("fa/e", "fc", "H1", "merged", "helped"), cite("fc/e", "fd", "H1", None, "unclear"),
            cite("fc/e", "fc", "H2", "draft", "helped")]  # fmt: skip
    write_jl(lib / "usage.jsonl", [u for u in uses if u["family"] in names and u["entry"].split("/")[0] in names])


class FourFamilies(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        make_run(self.run, ["fa", "fb", "fc", "fd"])
        with mock.patch.object(RR, "PROJECTS", Path(self.tmp.name) / "projects"):
            self.data = RR.collect(self.run, None)
            self.kdata = KR.collect(self.run)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_run_report_reads_four_sandboxes(self):
        self.assertEqual(self.data["mode"], "alternating, 4 families (mode 6)")
        self.assertEqual([r["sandbox"].name for r in self.data["families"]], ["a", "b", "c", "d"])
        self.assertEqual([len(r["its"]) for r in self.data["families"]], [1, 1, 1, 1])
        page = RR.render(self.data)
        self.assertIn("The families' turns run one after the other", page)
        self.assertNotIn("The halves of mode 3", page)

    def test_grasp_and_place_per_object_by_hand_type(self):
        single, bimanual = self.data["grasp_place"]
        self.assertEqual((single["tag"], single["grasp"], single["place"]), ("single", "fa", "fc"))
        self.assertEqual((bimanual["tag"], bimanual["grasp"], bimanual["place"]), ("bimanual", "fb", "fd"))
        rows = {r["key"]: r for r in single["rows"]}
        self.assertEqual(list(rows), ["o1", "o2"])
        self.assertEqual((rows["o1"]["grasp"], rows["o1"]["place"], rows["o1"]["stages"]),
                         ([2, 2], [1, 2], [0, 1, 0, 0, 1]))  # fmt: skip
        self.assertEqual(rows["o1"]["object"], "Red Mug")
        self.assertEqual((rows["o2"]["grasp"], rows["o2"]["place"], rows["o2"]["stages"]), ([1, 2], None, None))
        two = {r["key"]: r for r in bimanual["rows"]}
        self.assertIsNone(two["carton"]["place"])  # the carton itself is never put in
        self.assertEqual((two["o3"]["place"], two["o3"]["stages"]), ([0, 2], [1, 0, 0, 1, 0]))
        page = RR.render(self.data)
        self.assertIn("Table 5: grasp and place per object", page)
        table = RR.grasp_place_table(self.data["grasp_place"])
        self.assertIn("<code>o2</code>", table)
        self.assertIn("&mdash;", table)  # o2 has no place task

    def test_the_stage_tally_counts_only_rounds_with_a_stage(self):
        hidden = self.run / "c" / RR.HIDDEN_REL / "fc" / "gate" / "01_hfc" / "candidate"
        self.assertEqual(RR.stage_tally(hidden), {"place_o1": [0, 1, 0, 0, 1]})
        grasp = self.run / "a" / RR.HIDDEN_REL / "fa" / "gate" / "01_hfa" / "candidate"
        self.assertEqual(RR.stage_tally(grasp), {})
        self.assertEqual([RR.object_key(t) for t in ("pick_gso_0154", "lift_carton", "place_gso_0154", "other")],
                         ["gso_0154", "carton", "gso_0154", "other"])  # fmt: skip

    def test_only_the_asked_families_are_reported(self):
        with mock.patch.object(RR, "PROJECTS", Path(self.tmp.name) / "projects"):
            data = RR.collect(self.run, ["fc"])
        self.assertEqual([(r["family"], r["sandbox"].name) for r in data["families"]], [("fc", "c")])
        [single] = data["grasp_place"]
        self.assertEqual((single["grasp"], single["place"]), (None, "fc"))

    def test_knowledge_flow_between_the_families(self):
        f = self.kdata["flow"]
        self.assertEqual(f[("fc", "fa")], dict(cites=1, accepted=1, ports=0, transfers=0))
        self.assertEqual(f[("fd", "fc")], dict(cites=1, accepted=0, ports=0, transfers=0))
        self.assertEqual(f[("fc", "fb")], dict(cites=0, accepted=0, ports=1, transfers=0))
        self.assertEqual(f[("fc", "fc")]["cites"], 1)
        self.assertNotIn(("fa", "fb"), f)
        self.assertEqual(self.kdata["side"], dict(fa="a", fb="b", fc="c", fd="d"))
        page = KR.render(self.kdata)
        self.assertIn("Table 7: knowledge flow between the families", page)
        self.assertIn("Table 1: the families per iteration", page)
        self.assertIn("sandbox <code>d/</code>", page)
        self.assertIn("alternating, 4 families (mode 6), one turn of each family per iteration", page)
        self.assertNotIn("the other family", page)
        table = KR.flow_table(self.kdata)
        self.assertIn("1 cited, 1 shipped", table)
        self.assertIn("1 ported, 0 transfer", table)

    def test_the_summary_counts_every_pair_of_families(self):
        s = "\n".join(KR.summary(self.kdata))
        self.assertIn("4 entries (1 from <code>fa</code>, 1 from <code>fb</code>, 1 from <code>fc</code>, 1 from "
                      "<code>fd</code>); 3 citations, 2 of them by another family", s)  # fmt: skip
        self.assertIn("<code>fa</code> &rarr; <code>fc</code>:</b> 1 citation(s)", s)
        self.assertIn("<code>fc</code> &rarr; <code>fd</code>:</b> 1 citation(s)", s)
        self.assertIn("<b>Transfer tests:</b> 1; transfers 0, not transferable 1", s)

    def test_three_or_more_families_are_stacked_not_side_by_side(self):
        """The design, section 6: the tables that draw two families side by side give each family its own block."""
        t4 = RR.family_table(self.data)
        self.assertEqual(t4.count("<table>"), 5)  # one per family, then all families together
        self.assertIn("<h3><code>fd</code></h3>", t4)
        self.assertIn("<h3>All families</h3>", t4)
        self.assertNotIn('colspan="3"', t4)
        t1 = KR.results_table(self.kdata)
        self.assertEqual(t1.count("<table>"), 4)
        self.assertIn("<h3><code>fc</code></h3>", t1)
        self.assertIn('<span class="tag accepted">accepted</span> <code>01_hfc</code>', t1)
        self.assertIn("1/2 (50.0 %)", t1)  # fc's final incumbent on its acceptance pool

    def test_both_pages_are_written(self):
        with mock.patch.object(RR, "PROJECTS", Path(self.tmp.name) / "projects"), mock.patch("builtins.print"):
            self.assertEqual(RR.main([str(self.run)]), 0)
            self.assertEqual(KR.main([str(self.run)]), 0)
        self.assertIn("Table 5", (self.run / "rsi_report.html").read_text())
        self.assertIn("Table 7", (self.run / KR.OUT_NAME).read_text())


class TwoFamilies(unittest.TestCase):
    def collect(self, names):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(RR, "PROJECTS", Path(d) / "projects"):
            make_run(Path(d) / "run", names)
            return RR.collect(Path(d) / "run", None), KR.collect(Path(d) / "run")

    def test_a_run_without_a_place_family_has_no_such_table(self):
        data, _ = self.collect(["fa", "fb"])
        self.assertEqual(data["grasp_place"], [])
        self.assertEqual(data["mode"], "alternating (mode 3), code sync off")
        page = RR.render(data)
        self.assertNotIn("Table 5", page)
        self.assertIn("The halves of mode 3 run one after the other", page)

    def test_two_families_keep_their_knowledge_page(self):
        _, kdata = self.collect(["fa", "fb"])
        page = KR.render(kdata)
        self.assertNotIn("Table 7", page)
        self.assertIn("Table 1: both families per iteration", page)
        self.assertEqual(KR.results_table(kdata).count("<table>"), 1)  # side by side, as before
        self.assertEqual(RR.family_table(kdata["report"]).count("<table>"), 1)
        self.assertIn("alternating (mode 3), one half of each family per iteration", page)
        self.assertIn("By the other family", page)

    def test_a_grasp_and_a_place_family_of_one_hand_type_get_the_table(self):
        data, kdata = self.collect(["fa", "fc"])
        [single] = data["grasp_place"]
        self.assertEqual((single["grasp"], single["place"]), ("fa", "fc"))
        self.assertIn("Table 5: grasp and place per object", RR.render(data))
        self.assertEqual(kdata["flow"][("fc", "fa")]["cites"], 1)
        self.assertNotIn("Table 7", KR.render(kdata))


if __name__ == "__main__":
    unittest.main()
