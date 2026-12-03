"""TODO 58 (user 2026-12-02, mode 5): a joint family names two families in `parts`; one skills package learns every
part's tasks, each task on its part's scene. Loading, drawing (the parts' own pools), the diagnostic redraw's per-part
seeds, the batch's part-by-part queues, the worker's world per scene, the sandbox's seed hiding and scene links, and
the readers of a family's scene (records, graspability, the loop's prompt and name rule)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "scripts" / "rsi"
sys.path[:0] = [str(HERE), str(REPO / "src")]

import batch as B  # noqa: E402
import family as F  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


DP = _load("joint_diag_pool", HERE / "diag_pool.py")
SB = _load("joint_sandbox", HERE / "sandbox.py")
RC = _load("joint_records", HERE / "records.py")
GR = _load("joint_graspability", HERE / "graspability.py")


def write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1))


def tree(root: Path, hidden: dict | None = None) -> Path:
    """Two one-scene families (`pa`: pick_a1, pick_a2, pick_a3 on scene A; `pb`: lift_b1 on scene B) and the joint
    family `j` of both, under root/scripts/rsi/families, with their scenes and tasks files."""
    fams = root / "scripts" / "rsi" / "families"
    for name, scene, tasks, seeds, extra in (
        ("pa", "scenes/A", ["pick_a1", "pick_a2", "pick_a3"], (100, 200, 300), {}),
        ("pb", "scenes/B", ["lift_b1"], (500, 600, 700), {"hold_s": 2.0, "judge_s": 5.0}),
    ):
        objs = {t.split("_", 1)[1]: dict(free=True) for t in tasks}
        write(root / scene / "scene_meta.json", dict(objects=objs, surfaces={f"top_{name}": dict(top=0.37)}))
        (fams / f"{name}_tasks.jsonl").parent.mkdir(parents=True, exist_ok=True)
        (fams / f"{name}_tasks.jsonl").write_text(
            "".join(json.dumps(dict(id=t, goal=[f"held({t.split('_', 1)[1]})"])) + "\n" for t in tasks)
        )
        pools = {k: dict(seed=s, n=len(tasks) * m) for k, s, m in zip(("diag", "accept", "sealed"), seeds, (3, 10, 10))}
        write(fams / f"{name}.json", dict(name=name, scene=scene, tasks_file=f"scripts/rsi/families/{name}_tasks.jsonl",
                                          tasks=tasks, pools=pools, **extra))  # fmt: skip
    write(fams / "j.json", dict(name="j", parts=["pa", "pb"], plan="scripts/rsi/plans/j.md",
                                sandbox=dict(seed="scripts/rsi/seeds/atomic", keep=[], scene_exclude=["lint.json"])))  # fmt: skip
    if hidden is not None:
        write(root / "outputs" / "scene_rsi_20261016_hidden" / "j" / "seeds.json", hidden)
    return root


class Load(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = tree(Path(self.tmp.name))
        self.patch = mock.patch.multiple(F, HERE=self.root / "scripts" / "rsi", REPO=self.root)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_tasks_in_part_order_and_each_task_on_its_parts_scene(self):
        j = F.load("j")
        self.assertEqual(j["tasks"], ["pick_a1", "pick_a2", "pick_a3", "lift_b1"])
        self.assertEqual(j["part_of"], {"pick_a1": "pa", "pick_a2": "pa", "pick_a3": "pa", "lift_b1": "pb"})
        self.assertEqual(F.owner(j, "lift_b1")["scene_dir"], self.root / "scenes" / "B")
        self.assertEqual(F.owner(j, "pick_a2")["scene_dir"], self.root / "scenes" / "A")
        self.assertEqual([p["name"] for p in F.parts(j)], ["pa", "pb"])
        self.assertEqual(F.task(j, "lift_b1").objects, ("b1",))
        self.assertNotIn("scene_dir", j)  # a reader of one family-wide scene fails instead of using the wrong one
        self.assertNotIn("meta", j)

    def test_pools_add_up_and_keep_each_parts_seed(self):
        j = F.load("j")
        self.assertEqual(j["pools"]["diag"], dict(n=12, seed=dict(pa=100, pb=500)))
        self.assertEqual(j["pools"]["accept"], dict(n=40, seed=dict(pa=200, pb=600)))
        self.assertEqual(F.seed_plus(j, "accept", 7), dict(pa=207, pb=607))

    def test_one_scene_families_are_unchanged(self):
        pa = F.load("pa")
        self.assertIs(F.owner(pa, "pick_a1"), pa)
        self.assertEqual(F.parts(pa), [pa])
        self.assertEqual(F.seed_plus(pa, "accept", 7), 207)
        self.assertEqual(F.timing(pa, "pick_a1"), {})

    def test_timing_comes_from_the_tasks_part(self):
        j = F.load("j")
        self.assertEqual(F.timing(j, "lift_b1"), {"hold_s": 2.0, "judge_s": 5.0})
        self.assertEqual(F.timing(j, "pick_a1"), {})

    def test_hidden_part_seeds_fill_the_blanks(self):
        fams = self.root / "scripts" / "rsi" / "families"
        for name in ("pa", "pb"):
            f = json.loads((fams / f"{name}.json").read_text())
            f["pools"]["accept"]["seed"] = f["pools"]["sealed"]["seed"] = None
            write(fams / f"{name}.json", f)
        self.assertEqual(F.load("j")["pools"]["accept"]["seed"], dict(pa=None, pb=None))
        write(self.root / "outputs" / "scene_rsi_20261016_hidden" / "j" / "seeds.json",
              dict(pa=dict(accept=200, sealed=300), pb=dict(accept=600, sealed=700)))  # fmt: skip
        j = F.load("j")
        self.assertEqual(j["pools"]["accept"]["seed"], dict(pa=200, pb=600))
        self.assertEqual(j["pools"]["sealed"]["seed"], dict(pa=300, pb=700))

    def test_a_task_in_two_parts_is_refused(self):
        fams = self.root / "scripts" / "rsi" / "families"
        pc = dict(json.loads((fams / "pa.json").read_text()), name="pc", tasks=["pick_a1"])
        write(fams / "pc.json", pc)
        write(fams / "j2.json", dict(name="j2", parts=["pa", "pc"]))
        with self.assertRaises(SystemExit):
            F.load("j2")


class Draw(unittest.TestCase):
    """draw_joint hands each part its own draw; recorded with a stub `draw`."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = tree(Path(self.tmp.name))
        with mock.patch.multiple(F, HERE=self.root / "scripts" / "rsi", REPO=self.root):
            self.j = F.load("j")
        self.calls = []

        def fake(pf, pool, out, seed=None, n=None, tasks=None, start_i=0):
            self.calls.append(dict(part=pf["name"], seed=seed, n=n, tasks=tasks, start_i=start_i))
            k = int(pf["pools"][pool]["n"] if n is None else n)
            s0 = int(pf["pools"][pool]["seed"] if seed is None else seed)
            return dict(written=k, unavailable={}, skipped=[(tasks[0], s0, "x")], next_seed=s0 + k + 1)

        self.patch = mock.patch.object(F, "draw", fake)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_without_n_every_part_draws_its_own_pool(self):
        out = Path(self.tmp.name) / "pool"
        res = F.draw_joint(self.j, "diag", out)
        self.assertEqual(self.calls, [
            dict(part="pa", seed=100, n=None, tasks=["pick_a1", "pick_a2", "pick_a3"], start_i=0),
            dict(part="pb", seed=500, n=None, tasks=["lift_b1"], start_i=0),
        ])  # fmt: skip
        self.assertEqual(res["written"], 12)
        self.assertEqual(res["next_seed"], dict(pa=110, pb=504))
        self.assertEqual(json.loads((out / "_pool.json").read_text())["next_seed"], dict(pa=110, pb=504))

    def test_a_moved_pool_seed_moves_every_parts_draw(self):
        """loop.redraw_accept moves `pools.accept.seed` by REDRAW_SEED; a joint family's parts follow it."""
        self.j["pools"]["accept"] = dict(self.j["pools"]["accept"], seed=F.seed_plus(self.j, "accept", 5000))
        F.draw_joint(self.j, "accept", Path(self.tmp.name) / "p", tasks=["pick_a2", "lift_b1"])
        self.assertEqual([(c["part"], c["seed"], c["tasks"]) for c in self.calls],
                         [("pa", 5200, ["pick_a2"]), ("pb", 5600, ["lift_b1"])])  # fmt: skip

    def test_with_n_the_parts_split_it_as_one_rotation(self):
        # rotation from start 2 over [a1, a2, a3, b1]: a3, b1, a1, a2, a3, b1 -> pa 4, pb 2; before it: a1, a2 -> pa 2
        F.draw_joint(self.j, "diag", Path(self.tmp.name) / "p", seed=dict(pa=150, pb=550), n=6,
                     tasks=["pick_a1", "pick_a2", "pick_a3", "lift_b1"], start_i=2)  # fmt: skip
        self.assertEqual(self.calls, [
            dict(part="pa", seed=150, n=4, tasks=["pick_a1", "pick_a2", "pick_a3"], start_i=2),
            dict(part="pb", seed=550, n=2, tasks=["lift_b1"], start_i=0),
        ])  # fmt: skip

    def test_a_part_without_live_tasks_or_share_draws_nothing(self):
        F.draw_joint(self.j, "diag", Path(self.tmp.name) / "p", n=2, tasks=["pick_a1", "pick_a2"])
        self.assertEqual([c["part"] for c in self.calls], ["pa"])
        self.calls.clear()
        F.draw_joint(self.j, "diag", Path(self.tmp.name) / "q", n=1, tasks=["pick_a1", "lift_b1"])
        self.assertEqual([c["part"] for c in self.calls], ["pa"])  # one start: the rotation's first task only


class Redraw(unittest.TestCase):
    """diag_pool on a joint family: each part's seed continues in that part's range."""

    def test_next_seed_per_part(self):
        with tempfile.TemporaryDirectory() as d:
            pool = Path(d) / "pool_diag"
            for x in ("pick_a1_s100", "pick_a2_s104", "lift_b1_s500"):
                write(pool / f"{x}.json", dict(task=x.rsplit("_s", 1)[0], start={}))
            write(pool / "_pool.json", dict(skipped=[["lift_b1", 503, "no spot"], ["pick_a1", 101, "x"]],
                                            next_seed=dict(pa=105, pb=504)))  # fmt: skip
            self.assertEqual(DP.next_seed(pool, {"pick_a1", "pick_a2"}, "pa"), 105)
            self.assertEqual(DP.next_seed(pool, {"lift_b1"}, "pb"), 504)
            DP.record(pool, dict(seed_to=dict(pa=120, pb=509)))
            self.assertEqual(DP.next_seed(pool, {"lift_b1"}, "pb"), 510)
            self.assertEqual(json.loads((pool / "_pool.json").read_text())["next_seed"], dict(pa=121, pb=510))

    def test_refresh_passes_one_seed_per_part(self):
        fam = dict(name="j", tasks=["pick_a1", "lift_b1"], part_of=dict(pick_a1="pa", lift_b1="pb"))
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            pool, inc = d / "pool_diag", d / "diag" / "incumbent"
            for x in ("pick_a1_s100", "pick_a1_s101", "lift_b1_s500", "lift_b1_s501"):
                write(pool / f"{x}.json", dict(task=x.rsplit("_s", 1)[0], start={}))
                write(inc / f"{x}.json", dict(label=x, ok=True))
            write(pool / "_pool.json", dict(next_seed=dict(pa=102, pb=502)))
            seeds = []

            def draw(fam, pool_name, out, seed=None, n=None, tasks=None, start_i=0):
                seeds.append(dict(seed))
                out.mkdir(parents=True, exist_ok=True)
                return dict(written=0, next_seed={})

            row = DP.refresh(fam, pool, inc, lambda p, o: None, d / "scratch", set(), set(), draw=draw)
        self.assertEqual(seeds, [dict(pa=102, pb=502)])
        self.assertEqual(row["seed_from"], dict(pa=102, pb=502))
        self.assertEqual(row["seed_to"], dict(pa=101, pb=501))


class Batch(unittest.TestCase):
    def test_rounds_run_part_by_part_by_their_start_files_task(self):
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            pool = Path(d) / "pool"
            for x, t in (("pick_a1_s100", "pick_a1"), ("lift_b1_s500", "lift_b1"), ("lift_b1_s500_L1", "lift_b1"),
                         ("pick_a3_s102", "pick_a3")):  # fmt: skip
                write(pool / f"{x}.json", dict(task=t, start={}))
            todo = {0: ["lift_b1_s500", "pick_a1_s100"], 1: ["lift_b1_s500_L1", "pick_a3_s102"], 2: []}
            with mock.patch.object(B, "HERE", root / "scripts" / "rsi"):
                self.assertEqual(B.by_scene("j", pool, todo), [
                    {0: ["pick_a1_s100"], 1: ["pick_a3_s102"], 2: []},
                    {0: ["lift_b1_s500"], 1: ["lift_b1_s500_L1"], 2: []},
                ])  # fmt: skip
                self.assertEqual(B.by_scene("pa", pool, todo), [todo])
                self.assertEqual(B.by_scene("j", pool, {0: ["pick_a1_s100"]}), [{0: ["pick_a1_s100"]}])

    def test_run_jobs_drains_one_queue_per_part_in_order(self):
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            pool = Path(d) / "pool"
            for x, t in (("pick_a1_s100", "pick_a1"), ("lift_b1_s500", "lift_b1")):
                write(pool / f"{x}.json", dict(task=t, start={}))
            seen = []
            with (
                mock.patch.object(B, "HERE", root / "scripts" / "rsi"),
                mock.patch.object(B, "drain", lambda jobs, todo, *a: seen.append(todo)),
                mock.patch.object(B, "family_motor", lambda f: None),
            ):
                B.run_jobs([B.Job(Path(d) / "skills", Path(d) / "out")], "j", pool, 2, Path(d) / "log")
        self.assertEqual(seen, [{0: ["pick_a1_s100"]}, {0: ["lift_b1_s500"]}])


class Worker(unittest.TestCase):
    def test_one_world_per_scene(self):
        sr = _load("joint_scene_round", HERE / "scene_round.py")
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            pool = Path(d) / "pool"
            for x, t in (("pick_a1_s100", "pick_a1"), ("pick_a2_s101", "pick_a2"), ("lift_b1_s500", "lift_b1")):
                write(pool / f"{x}.json", dict(task=t, start={}))
            with mock.patch.multiple(F, HERE=root / "scripts" / "rsi", REPO=root):
                j = F.load("j")
            built = []
            with mock.patch.object(sr, "make_world", lambda fam, c, task_id=None: built.append(task_id) or task_id):
                worlds = {}
                got = [sr.world_for(worlds, j, pool, x, "scalebfm") for x in ("pick_a1_s100", "lift_b1_s500",
                                                                              "pick_a2_s101")]  # fmt: skip
        self.assertEqual(built, ["pick_a1", "lift_b1"])  # pick_a2 shares pick_a1's scene
        self.assertEqual(got, ["pick_a1", "lift_b1", "pick_a1"])


class Sandbox(unittest.TestCase):
    def test_the_parts_seeds_go_to_the_joint_familys_hidden_file(self):
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            hid = SB.hide_seeds(root, "j")
            fams = root / "scripts" / "rsi" / "families"
            self.assertEqual(hid, dict(pa=dict(accept=200, sealed=300), pb=dict(accept=600, sealed=700)))
            for name, diag in (("pa", 100), ("pb", 500)):
                pools = json.loads((fams / f"{name}.json").read_text())["pools"]
                self.assertEqual((pools["diag"]["seed"], pools["accept"]["seed"], pools["sealed"]["seed"]),
                                 (diag, None, None))  # fmt: skip
            self.assertEqual(json.loads((root / SB.HIDDEN / "j" / "seeds.json").read_text()), hid)
            self.assertFalse((root / SB.HIDDEN / "pa").exists())  # not locked while a role runs: nothing there
            with mock.patch.multiple(F, HERE=root / "scripts" / "rsi", REPO=root):
                self.assertEqual(F.load("j")["pools"]["sealed"]["seed"], dict(pa=300, pb=700))

    def test_a_one_scene_familys_seeds_as_before(self):
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            self.assertEqual(SB.hide_seeds(root, "pa"), dict(accept=200, sealed=300))
            self.assertEqual(json.loads((root / SB.HIDDEN / "pa" / "seeds.json").read_text()),
                             dict(accept=200, sealed=300))  # fmt: skip

    def test_every_parts_scene_is_linked(self):
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            self.assertEqual(SB.scenes_of(root, "j"), ["scenes/A", "scenes/B"])
            self.assertEqual(SB.scenes_of(root, "pb"), ["scenes/B"])


class Readers(unittest.TestCase):
    def test_records_see_both_scenes_objects(self):
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            meta = RC.scene_meta(root, "j")
            self.assertEqual(sorted(meta["objects"]), ["a1", "a2", "a3", "b1"])
            self.assertEqual(sorted(meta["surfaces"]), ["top_pa", "top_pb"])
            self.assertEqual(sorted(RC.scene_meta(root, "pa")["objects"]), ["a1", "a2", "a3"])

    def test_graspability_finds_the_tasks_part(self):
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            with mock.patch.multiple(GR, HERE=root / "scripts" / "rsi", REPO=root):
                self.assertEqual(GR.family_of("j", "lift_b1")["scene"], "scenes/B")
                self.assertEqual(GR.family_of("pa", "pick_a1")["scene"], "scenes/A")
                self.assertEqual(GR.task_objects("j", "lift_b1", dict(objects=dict(b1={}))), ["b1"])
                with self.assertRaises(SystemExit):
                    GR.family_of("j", "pick_zz")

    def test_the_loop_names_both_scene_files_and_both_scenes_objects(self):
        lp = _load("joint_loop", HERE / "loop.py")
        with tempfile.TemporaryDirectory() as d:
            root = tree(Path(d))
            files = {n: json.loads((root / "scripts" / "rsi" / "families" / f"{n}.json").read_text())
                     for n in ("j", "pa", "pb")}  # fmt: skip
            with mock.patch.object(lp, "REPO", root), mock.patch.object(lp, "family_spec", lambda: files["j"]), \
                    mock.patch.object(lp, "family_file", lambda n: files[n]):  # fmt: skip
                text = str(lp.scene_file())
                names = lp.object_names()
        self.assertIn(f"{root}/scenes/A/scene_meta.json for the tasks of pa", text)
        self.assertIn(f"{root}/scenes/B/scene_meta.json for the tasks of pb", text)
        self.assertTrue({"a1", "b1"} <= names)


class Committed(unittest.TestCase):
    """The committed mode 5 family: the two logistics room families, the empty seed, the stops of Q4."""

    def test_gso_joint(self):
        fams = HERE / "families"
        j = json.loads((fams / "gso_joint.json").read_text())
        parts = [json.loads((fams / f"{p}.json").read_text()) for p in j["parts"]]
        self.assertEqual(j["parts"], ["gso_single_grasp", "gso_bimanual_lift"])  # one-hand first (Q2, Q12)
        self.assertEqual([len(p["tasks"]) for p in parts], [20, 8])
        self.assertEqual([p["pool_per_task"] for p in parts], [dict(diag=3, accept=10, sealed=10)] * 2)
        self.assertEqual({k: j[k] for k in ("stop_rate", "max_wall_h", "max_run_iters", "stop_no_progress", "compose")},
                         dict(stop_rate=0.95, max_wall_h=20.0, max_run_iters=5, stop_no_progress=2, compose="program"))  # fmt: skip
        self.assertEqual(j["sandbox"]["seed"], "scripts/rsi/seeds/atomic")
        self.assertTrue((REPO / j["plan"]).is_file())
        for k in ("closure", "strip", "scene_exclude"):
            self.assertTrue(all(p["sandbox"][k] == j["sandbox"][k] for p in parts), k)
        own_plans = {p["plan"] for p in parts}  # they describe the main library's picks, not the empty seed
        want = {k for p in parts for k in p["sandbox"]["keep"]} - own_plans
        want |= {j["plan"], "scripts/rsi/families/gso_joint.json"}
        self.assertEqual(set(j["sandbox"]["keep"]), want)
        self.assertNotIn("scene", j)
        self.assertNotIn("pools", j)


if __name__ == "__main__":
    unittest.main()
