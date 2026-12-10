"""TODO 36 (review 2026-10-22): the scene RSI sandbox's fixes (scripts/rsi/): the acceptance and sealed seeds leave the
sandbox's family file for the hidden tree, the experience library of a family with a `sandbox` block carries no earlier
grasp code, every sandbox is built without CLAUDE.md / AGENTS.md / report (36.8), and reflect.py scrubs the paths a
role may not name from a library entry."""

import json
import re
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


def _fresh(name: str, file: str):
    """One of the loop's scripts under its own module name; the generic names it imports are left as they were."""
    saved = {k: sys.modules.pop(k, None) for k in ("gate", "batch", "family", "scene_round", "sandbox", "reflect")}
    sys.path.insert(0, str(HERE))
    try:
        return _load(name, HERE / file)
    finally:
        sys.path.remove(str(HERE))
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


def _write(p: Path, text: str = "x") -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def _family_file(root: Path, name: str, **extra) -> Path:
    fam = dict(
        name=name, pools=dict(diag=dict(seed=1, n=3), accept=dict(seed=2, n=4), sealed=dict(seed=3, n=5)), **extra
    )
    return _write(root / "scripts" / "rsi" / "families" / f"{name}.json", json.dumps(fam, indent=1))


class HiddenSeeds(unittest.TestCase):
    """S1: a role that reads the sandbox's family file and runs family.py draw must not get the hidden starts."""

    def setUp(self):
        self.sb = _fresh("rsi_sandbox_s1", "sandbox.py")

    def test_the_seeds_move_to_the_hidden_file_and_the_diag_seed_stays(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = _family_file(root, "fam")
            out = self.sb.hide_seeds(root, "fam")
            self.assertEqual(out, dict(accept=2, sealed=3))
            seeds = json.loads((root / self.sb.HIDDEN / "fam" / "seeds.json").read_text())
            self.assertEqual(seeds, dict(accept=2, sealed=3))
            pools = json.loads(f.read_text())["pools"]
            self.assertEqual(
                pools, dict(diag=dict(seed=1, n=3), accept=dict(seed=None, n=4), sealed=dict(seed=None, n=5))
            )
            self.assertEqual(self.sb.hide_seeds(root, "fam"), {})  # already blank: nothing is overwritten
            self.assertEqual(json.loads((root / self.sb.HIDDEN / "fam" / "seeds.json").read_text()), seeds)

    def test_family_load_reads_blank_seeds_from_the_hidden_file(self):
        F = _fresh("rsi_family_s1", "family.py")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _family_file(root, "fam", scene="scene", tasks_file="t.jsonl", tasks=["a"])
            _write(root / "scene" / "scene_meta.json", "{}")
            _write(root / "t.jsonl", json.dumps(dict(id="a")) + "\n")
            self.sb.hide_seeds(root, "fam")
            with mock.patch.object(F, "HERE", root / "scripts" / "rsi"), mock.patch.object(F, "REPO", root):
                fam = F.load("fam")
                self.assertEqual([fam["pools"][p]["seed"] for p in ("diag", "accept", "sealed")], [1, 2, 3])
                (root / self.sb.HIDDEN / "fam" / "seeds.json").unlink()  # not in this tree: blank stays blank
                fam = F.load("fam")
                self.assertIsNone(fam["pools"]["accept"]["seed"])
                with self.assertRaises(SystemExit):
                    F.draw(fam, "accept", root / "pool")


class SeedOverride(unittest.TestCase):
    """--seed (user 2026-11-24, a run from scratch): the archive's skills package replaced by a committed seed
    directory, the sandbox's family file saying so; a family's own `sandbox.seed` still applies without it."""

    def setUp(self):
        self.sb = _fresh("rsi_sandbox_seed", "sandbox.py")
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = Path(self.tmp.name)
        _write(self.dest / "src/locomani/tasks/scene/skills/__init__.py", "library = 1\n")
        _write(self.dest / "src/locomani/tasks/scene/skills/pick.py", "def pick(): return 'library'\n")
        _write(self.dest / "scripts/rsi/seeds/start/__init__.py", "seed = 1\n")
        _write(self.dest / "scripts/rsi/seeds/start/test_seed.py", "def test_x(): pass\n")
        _write(self.dest / "scripts/rsi/seeds/start/__pycache__/x.pyc", "")

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_seed_replaces_the_package_and_is_recorded(self):
        _family_file(self.dest, "fam", sandbox=dict(seed=None, keep=[], closure=[], strip=[]))
        self.sb.seed_skills(self.dest, "fam", "scripts/rsi/seeds/start")
        skills = self.dest / "src/locomani/tasks/scene/skills"
        self.assertEqual(sorted(p.name for p in skills.iterdir()), ["__init__.py", "test_seed.py"])
        self.assertEqual((skills / "__init__.py").read_text(), "seed = 1\n")
        fam = json.loads((self.dest / "scripts/rsi/families/fam.json").read_text())
        self.assertEqual(fam["sandbox"]["seed"], "scripts/rsi/seeds/start")

    def test_a_directory_that_is_no_package_is_refused_and_nothing_changes(self):
        _family_file(self.dest, "fam", sandbox=dict(seed=None, keep=[], closure=[], strip=[]))
        with self.assertRaises(SystemExit):
            self.sb.seed_skills(self.dest, "fam", "scripts/rsi/seeds/missing")
        self.assertTrue((self.dest / "src/locomani/tasks/scene/skills/pick.py").exists())
        self.assertIsNone(json.loads((self.dest / "scripts/rsi/families/fam.json").read_text())["sandbox"]["seed"])

    def test_apply_spec_takes_the_override_over_the_familys_own_seed(self):
        _write(self.dest / "scripts/rsi/seeds/own/__init__.py", "own = 1\n")
        _family_file(self.dest, "fam", sandbox=dict(seed="scripts/rsi/seeds/own", keep=[], closure=[], strip=[]))
        with mock.patch.object(self.sb, "closure", return_value=set()):
            spec = self.sb.apply_spec(self.dest, "fam", "scripts/rsi/seeds/start")
        self.assertEqual(spec["seed"], "scripts/rsi/seeds/start")
        self.assertEqual((self.dest / "src/locomani/tasks/scene/skills/__init__.py").read_text(), "seed = 1\n")
        with self.assertRaises(SystemExit):  # a family without a sandbox block cannot take one
            _family_file(self.dest, "bare")
            self.sb.apply_spec(self.dest, "bare", "scripts/rsi/seeds/start")


PLAN = """# A plan

## 0. Goal

Lift it.

## 2. Structure

As `base.md` section 2, with this start:
- **The seed**: none (`sandbox.seed` null): the run starts from the main skill library as it stands, with its
  one-hand pick `src/locomani/tasks/scene/skills/pick.py`.
- **Stops**: five iterations.

## 3. What exists below the skills

As `base.md` section 3.
"""
MAIN = "the main skill library as it stands: its one-hand pick (skills/pick.py); sandbox.seed null"


class SeedTexts(unittest.TestCase):
    """--seed over a family whose own start is another package (user 2026-12-10): the sandbox's family file and plan
    say what the package starts from. Until then they kept the family's own text, "the main skill library", over an
    empty package, and the two runs from the empty seed had it rewritten by hand in the sandbox (11-30, 12-02)."""

    def setUp(self):
        self.sb = _fresh("rsi_sandbox_seed_texts", "sandbox.py")
        self.tmp = tempfile.TemporaryDirectory()
        self.dest = Path(self.tmp.name)
        _write(self.dest / "src/locomani/tasks/scene/skills/__init__.py", "library = 1\n")
        _write(self.dest / "scripts/rsi/seeds/empty/__init__.py", "def plan_for(task): return None\n")
        _write(self.dest / "scripts/rsi/seeds/empty/__pycache__/x.pyc", "")
        for name in ("__init__.py", "pick.py", "hug.py", "test_pick.py"):
            _write(self.dest / "scripts/rsi/seeds/full" / name, "x = 1\n")
        _write(self.dest / "scripts/rsi/seeds/full/recipes/a.json", "{}")
        self.plan = _write(self.dest / "scripts/rsi/plans/fam.md", PLAN)

    def tearDown(self):
        self.tmp.cleanup()

    def family(self, seed=None, **extra):
        spec = dict(about="lifts with one hand", skills_note=MAIN, plan="scripts/rsi/plans/fam.md")
        _family_file(self.dest, "fam", **{**spec, **extra}, sandbox=dict(seed=seed, keep=[], closure=[], strip=[]))

    def read(self):
        return json.loads((self.dest / "scripts/rsi/families/fam.json").read_text())

    def test_an_empty_seed_is_said_in_the_note_the_about_and_the_plan(self):
        self.family()
        self.sb.seed_skills(self.dest, "fam", "scripts/rsi/seeds/empty")
        fam, plan = self.read(), self.plan.read_text()
        self.assertIn("the seed was empty (scripts/rsi/seeds/empty", fam["skills_note"])
        self.assertNotIn("main skill library", fam["skills_note"])
        self.assertTrue(fam["about"].startswith("lifts with one hand; the skills package starts empty"))
        self.assertIn("new skills:", fam["about"])  # rules.md 24 reads the new skills there
        bullet = plan.split("- **The seed**:")[1].split("- **Stops**")[0]
        self.assertIn("`scripts/rsi/seeds/empty`, an empty skills package", " ".join(bullet.split()))
        self.assertIn("rules.md 24", bullet)
        self.assertNotIn("pick.py", plan)
        self.assertNotIn("the run starts from the main skill library", " ".join(plan.split()))

    def test_the_rest_of_the_plan_stays_and_the_bullet_is_wrapped_like_the_plans(self):
        self.family()
        self.sb.seed_skills(self.dest, "fam", "scripts/rsi/seeds/empty")
        plan = self.plan.read_text()
        head, tail = PLAN.split("- **The seed**:")[0], "- **Stops**" + PLAN.split("- **Stops**")[1]
        self.assertTrue(plan.startswith(head + "- **The seed**: this run starts from"))
        self.assertTrue(plan.endswith(tail))
        bullet = plan[len(head) : -len(tail)].splitlines()
        self.assertTrue(all(len(x) <= 118 for x in bullet), bullet)
        self.assertTrue(all(x.startswith("  ") for x in bullet[1:]), bullet)  # continuation lines of the bullet

    def test_a_seed_with_skill_modules_is_named_with_them(self):
        self.family()
        self.sb.seed_skills(self.dest, "fam", "scripts/rsi/seeds/full")
        fam, plan = self.read(), " ".join(self.plan.read_text().split())
        self.assertIn("the seed was scripts/rsi/seeds/full (hug.py, pick.py, recipes/)", fam["skills_note"])
        self.assertNotIn("test_pick.py", fam["skills_note"])
        self.assertNotIn("empty", fam["skills_note"] + fam["about"])
        self.assertIn("starts from scripts/rsi/seeds/full (hug.py, pick.py, recipes/)", fam["about"])
        self.assertIn("- **The seed**: this run starts from `scripts/rsi/seeds/full` (hug.py, pick.py, recipes/)", plan)
        self.assertNotIn("sandbox.seed` null", plan)

    def test_the_familys_own_seed_keeps_its_own_words(self):
        self.family(seed="scripts/rsi/seeds/empty", skills_note="the seed was empty, as this family says it")
        before = (self.dest / "scripts/rsi/families/fam.json").read_text()
        self.sb.seed_skills(self.dest, "fam", "scripts/rsi/seeds/empty")
        self.assertEqual((self.dest / "scripts/rsi/families/fam.json").read_text(), before)
        self.assertEqual(self.plan.read_text(), PLAN)

    def test_a_plan_without_the_seed_bullet_is_left_and_the_build_says_so(self):
        import contextlib
        import io

        self.plan.write_text(PLAN.replace("- **The seed**:", "The start:"))
        self.family()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.sb.seed_skills(self.dest, "fam", "scripts/rsi/seeds/empty")
        self.assertEqual(self.plan.read_text(), PLAN.replace("- **The seed**:", "The start:"))
        self.assertIn("scripts/rsi/plans/fam.md", out.getvalue())
        self.assertIn("no `- **The seed**:` bullet", out.getvalue())
        self.assertIn("the seed was empty", self.read()["skills_note"])  # the family file is still rewritten

    def test_a_family_without_a_plan_or_a_note_gets_the_note(self):
        _family_file(self.dest, "fam", sandbox=dict(seed=None, keep=[], closure=[], strip=[]))
        self.sb.seed_skills(self.dest, "fam", "scripts/rsi/seeds/empty")
        fam = self.read()
        self.assertIn("the seed was empty", fam["skills_note"])
        self.assertTrue(fam["about"].startswith("the skills package starts empty"))

    def test_the_two_lift_families_of_the_picked_scenes_have_the_bullet(self):
        """gso_single_grasp and gso_bimanual_lift start from the main library by their own files and from the empty
        seed in modes 3 and 6 (`--seed scripts/rsi/seeds/atomic`): their plans carry the bullet the build rewrites."""
        for name in ("gso_single_grasp", "gso_bimanual_lift"):
            fam = json.loads((HERE / "families" / f"{name}.json").read_text())
            self.assertIsNone(fam["sandbox"]["seed"], name)
            dest = self.dest / name
            for rel in (f"scripts/rsi/families/{name}.json", fam["plan"]):
                _write(dest / rel, (REPO / rel).read_text())
            _write(dest / "src/locomani/tasks/scene/skills/__init__.py", "library = 1\n")
            _write(dest / "scripts/rsi/seeds/atomic/__init__.py", (HERE / "seeds/atomic/__init__.py").read_text())
            self.sb.seed_skills(dest, name, "scripts/rsi/seeds/atomic")
            got = json.loads((dest / f"scripts/rsi/families/{name}.json").read_text())
            plan = " ".join((dest / fam["plan"]).read_text().split())
            self.assertIn("the seed was empty (scripts/rsi/seeds/atomic", got["skills_note"], name)
            self.assertIn("the skills package starts empty (scripts/rsi/seeds/atomic", got["about"], name)
            self.assertIn("starts from `scripts/rsi/seeds/atomic`, an empty skills package", plan, name)
            for old in (
                "main skill library as it stands",
                "sandbox.seed` null",
                "skills/pick.py",
                "skills/bimanual.py",
            ):
                self.assertNotIn(old, got["skills_note"] + plan, f"{name}: {old}")


class SandboxLibrary(unittest.TestCase):
    """S2 / S3: no earlier grasp code in a sandbox with a `sandbox` block; no CLAUDE.md / AGENTS.md / tools anywhere."""

    def setUp(self):
        self.sb = _fresh("rsi_sandbox_s2", "sandbox.py")

    def _library(self, root: Path, names=("fam", "other", "third")) -> Path:
        lib = root / "scripts" / "rsi" / "experience"
        for n in names:
            _write(lib / n / "entry.json", json.dumps(dict(experience=dict(cue=f"cue of {n}", confidence="high"))))
            _write(lib / n / "final.patch", "--- a/pick.py\n")
            _write(
                lib / n / "EXPERIENCE.md",
                f"# {n}\n\n**Cue:** c\n\nThe code the run ended with, against its seed: `final.patch`.\n",
            )
        return lib

    def test_a_sandbox_block_drops_every_final_patch_and_the_line_pointing_at_it(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _family_file(root, "fam", sandbox=dict(seed="s", keep=[]))
            lib = self._library(root)
            self.sb.library_without(root, "fam")
            self.assertFalse((lib / "fam").exists())
            for n in ("other", "third"):
                self.assertFalse((lib / n / "final.patch").exists())
                md = (lib / n / "EXPERIENCE.md").read_text()
                self.assertNotIn("final.patch", md)
                self.assertIn("**Cue:** c", md)
            index = (lib / "INDEX.md").read_text()
            self.assertIn("cue of other", index)
            self.assertNotIn("final.patch", index)

    def test_library_exclude_removes_the_named_families(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _family_file(root, "fam", sandbox=dict(seed="s", keep=[]), library_exclude=["other"])
            lib = self._library(root)
            self.sb.library_without(root, "fam")
            self.assertEqual(sorted(p.name for p in lib.iterdir() if p.is_dir()), ["third"])
            self.assertNotIn("cue of other", (lib / "INDEX.md").read_text())

    def test_a_family_without_a_block_keeps_the_patches(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            _family_file(root, "fam")
            lib = self._library(root)
            self.sb.library_without(root, "fam")
            self.assertTrue((lib / "other" / "final.patch").exists())

    def test_the_default_strip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for rel in (
                "CLAUDE.md",
                "AGENTS.md",
                "scripts/rsi/report/steps.py",
                "scripts/rsi/tools/steps.py",
                "scripts/rsi/library/a.md",
            ):
                _write(root / rel)
            _write(root / "Makefile")
            _write(root / "scripts" / "rsi" / "loop.py")
            self.sb.default_strip(root)
            self.assertEqual(
                sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()),
                ["Makefile", "scripts/rsi/loop.py"],
            )
            self.sb.default_strip(root)  # again: nothing to remove

    def test_grasp_atomic_keeps_neither_guide(self):
        keep = json.loads((HERE / "families" / "grasp_atomic.json").read_text())["sandbox"]["keep"]
        self.assertNotIn("CLAUDE.md", keep)
        self.assertNotIn("AGENTS.md", keep)

    def test_nothing_the_loop_runs_needs_the_stripped_files(self):
        # no role prompt names the report/ tools (TODO 36.8 dropped the tools note); nothing but docs / lint scripts
        # name the guides, and nothing the loop runs imports from report/
        loop = (HERE / "loop.py").read_text()
        self.assertNotIn("TOOLS_NOTE", loop)
        for f in (HERE / "prompts").glob("*.md"):
            self.assertNotRegex(f.read_text(), r"\{TOOLS\}|rsi/report|rsi/tools", f.name)
        for name in ("loop", "gate", "batch", "scene_round", "sealed", "digest", "claim_check", "family"):
            self.assertNotRegex(
                (HERE / f"{name}.py").read_text(), r"CLAUDE\.md|AGENTS\.md|rsi/library|rsi/report", name
            )


class ReflectScrub(unittest.TestCase):
    """S6: the library names no path a role may not name."""

    def setUp(self):
        self.rf = _fresh("rsi_reflect_s6", "reflect.py")

    def test_path_tokens_are_replaced(self):
        text = (
            'see /workspace/code/rsi-scene/x/outputs/scene_rsi_20261016_hidden/fam/gate and "rsi_kit/foo.py", '
            "also .claude/projects/y. Plain text stays."
        )
        out = self.rf.scrub(text, "t")
        self.assertIsNone(re.search(r"_hidden|rsi_kit|\.claude/|/workspace/", out))
        self.assertIn(self.rf.PLACEHOLDER, out)
        self.assertIn("Plain text stays.", out)
        self.assertEqual(self.rf.scrub("nothing here", "t"), "nothing here")

    def test_json_stays_valid(self):
        raw = json.dumps(dict(experience=dict(lesson="read /workspace/tmp/a_hidden/x.json now")), indent=1)
        out = json.loads(self.rf.scrub(raw, "entry.json"))
        self.assertIn(self.rf.PLACEHOLDER, out["experience"]["lesson"])

    def test_a_patch_line_keeps_its_shape(self):
        out = self.rf.scrub('+    root = "/workspace/tmp/x"\n-    y = 1\n', "final.patch")
        self.assertEqual(out, f'+    root = "{self.rf.PLACEHOLDER}"\n-    y = 1\n')


if __name__ == "__main__":
    unittest.main()


class PhysicsLink(unittest.TestCase):
    def test_the_sandbox_links_an_existing_physics_directory_so_the_first_round_can_write_the_copy(self):
        """2026-11-17: a sandbox links `<scene>_physics` to the repository's; when that directory was missing (the
        scene and its copy deleted and rebuilt, no round run yet) the link dangled and world.physics_scene's
        mkdir(exist_ok=True) raised FileExistsError in the sandbox's first round. sandbox.physics_target creates it."""
        from locomani.tasks.scene.world import physics_scene

        sandbox = _load("sandbox_physics_link", HERE / "sandbox.py")
        with tempfile.TemporaryDirectory() as tmp:
            repo, box = Path(tmp) / "repo", Path(tmp) / "box"
            scene = "outputs/scene_discovery/s"
            (repo / scene).mkdir(parents=True)
            (repo / scene / "scene_locomani.xml").write_text(
                '<mujoco><asset/><worldbody><body name="pelvis"><freejoint/><geom type="box" size="0.1 0.1 0.1" mass="1"/>'
                "</body></worldbody></mujoco>"
            )
            (repo / scene / "scene_meta.json").write_text("{}")
            (box / scene).parent.mkdir(parents=True)
            (box / scene).symlink_to(repo / scene)
            dangling = box / f"{scene}_physics"
            dangling.symlink_to(repo / f"{scene}_physics")
            with self.assertRaises(FileExistsError):  # the bug: a link to nothing
                physics_scene(box / scene)
            dangling.unlink()
            dangling.symlink_to(sandbox.physics_target(repo, scene))
            out = physics_scene(box / scene)
            self.assertTrue((repo / f"{scene}_physics" / "robot.xml").is_file() and out == dangling)
