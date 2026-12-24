"""The solo bed (`locomani.bench.locoman_solo`) against a local fake of the solo teacher contract: the verdict, the row
with its `solo` dict and the student's failure record, the pool's side file, the bed's config defaults, the CLI's
refusals and the package guard. No simulator."""

import dataclasses
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

from locomani.bench.locoman import pools
from locomani.bench.locoman import run as HRUN
from locomani.bench.locoman.config import TASKS, LocomanBenchConfig
from locomani.bench.locoman_solo import __main__ as cli
from locomani.bench.locoman_solo import failures as FL
from locomani.bench.locoman_solo import guard as G
from locomani.bench.locoman_solo import run
from locomani.config_base import apply_overrides

SEED_DIR = run.SEED_DIR


@dataclasses.dataclass
class Root:
    task: str
    scene_idx: int
    split: str
    ep_seed: int
    tick: int
    snapshot: object
    student_outcome: str
    student_steps: int
    info: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class FakeTeacherConfig:
    max_teacher_ticks: int = 2000

    def with_overrides(self, overrides):
        return apply_overrides(self, overrides)


class Facade:
    """The solo facade as the package sees it: motion through `me`, the privileged view, no `handback`."""

    def __init__(self, root, failure):
        self.task, self.instruction, self.t, self.tick = root.task, "lift", 0, root.tick
        self.marks, self.notes = {}, []
        self.me = types.SimpleNamespace(**{n: self._move for n in ("walk_to", "reach", "grip", "hold", "release")})
        self.view = types.SimpleNamespace(goal=lambda: [1.0, 0.0, 0.8], failure=lambda: dict(failure or {}))

    def _move(self, *a, **k):
        self.tick += 20

    def mark(self, name):
        self.marks[name] = self.tick

    def note(self, text):
        self.notes.append(text)


def fake_teacher(succeed=True, clock=1000):
    """`run_takeover` of the solo contract: the package runs, then the harness holds 50 ticks to the success (or to
    the clock)."""
    calls = []

    def run_takeover(env, judge, policy, run_package, root, cfg, *, mode="full", failure=None):
        calls.append(dict(env=env, judge=judge, policy=policy, root=root, cfg=cfg, mode=mode, failure=failure))
        f = Facade(root, failure)
        error, end = None, "returned"
        try:
            run_package(f)
        except Exception as e:  # noqa: BLE001 - the contract records the package's error
            error, end = f"{type(e).__name__}: {e}", "error"
        ticks = f.tick - root.tick
        ok = succeed and ticks > 0 and error is None
        hold = 0 if error else (50 if ok else clock - f.tick)
        return types.SimpleNamespace(
            success=ok, outcome="error" if error else "success" if ok else "timeout", fell=False,
            takeover_tick=root.tick, handback_tick=None, end_tick=f.tick + hold,
            tier="B" if ticks and not error else "none", teacher_ticks=ticks, fallback_ticks=0, sampled_ticks=0,
            segments=[(0, 0, root.tick), (3, root.tick, f.tick + hold)], marks=f.marks, notes=f.notes, alerts=[],
            screen=None, actions=None, error=error, handback_reason=end, end=end, return_tick=f.tick, block_ticks=0,
            hold_ticks=hold, student_failure=dict(failure or {}),
            teacher_failure={} if ok else {"class": "never_lifted", "stop": "timeout", "end_tick": f.tick + hold},
            judge_summary=dict(judge="placed", official_done=ok, placed_ticks=50 if ok else 0, placed_checks=[]),
        )  # fmt: skip

    return types.SimpleNamespace(
        TeacherConfig=FakeTeacherConfig, run_takeover=run_takeover, find_root=None, calls=calls
    )


class Env:
    def __init__(self, cfg, task, split, scene_idx):
        self.task_id, self.split, self.scene_idx, self.resets, self.closed = task, split, scene_idx, 0, False

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


SCRIPTED = '''"""A tiny scripted solo teacher: walk, reach, grip, release; it reads how the student failed."""

K = dict(walk_speed=0.3)


def run(env):
    how = env.view.failure().get("class", "unknown")
    env.me.walk_to(env.view.goal(), speed=env.K["walk_speed"])
    env.mark("at_goal")
    env.me.reach("both", env.view.goal())
    env.me.grip("both")
    env.me.release("both")
    env.note(f"student {how}")
    return {"plan": "walk-reach-grip-release"}
'''


def package(tmp_path, text, name="pkg"):
    d = tmp_path / name
    d.mkdir()
    (d / "__init__.py").write_bytes((SEED_DIR / "__init__.py").read_bytes())
    (d / "skill.py").write_text(text)
    return HRUN.load_package(d)


@pytest.fixture
def bed_cfg(tmp_path):
    c = LocomanBenchConfig(pool_dir=str(tmp_path / "pools"), stub=True, lock_file=str(tmp_path / "lock"))
    for letter, n in (("P", 3), ("A", 1)):
        store = pools.PoolStore(c, "stub_lift", letter)
        for i in range(n):
            info = {"failure": {"class": "dropped", "stop": "timeout"}} if (letter, i) == ("P", 2) else {}
            store.add(Root(TASKS["stub_lift"], 0, "stub", 1000 + i, 150, {"s": i}, "timeout", 1000, info),
                      dict(cand=i, rep=i), i + 1)  # fmt: skip
    return c


REAL_MAKE_BED = run.make_bed  # one test replaces the module's name with a wrapper around this helper


def make_bed(c, pkg, teacher):
    envs = []

    def open_env(cfg, task, split, scene_idx):
        envs.append(Env(cfg, task, split, scene_idx))
        return envs[-1]

    bed = REAL_MAKE_BED(c, pkg, dict(view="truth"), teacher=teacher, open_env=open_env, make_judge=lambda env: "judge")
    bed._student = "student"
    return bed, envs


def result(**kw):
    base = dict(success=False, outcome="timeout", fell=False, teacher_ticks=0, end="returned", error=None)
    return {**base, **kw}


def test_the_verdict_names_a_win_and_every_failure():
    cases = {
        "": result(success=True, outcome="success", teacher_ticks=300),
        "idle_ok": result(success=True, outcome="success"),
        "returned_early": result(teacher_ticks=200),
        "budget": result(teacher_ticks=2000, end="budget"),
        "timeout": result(teacher_ticks=700, end="episode_end"),
        "not_success": result(teacher_ticks=90, end="episode_end", outcome="task_failure"),
        "fell": result(teacher_ticks=40, end="episode_end", outcome="robot_fell", fell=True),
        "error": result(teacher_ticks=5, end="error", outcome="error", error="Traceback: boom"),
    }
    for why, res in cases.items():
        v = run.verdict(res)
        assert v["why"] == why and v["ok"] == (why == "") and (why in run.WHYS or why == ""), (why, v)
        assert run.verdict(types.SimpleNamespace(**res)) == v  # a result object reads like its dict
    assert run.verdict(cases["idle_ok"])["official"] and set(cases) - {""} == set(run.WHYS)
    assert run.verdict(result(teacher_ticks=9, end="", handback_reason="budget"))["why"] == "budget"


def test_the_empty_seed_returns_at_once_and_wins_nothing(bed_cfg):
    T = fake_teacher()
    bed, envs = make_bed(bed_cfg, HRUN.load_package(SEED_DIR), T)
    r = run.run(bed, "stub_lift/P/0", {})
    assert r["error"] is None and not r["success"] and not r["bench_success"] and r["why"] == "returned_early"
    assert r["mode"] == "solo" and r["task"] == "Stub/lift_box" and r["package"] == HRUN.package_hash(bed.pkg)
    assert (
        r["teacher"]["handback_tick"] is None and r["teacher"]["tier"] == "none" and r["teacher"]["teacher_ticks"] == 0
    )
    assert r["teacher"]["segments"] == [["student", 0, 150], ["recovery", 150, 1000]]
    assert r["solo"] == dict(end="returned", return_tick=150, package_ticks=0, block_ticks=0, hold_ticks=850,
                             student_failure={}, teacher_failure={"class": "never_lifted", "stop": "timeout",
                                                                  "end_tick": 1000})  # fmt: skip
    assert r["marks"] == {"takeover": 150, "hold": 150} and r["judge"]["kind"] == "placed"
    c = T.calls[0]
    assert c["root"].ep_seed == 1000 and c["mode"] == "full" and c["failure"] == {}
    assert c["judge"] == "judge" and c["policy"] == "student" and c["cfg"] == FakeTeacherConfig()
    assert envs[0].split == "stub" and envs[0].resets == 1


def test_a_scripted_package_wins_and_reads_the_students_failure(tmp_path, bed_cfg):
    T = fake_teacher()
    bed, envs = make_bed(bed_cfg, package(tmp_path, SCRIPTED), T)
    store = pools.PoolStore(bed_cfg, "stub_lift", "P")
    FL.write(store, store.entry(1), {"class": "not_placed", "stop": "timeout", "end_tick": 1000}, "rerun", exact=True)
    r = run.run(bed, "stub_lift/P/1", {"walk_speed": 0.5})
    assert r["error"] is None and r["success"] and r["bench_success"] and r["why"] == ""
    assert r["teacher"]["tier"] == "B" and r["teacher"]["teacher_ticks"] == 80 and r["steps"] == 280
    assert r["marks"] == {"takeover": 150, "at_goal": 170, "hold": 230}
    s = r["solo"]
    assert (s["end"], s["return_tick"], s["package_ticks"], s["hold_ticks"]) == ("returned", 230, 80, 50)
    assert s["student_failure"]["class"] == "not_placed" and s["student_failure"]["source"] == "rerun"
    assert s["teacher_failure"] == {} and T.calls[0]["failure"]["class"] == "not_placed"
    assert r["flow"]["plan"] == "walk-reach-grip-release" and r["flow"]["notes"] == ["student not_placed"]
    assert r["setting"] == {"walk_speed": 0.5} and r["student"]["ep_seed"] == 1001
    r2 = run.run(bed, "stub_lift/P/2", {})  # this root carries its own record: it wins over the side file
    assert r2["solo"]["student_failure"] == {"class": "dropped", "stop": "timeout"} and r2["flow"]["notes"] == [
        "student dropped"
    ]
    assert len(envs) == 1  # one scene: one environment for the round


def test_a_package_mark_named_hold_keeps_its_tick(tmp_path, bed_cfg):
    text = "K = dict()\n\n\ndef run(env):\n    env.me.hold(0.4)\n    env.mark('hold')\n    env.me.hold(0.4)\n    return {}\n"
    bed, _ = make_bed(bed_cfg, package(tmp_path, text), fake_teacher())
    r = run.run(bed, "stub_lift/P/0", {})
    assert r["marks"] == {"takeover": 150, "hold": 170, "pkg_hold": 190}


def test_failures_are_rows_and_refusals_hold(tmp_path, bed_cfg):
    T = fake_teacher()
    bed, _ = make_bed(bed_cfg, package(tmp_path, "K = dict()\n\n\ndef run(env):\n    raise RuntimeError('boom')\n"), T)
    r = run.run(bed, "stub_lift/P/0", {})
    assert r["why"] == "error" and "boom" in r["error"] and not r["success"] and r["solo"]["end"] == "error"
    for eid, why in (("stub_lift/A/100", "opens pool"), ("stub_lift/E/0", "eval_official"),
                     ("stub_lift/P/7", "no entry"), ("bad", "not <key>")):  # fmt: skip
        r = run.run(bed, eid, {})
        assert r["why"] == "error" and why in r["error"] and r["mode"] == "solo", (eid, r["error"])
        assert r["solo"]["end"] == "" and r["solo"]["student_failure"] == {}
    assert len(T.calls) == 1  # no refused id reached the teacher
    r = run.run(bed, "stub_lift/P/1", {"no_such_key": 1})  # apply_set refuses an unknown parameter: an error row
    assert "unknown parameters" in r["error"] and r["why"] == "error"


def test_run_round_writes_one_row_per_id(tmp_path, bed_cfg, capsys):
    bed, envs = make_bed(bed_cfg, package(tmp_path, SCRIPTED), fake_teacher())
    out = tmp_path / "u" / "rows_stub_lift.jsonl"
    assert run.run_round(bed, ["stub_lift/P/0", "stub_lift/P/1"], out, {}) == run.EXIT_OK
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["stub_lift/P/0", "stub_lift/P/1"] and all(r["success"] for r in rows)
    assert envs[0].closed and not bed.envs
    err = capsys.readouterr().err
    assert "stub_lift/P/0: success=True" in err and "end=returned" in err and '"solved": 2' in err
    assert run.run_round(bed, ["stub_lift/P/0", "stub_lift/P/9"], out, {}) == run.EXIT_ROWS
    s = run.summary(rows)
    assert (s["n"], s["solved"], s["judge"], s["errors"], s["package_ticks"], s["hold_ticks"]) == (2, 2, 2, 0, 160, 100)


def test_the_bed_runs_the_solo_teacher_and_names_a_missing_contract(bed_cfg):
    bed = run.make_bed(bed_cfg, None)
    from locomani.locoman import solo

    assert bed.contract() is solo and solo.run_takeover is solo.run_solo
    with pytest.raises(HRUN.ContractMissing, match="find_root"):
        run.make_bed(bed_cfg, None, teacher=types.SimpleNamespace(TeacherConfig=object, run_takeover=None))


def test_the_side_file_holds_one_record_per_root_file(bed_cfg):
    store = pools.PoolStore(bed_cfg, "stub_lift", "P")
    e0, e1, e2 = (store.entry(i) for i in range(3))
    before = {str(p): p.read_bytes() for p in store.dir.rglob("*") if p.is_file()}
    assert FL.load(store) == {} and FL.record_of(store, e0) == {}
    FL.write(store, e0, {"class": "never_lifted"}, "rerun", exact=False)
    FL.write(store, e0, {"class": "dropped"}, "rerun", exact=True)  # the last line of an entry wins
    FL.write(store, dict(e1, sha="0" * 64), {"class": "fell"}, "rerun")  # a line of another root file is ignored
    FL.write(store, e2, {"class": "student_ok"}, "rerun", exact=True)
    assert FL.record_of(store, e0) == {"class": "dropped", "source": "rerun"} and FL.record_of(store, e1) == {}
    assert FL.load(store)[0]["exact"] is True and len(FL.side_path(store).read_text().splitlines()) == 4
    root = store.load_root(e2)
    assert FL.record_of(store, e2, root) == {"class": "dropped", "stop": "timeout"}  # the root's own record first
    after = {str(p): p.read_bytes() for p in store.dir.rglob("*") if p.is_file() and p.name != FL.SIDE_FILE}
    assert after == before  # the pool's own files are never written
    s = FL.summary(bed_cfg, ["stub_lift"])
    assert s["stub_lift"]["P"]["entries"] == 3 and s["stub_lift"]["P"]["classified"] == 2
    assert s["stub_lift"]["P"]["classes"]["dropped"] == 1 and s["stub_lift"]["A"]["classified"] == 0
    assert s["all"] == s["stub_lift"]["P"]["classes"] and set(FL.summary(bed_cfg)) == {"stub_lift", "stub_stand", "all"}


def test_the_beds_config_has_its_own_pools_and_the_strict_judge():
    c = cli.config_of([])
    assert c.pool_dir == cli.POOL_DIR == "outputs/locoman_solo_pools" and c.judge == "placed" and not c.stub
    assert cli.config_of(["pool_dir=/x/y"]).pool_dir == "/x/y" and cli.config_of(["judge=placed"]).judge == "placed"
    with pytest.raises(ValueError, match="strict judge"):
        cli.config_of(["judge=official"])
    stub = cli.config_of(["stub=true"])
    assert stub.judge == LocomanBenchConfig().judge and stub.pool_dir == cli.POOL_DIR


def test_the_cli_checks_ids_and_refuses_what_the_bed_refuses(tmp_path, bed_cfg, capsys):
    sets = ["--set", "stub=true", "--set", f"pool_dir={bed_cfg.pool_dir}", "--set", f"lock_file={bed_cfg.lock_file}"]
    assert cli.main(["check", "--ids", "stub_lift/P/0-2", *sets]) == cli.EXIT_OK
    assert "3 ids ok" in capsys.readouterr().out
    for bad in (["check", "--ids", "stub_lift/E/0", *sets], ["check", "--ids", "bc1/P/0", *sets],
                ["check", *sets], ["check", "--ids", "stub_lift/P/0", "--set", "judge=official"],
                ["run", "stub_lift", "--ids", "stub_lift/P/0", *sets],  # no --out
                ["run", "stub_stand", "--ids", "stub_lift/P/0", "--out", str(tmp_path / "r.jsonl"), *sets],
                ["run", "stub_lift", "--ids", "stub_lift/P/9", "--out", str(tmp_path / "r.jsonl"), *sets],
                ["pools", "--task", "stub_lift", *sets], ["classify", "--task", "stub_lift", *sets],
                ["classes", "--task", "nope", *sets], ["harvest", "stub_lift", *sets],
                ["check", "--ids", "stub_lift/P/0", "--bench", "locoman", *sets]):  # fmt: skip
        assert cli.main(bad) == cli.EXIT_ARGS, bad
    capsys.readouterr()
    store = pools.PoolStore(bed_cfg, "stub_lift", "P")
    FL.write(store, store.entry(0), {"class": "fell"}, "rerun")
    assert cli.main(["classes", "--task", "stub_lift", "--pool", "P", *sets]) == cli.EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["stub_lift"]["P"]["classified"] == 1 and out["all"]["fell"] == 1 and list(out["stub_lift"]) == ["P"]
    assert not (tmp_path / "r.jsonl").exists()


def test_a_stopped_pool_build_gets_its_records_on_the_next_call(bed_cfg, monkeypatch, capsys):
    """`pools.build` names only the roots its own call added. The roots a stopped call stored carry their record in the
    root file and have no line in the side file; the next call (nothing left to add) copies them."""
    sets = ["--set", "stub=true", "--set", f"pool_dir={bed_cfg.pool_dir}", "--set", f"lock_file={bed_cfg.lock_file}"]
    cmd = ["pools", "--task", "stub_lift", "--pool", "P", "--count", "3", *sets]
    store = pools.PoolStore(bed_cfg, "stub_lift", "P")
    FL.write(store, store.entry(0), {"class": "fell"}, "rerun")  # a line that is there stays as it is
    contract = types.SimpleNamespace(find_root=None)
    monkeypatch.setattr(run, "make_bed", lambda cfg, pkg, *a, **kw: types.SimpleNamespace(contract=lambda: contract))
    monkeypatch.setattr(pools, "build", lambda cfg, key, letter, count, **kw: dict(key=key, letter=letter, added=[]))
    assert cli.main(cmd) == cli.EXIT_OK
    out = json.loads(capsys.readouterr().out)
    lines = FL.load(store)
    assert set(lines) == {0, 2}  # entry 1's root has no record: only `classify` can give it one
    assert lines[2]["source"] == "root" and lines[2]["record"] == {"class": "dropped", "stop": "timeout"}
    assert lines[0]["record"] == {"class": "fell"} and lines[0]["source"] == "rerun"
    assert out["classes"]["dropped"] == 1 and out["classes"]["fell"] == 1
    n = len(FL.side_path(store).read_text().splitlines())
    assert cli.main(cmd) == cli.EXIT_OK and len(FL.side_path(store).read_text().splitlines()) == n == 2


def test_the_cli_runs_a_round_through_the_bed(tmp_path, bed_cfg, monkeypatch):
    T = fake_teacher()
    made = {}

    def make(cfg, pkg, extra=None, **parts):
        made["bed"], made["envs"] = make_bed(cfg, pkg, T)
        made["bed"].extra = dict(extra or {})
        return made["bed"]

    monkeypatch.setattr(run, "make_bed", make)
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    out = tmp_path / "rows.jsonl"
    sets = ["--set", "stub=true", "--set", f"pool_dir={bed_cfg.pool_dir}", "--set", f"lock_file={bed_cfg.lock_file}"]
    assert cli.main(["run", "stub_lift", "--ids", "stub_lift/P/0-1", "--out", str(out), *sets]) == cli.EXIT_OK
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["why"] for r in rows] == ["returned_early"] * 2  # the default package is the solo seed: it does nothing
    assert rows[0]["bench"]["options"]["bench"] == "locoman_solo" and rows[0]["view"] == "truth"
    assert rows[0]["mode"] == "solo"
    assert rows[0]["locoman_bench_config"]["pool_dir"] == bed_cfg.pool_dir
    assert Path(made["bed"].pkg.path) == SEED_DIR.resolve()


GOOD = """
def _look(env):
    how = env.view.failure().get("class")
    near = env.view.obstacles(radius=0.6)
    touch = env.view.contacts()
    now = env.view.checks()
    env.note(f"{how} {len(near)} {touch['hands']} {now}")


def run(env):
    _look(env)
    env.me.arms_home()
    env.me.walk_to(env.view.goal(), speed=env.K.get("walk_speed", 0.3))
    env.me.reach("both", env.view.target())
    env.me.grip("both")
    env.blocks.resample()
    env.mark("lifted")
    return {"ok": True}
"""

BAD = {
    "R4": ["judge = 1\n", "import mujoco\n", "f = open('/tmp/x')\n", "seed = 3\n", "snapshot = env.t\n"],
    "R5": ["import scipy\n"],
    "R6": ["z = getattr(env, 'me')\n"],
    "R8": ["from locomani.locoman import solo\n"],
    "R9": ["v = env.view._contacts\n", "u = env.view._failure\n"],
    "R10": ["env.handback('done')\n", "env.step(None)\n", "q = env.view.snapshot_of\n", "env.view.tracker()\n"],
}  # fmt: skip


def cand(tmp_path, text):
    d = tmp_path / "cand"
    shutil.copytree(SEED_DIR, d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    (d / "skill.py").write_text(text)
    return d


def test_the_guard_passes_the_seed_and_a_package_on_the_solo_facade(tmp_path):
    from locomani.locoman.solo.facade import SoloFacade, SoloView
    from locomani.locoman.teacher.motor import LocomanMotor

    assert G.selftest() == "selftest ok" and G.check(SEED_DIR, SEED_DIR)["ok"]
    seed = (SEED_DIR / "skill.py").read_text()
    res = G.check(SEED_DIR, cand(tmp_path, seed.replace("def run(env):", GOOD.strip() + "\n\n\ndef _old_run(env):")))
    assert res["ok"], res["violations"]
    assert "handback" not in G.ENV_API and not hasattr(SoloFacade, "handback")
    assert all(callable(getattr(LocomanMotor, n, None)) for n in G.SUB_API["me"]) and len(G.SUB_API["me"]) == 10
    assert all(callable(getattr(SoloView, n, None)) for n in G.SUB_API["view"])
    assert {"obstacles", "contacts", "checks", "failure"} <= set(G.SUB_API["view"])


@pytest.mark.parametrize("rule,line", [(r, x) for r, xs in BAD.items() for x in xs])
def test_bad_packages_are_refused(tmp_path, rule, line):
    res = G.check(SEED_DIR, cand(tmp_path, (SEED_DIR / "skill.py").read_text() + "\n" + line))
    assert not res["ok"] and any(v.startswith(rule + " ") for v in res["violations"]), res["violations"]


def test_the_guard_runs_isolated_as_the_loop_runs_it(tmp_path):
    g = Path(G.__file__)
    ok = subprocess.run([sys.executable, "-I", str(g), str(SEED_DIR), str(SEED_DIR)], capture_output=True, text=True)
    assert ok.returncode == 0 and json.loads(ok.stdout)["ok"]
    bad = cand(tmp_path, (SEED_DIR / "skill.py").read_text() + "\nenv.handback('x')\n")
    r = subprocess.run([sys.executable, "-I", str(g), str(SEED_DIR), str(bad)], capture_output=True, text=True)
    assert r.returncode == 1 and json.loads(r.stdout)["violations"][0].startswith("R10")
