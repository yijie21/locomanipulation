"""run.py against a local fake of the teacher contract (TeacherConfig, run_takeover, the facade): the root is restored from
the pool, the package runs on the facade with its K, the row has the teacher's account, failures are rows, the round
writes one row per id with humanoidarena's exit codes. No simulator."""

import dataclasses
import json
import types
from pathlib import Path

import pytest

from locomani.bench.locoman import pools, run
from locomani.bench.locoman.config import SEED_DIR, TASKS, LocomanBenchConfig
from locomani.config_base import apply_overrides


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


@dataclasses.dataclass(frozen=True)
class FakeTeacherConfig:
    n_samples: int = 8
    max_teacher_ticks: int = 600
    exempt_tasks: tuple[str, ...] = ("Bimanual-Coordination/task2",)

    def with_overrides(self, overrides):
        return apply_overrides(self, overrides)


class Facade:
    """The contract's facade, recording what the package did: motion through `me` and `blocks` only."""

    def __init__(self, root):
        self.task, self.instruction, self.t, self.tick = root.task, "lift", 0.0, root.tick
        self.log, self.marks, self.notes, self.handed = [], {}, [], None
        self.me = types.SimpleNamespace(**{n: self._rec(n) for n in ("walk_to", "reach", "grip", "hold")})
        self.blocks = types.SimpleNamespace(resample=self._rec("resample"))
        self.view = types.SimpleNamespace(goal=lambda: [1.0, 0.0, 0.8], pelvis=lambda: [0.0, 0.0, 0.75])

    def _rec(self, name):
        def f(*a, **k):
            self.log.append(name)
            self.tick += 20

        return f

    def mark(self, name):
        self.marks[name] = self.tick

    def note(self, text):
        self.notes.append(text)

    def handback(self, reason):
        self.handed = (self.tick, reason)


def fake_teacher(succeed_if_acted=True):
    calls = []

    def run_takeover(env, judge, policy, run_package, root, cfg, *, mode="full"):
        calls.append(dict(env=env, judge=judge, policy=policy, root=root, cfg=cfg, mode=mode))
        f = Facade(root)
        error = None
        try:
            run_package(f)
        except Exception as e:  # noqa: BLE001 - the contract records the package's error
            error = f"{type(e).__name__}: {e}"
        ticks = f.tick - root.tick
        hb = f.handed[0] if f.handed else None
        ok = succeed_if_acted and ticks > 0 and error is None
        return types.SimpleNamespace(
            success=ok, outcome="success" if ok else "timeout", fell=False, takeover_tick=root.tick, handback_tick=hb,
            end_tick=root.tick + ticks + 300, tier="A" if hb is not None else ("B" if ticks else "none"),
            teacher_ticks=ticks, fallback_ticks=ticks // 4, sampled_ticks=ticks - ticks // 4,
            segments=[("sampled", root.tick, root.tick + ticks)] if ticks else [], marks=f.marks, notes=f.notes,
            alerts=[], screen={"learn_loss": 0.5} if ticks else None, actions=None, error=error,
            log=f.log, K_seen=None,
        )  # fmt: skip

    return types.SimpleNamespace(TeacherConfig=FakeTeacherConfig, run_takeover=run_takeover, calls=calls)


class Env:
    def __init__(self, cfg, task, split, scene_idx):
        self.task_id, self.split, self.scene_idx, self.resets, self.closed = task, split, scene_idx, 0, False

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed = True


SCRIPTED = '''"""A tiny scripted teacher: walk to the goal, reach, grip, hand back."""

K = dict(walk_speed=0.3, grip_hand="both")


def run(env):
    g = env.view.goal()
    env.me.walk_to(g, speed=env.K["walk_speed"])
    env.mark("at_goal")
    env.me.reach("left", g)
    env.me.grip(env.K["grip_hand"])
    env.note(f"speed {env.K['walk_speed']}")
    env.handback("gripped")
    return {"plan": "walk-reach-grip"}
'''


def package(tmp_path, text=None, name="pkg"):
    d = tmp_path / name
    d.mkdir()
    (d / "__init__.py").write_bytes((SEED_DIR / "__init__.py").read_bytes())
    (d / "skill.py").write_text(text if text is not None else (SEED_DIR / "skill.py").read_text())
    return run.load_package(d)


@pytest.fixture
def bed_cfg(tmp_path):
    c = LocomanBenchConfig(pool_dir=str(tmp_path / "pools"), stub=True, lock_file=str(tmp_path / "lock"),
                           teacher=("n_samples=4",))  # fmt: skip
    for letter, n in (("P", 3), ("A", 1)):
        store = pools.PoolStore(c, "stub_lift", letter)
        for i in range(n):
            store.add(
                Root(TASKS["stub_lift"], 0, "stub", 1000 + i, 150, {"s": i}, "timeout", 1000),
                dict(cand=i, rep=i),
                i + 1,
            )
    return c


def make_bed(c, pkg, teacher, **kw):
    envs = []

    def open_env(cfg, task, split, scene_idx):
        envs.append(Env(cfg, task, split, scene_idx))
        return envs[-1]

    bed = run.Bed(c, pkg, dict(view="truth"), teacher=teacher, open_env=open_env, make_judge=lambda env: "judge", **kw)
    bed._student = "student"
    return bed, envs


def test_the_empty_seed_hands_back_and_rescues_nothing(tmp_path, bed_cfg):
    T = fake_teacher()
    bed, envs = make_bed(bed_cfg, run.load_package(SEED_DIR), T)
    r = run.run(bed, "stub_lift/P/0", {})
    assert r["error"] is None and not r["success"] and r["why"] == "no_rescue" and not r["bench_success"]
    assert r["teacher"]["teacher_ticks"] == 0 and r["teacher"]["handback_tick"] == 150 and r["teacher"]["tier"] == "A"
    assert r["marks"] == {"takeover": 150, "handback": 150} and r["task"] == "Stub/lift_box"
    c = T.calls[0]
    assert c["root"].ep_seed == 1000 and c["root"].snapshot == {"s": 0} and c["mode"] == "full"
    assert c["judge"] == "judge" and c["policy"] == "student" and c["cfg"] == FakeTeacherConfig(n_samples=4)
    assert envs[0].split == "stub" and envs[0].resets == 1 and r["package"] == run.package_hash(bed.pkg)


def test_a_scripted_package_runs_on_the_facade_with_its_K(tmp_path, bed_cfg):
    T = fake_teacher()
    bed, envs = make_bed(bed_cfg, package(tmp_path, SCRIPTED), T)
    r = run.run(bed, "stub_lift/P/1", {"walk_speed": 0.5})
    assert r["error"] is None and r["success"] and r["bench_success"] and r["why"] == ""
    t = r["teacher"]
    assert (
        t["teacher_ticks"] == 60 and t["handback_tick"] == 210 and t["fallback_ticks"] == 15 and t["learn_loss"] == 0.5
    )
    assert r["marks"] == {"takeover": 150, "at_goal": 170, "handback": 210}
    assert r["flow"]["plan"] == "walk-reach-grip" and r["flow"]["notes"] == ["speed 0.5"]
    assert r["setting"] == {"walk_speed": 0.5} and r["student"]["ep_seed"] == 1001
    r2 = run.run(bed, "stub_lift/P/2", {"no_such_key": 1})  # apply_set refuses an unknown parameter: an error row
    assert r2["error"] and "unknown parameters" in r2["error"] and r2["why"] == "error"
    assert len(envs) == 1  # one scene: one environment for the round


def test_failures_are_rows_and_refusals_hold(tmp_path, bed_cfg):
    T = fake_teacher()
    bed, _ = make_bed(bed_cfg, package(tmp_path, "K = dict()\n\n\ndef run(env):\n    raise RuntimeError('boom')\n"), T)
    r = run.run(bed, "stub_lift/P/0", {})
    assert r["why"] == "error" and "boom" in r["error"] and not r["success"]
    for eid, why in (("stub_lift/A/100", "opens pool"), ("stub_lift/E/0", "eval_official"),
                     ("stub_lift/P/7", "no entry"), ("bad", "not <key>")):  # fmt: skip
        r = run.run(bed, eid, {})
        assert r["why"] == "error" and why in r["error"], (eid, r["error"])
    assert len(T.calls) == 1  # no refused id reached the teacher
    gate = dataclasses.replace(bed_cfg, pools="PA")
    bed2, _ = make_bed(gate, run.load_package(SEED_DIR), T)
    assert run.run(bed2, "stub_lift/A/100", {})["error"] is None


def test_a_root_of_another_split_never_reaches_an_environment(tmp_path, bed_cfg):
    T = fake_teacher()
    store = pools.PoolStore(bed_cfg, "stub_lift", "P")
    e = store.entry(0)
    import hashlib
    import pickle

    data = pickle.dumps(Root(TASKS["stub_lift"], 0, "eval_official", 1000, 150, None, "timeout", 1000))
    store.root_path(e).write_bytes(data)
    text = store.entries_path.read_text().replace(e["sha"], hashlib.sha256(data).hexdigest())
    store.entries_path.write_text(text)
    bed, envs = make_bed(bed_cfg, run.load_package(SEED_DIR), T)
    r = run.run(bed, "stub_lift/P/0", {})
    assert r["why"] == "error" and "official evaluation" in r["error"] and not envs and not T.calls


def test_run_round_writes_one_row_per_id(tmp_path, bed_cfg):
    T = fake_teacher()
    bed, envs = make_bed(bed_cfg, package(tmp_path, SCRIPTED), T)
    out = tmp_path / "u" / "rows_stub_lift.jsonl"
    assert run.run_round(bed, ["stub_lift/P/0", "stub_lift/P/1"], out, {}) == run.EXIT_OK
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["stub_lift/P/0", "stub_lift/P/1"] and all(r["success"] for r in rows)
    assert envs[0].closed and not bed.envs
    assert run.run_round(bed, ["stub_lift/P/0", "stub_lift/P/9"], out, {}) == run.EXIT_ROWS


def test_screen_mode_and_teacher_overrides_reach_the_contract(tmp_path, bed_cfg):
    T = fake_teacher()
    c = bed_cfg.with_overrides(["mode=screen", "teacher.max_teacher_ticks=50"])
    bed, _ = make_bed(c, run.load_package(SEED_DIR), T)
    run.run(bed, "stub_lift/P/0", {})
    assert T.calls[0]["mode"] == "screen"
    assert T.calls[0]["cfg"] == FakeTeacherConfig(n_samples=4, max_teacher_ticks=50)


def test_the_package_facade_adds_K_only():
    inner = types.SimpleNamespace(task="t", me="me", K={"x": 0})
    f = run.PackageFacade(inner, {"x": 1})
    assert f.K == {"x": 1} and f.task == "t" and f.me == "me"
    with pytest.raises(AttributeError):
        f.nothing  # noqa: B018
    assert Path(run.load_package(SEED_DIR).path) == SEED_DIR.resolve()


def test_a_teacher_module_without_the_contract_is_named_not_a_traceback(bed_cfg, monkeypatch):
    fake = types.ModuleType("fake_teacher")
    fake.TeacherConfig = object
    monkeypatch.setattr(run.importlib, "import_module", lambda name: fake)
    with pytest.raises(run.ContractMissing, match="find_root, run_takeover"):
        run.Bed(bed_cfg, None).contract()
