"""One LocoMan takeover episode, and one round of them: the root restored, the teacher package run, the row written.

The skill package (--skills: a folder with __init__.py and skill.py) is loaded by path under a unique module name
(`load_package`); nothing is put on sys.path. The teacher (`locomani.locoman.teacher`: TeacherConfig, find_root,
run_takeover) runs it on its facade; the bed only adds the package's parameters as `env.K` (`PackageFacade`).

    run(bed, eid, setting)   the id's pool entry (episodes.resolve) -> its root (pools.PoolStore.load_root: sha256, split)
                             -> an env of the root's scene (make_env: never eval_official) -> run_takeover -> judge.verdict
                             -> record.make_row. A failure is a row with `error`, not an exception.
    run_round(...)           every id of a round under the machine's one-LocoMan lock, one JSON row each to `out`;
                             humanoidarena's exit codes (0 every id has a row without an error, 1 not, 2 arguments, 3 stopped)
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import importlib
import importlib.util
import itertools
import json
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any

from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman import judge, pools, record
from locomani.bench.locoman.config import SEED_DIR, LocomanBenchConfig

EXIT_OK, EXIT_ROWS, EXIT_ARGS, EXIT_STOPPED = 0, 1, 2, 3  # humanoidarena.session's codes
PACKAGE_FILES = ("__init__.py", "skill.py")
TEACHER_MODULE = "locomani.locoman.teacher"
CONTRACT = ("TeacherConfig", "find_root", "run_takeover")  # what the bench calls of it


class ContractMissing(RuntimeError):
    """The teacher's module does not (yet) export the contract the bench runs."""


MAX_ENVS = 2  # environments kept open (one per scene); the oldest is closed
_COUNTER = itertools.count()


def load_package(path) -> ModuleType:
    """Load the skill package in folder `path` under a unique module name (two copies side by side do not clash)."""
    path = Path(path).resolve()
    missing = [f for f in PACKAGE_FILES if not (path / f).is_file()]
    if missing:
        raise FileNotFoundError(f"{path}: skill package files missing: {missing}")
    name = f"_locoman_skill_{next(_COUNTER)}"
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
        importlib.import_module(f"{name}.skill")
    except BaseException:
        for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[k]
        raise
    mod.path = path
    return mod


def package_hash(pkg: ModuleType) -> str:
    h = hashlib.sha256()
    for f in PACKAGE_FILES:
        h.update((Path(pkg.path) / f).read_bytes())
    return h.hexdigest()[:12]


class PackageFacade:
    """The teacher's facade with the package's parameters as `K`; every other name is the facade's own."""

    __slots__ = ("_facade", "K")

    def __init__(self, facade, K: dict):
        self._facade = facade
        self.K = dict(K)

    def __getattr__(self, name):
        return getattr(self._facade, name)


def package_runner(pkg: ModuleType, K: dict, flow: dict):
    """The callable run_takeover runs on its facade: the package's `run`, its return kept in `flow`."""

    def run_package(facade):
        out = pkg.run(PackageFacade(facade, K))
        if isinstance(out, dict):
            flow.update(out)
        return out

    return run_package


def make_env(cfg: LocomanBenchConfig, task: str, split: str, scene_idx: int):
    """A LocomanEnv of one pool scene. The official evaluation scenes are refused before anything is built."""
    EP.refuse_split(split, "make_env: ")
    if split != cfg.split():
        raise EP.EpisodeRefused(f"make_env: split {split!r}, the run's is {cfg.split()!r}")
    from locomani.locoman.env import LocomanEnv

    return LocomanEnv(cfg.locoman(), task, scene_idx=int(scene_idx), split=split, render=cfg.render)


def teacher_config(T, overrides) -> Any:
    """The teacher's TeacherConfig with the run's `teacher.<field>=value` overrides."""
    from locomani.config_base import apply_overrides

    tc = T.TeacherConfig()
    over = list(overrides or ())
    if not over:
        return tc
    return tc.with_overrides(over) if hasattr(tc, "with_overrides") else apply_overrides(tc, over)


@dataclasses.dataclass
class Bed:
    """One process's run context: the config, the package, the teacher, the student, the open environments."""

    cfg: LocomanBenchConfig
    pkg: ModuleType | None
    extra: dict = dataclasses.field(default_factory=dict)  # the fields every row carries (bench, locoman_bench_config)
    teacher: Any = None  # the teacher's module (TEACHER_MODULE); tests give a fake of its contract
    open_env: Any = None  # (cfg, task, split, scene_idx) -> env; default make_env
    make_judge: Any = None  # env -> the judge built on it after a reset; default judge.make_judge(env, cfg.judge)
    envs: dict = dataclasses.field(default_factory=dict)
    _student: Any = None
    _tcfg: Any = None

    def contract(self):
        if self.teacher is None:
            mod = importlib.import_module(TEACHER_MODULE)
            missing = [n for n in CONTRACT if not hasattr(mod, n)]
            if missing:
                raise ContractMissing(
                    f"{TEACHER_MODULE} has no {', '.join(missing)}: the teacher contract is not built"
                )
            self.teacher = mod
        return self.teacher

    def teacher_config(self):
        if self._tcfg is None:
            self._tcfg = teacher_config(self.contract(), self.cfg.teacher)
        return self._tcfg

    def env_for(self, task: str, split: str, scene_idx: int):
        key = (task, split, int(scene_idx))
        if key not in self.envs:
            while len(self.envs) >= MAX_ENVS:
                old = self.envs.pop(next(iter(self.envs)))
                getattr(old, "close", lambda: None)()
            self.envs[key] = (self.open_env or make_env)(self.cfg, task, split, scene_idx)
        return self.envs[key]

    def judge(self, env):
        if self.make_judge is not None:
            return self.make_judge(env)
        from locomani.locoman.judge import make_judge

        return make_judge(env, self.cfg.judge)

    def student(self, env):
        """The run's student: FakePolicy (the standing token with seeded noise) or a client of the shared GR00T server."""
        if self._student is None:
            from locomani.locoman import policy as P

            if self.cfg.policy == "fake":
                self._student = P.FakePolicy.standing(
                    env.sonic_ctrl, noise_scale=self.cfg.fake_noise, with_features=True
                )
            else:
                self._student = P.PolicyClient(self.cfg.policy)
        return self._student

    def close(self) -> None:
        for env in self.envs.values():
            getattr(env, "close", lambda: None)()
        self.envs.clear()


def run(bed: Bed, eid: str, setting: dict) -> dict:
    """One episode -> its row. A failure of the package, the teacher or the bed is a row with `error`, not an exception."""
    cfg = bed.cfg
    t0 = time.time()
    try:
        key, letter, n = EP.parse_id(eid)
    except EP.EpisodeRefused:
        key, letter, n = str(eid), "", -1
    base = record.row_fields(eid, key, letter, n)
    try:
        entry = EP.resolve(cfg, eid)
        K = bed.pkg.apply_set(setting, entry["task"])
        root = pools.PoolStore(cfg, key, letter).load_root(entry)
        env = bed.env_for(root.task, EP.refuse_split(str(root.split), "the root's "), root.scene_idx)
        env.reset()
        jd = bed.judge(env)
        T = bed.contract()
        flow: dict = {}
        res = T.run_takeover(env, jd, bed.student(env), package_runner(bed.pkg, K, flow), root, bed.teacher_config(),
                             mode=cfg.mode)  # fmt: skip
        verdict = judge.verdict(res)
        return record.make_row(base, res, verdict, entry, flow, time.time() - t0,
                               dict(bed.extra, package=package_hash(bed.pkg), setting=setting))  # fmt: skip
    except Exception:  # noqa: BLE001 - a row says what happened
        return record.error_row(base, traceback.format_exc(), time.time() - t0, dict(bed.extra, setting=setting))


class Lock:
    """One LocoMan bed at a time on this machine (an exclusive file lock, waiting up to `wait_s`)."""

    def __init__(self, path: str, wait_s: float):
        self.path, self.wait_s, self.fh = path, wait_s, None

    def __enter__(self):
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "w")
        t0 = time.time()
        while True:
            try:
                fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.time() - t0 > self.wait_s:
                    raise TimeoutError(f"another LocoMan bed holds {self.path}") from None
                time.sleep(2.0)

    def __exit__(self, *exc):
        if self.fh is not None:
            fcntl.flock(self.fh, fcntl.LOCK_UN)
            self.fh.close()


def run_round(bed: Bed, ids: list[str], out: Path, setting: dict) -> int:
    """Run every id; one JSON row per id to `out`. -> EXIT_OK when every id has a row without an error, else EXIT_ROWS."""
    rows = []
    out = Path(out)
    with Lock(bed.cfg.lock_path(), bed.cfg.lock_wait_s):
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            for eid in ids:
                row = run(bed, eid, setting)
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                t = row["teacher"]
                print(f"{eid}: success={row['success']} bench={row['bench_success']} why={row['why'] or '-'} "
                      f"tier={t['tier']} takeover={t['takeover_tick']} handback={t['handback_tick']} "
                      f"steps={row['steps']} {row['wall_s']}s", file=sys.stderr)  # fmt: skip
        bed.close()
    print(json.dumps(record.summary(rows)), file=sys.stderr)
    return EXIT_OK if rows and all(r["error"] is None for r in rows) else EXIT_ROWS


__all__ = ["Bed", "load_package", "make_env", "run", "run_round", "SEED_DIR"]
