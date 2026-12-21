"""The failure pools of the LocoMan bed: student failures found ahead of time, one takeover root each.

    python -m locomani.bench.locoman pools --task bc1 --pool P --count 20 [--set k=v ...] [--dry-run]

A pool is (task key, letter): the entries `first ..` of config.POOLS[letter] in the order they were found. A build walks
the pool's deterministic candidates (a scene, a repetition, a policy seed), runs the student from reset with that seed
(the teacher's `find_root`: deterministic noise, the takeover root chosen by `select_takeover_root`), keeps only the
failures and appends them; a later build continues where the last one stopped (`meta.json` holds the next candidate).
The episodes are judged by the run's `judge` ("official", or "placed": PlacedJudge, the object placed and at rest); the
root's snapshot carries that judge, so every later episode from the root is judged the same way.

A failure is kept only when it is the student's own and not a matter of its noise: the student is run on from the root
`root_reruns` times (2), with no teacher tick and a noise stream of its own each time (`student_rerun`), and a root from
which it succeeds once is dropped ("flaky"). 2026-12-17, before this check: from 8 of 30 roots the student succeeded
after a handback with no teacher tick, so a package that did nothing useful scored about 27 %.
A task of config.PERTURBED_START (BC6) starts every candidate at a perturbed stance: the official suite's offsets,
`manifest.stance_perturbation(scene, pert_seed=rep + 1)`, so a scene's repetitions stand at different offsets. An episode
restores the root's snapshot, which holds the stance; the offset is in the entry for the record.

Disjoint by construction, twice:
    scenes  the task's train_raw scenes are sorted by a hash (`manifest.seed(SCENE_TAG, task, split, scene)`) and dealt
            round robin to P, A, S: no scene is in two pools (the stub split has one scene, shared)
    seeds   candidate i of a pool uses scene part[i % len(part)], repetition i // len(part) and the policy seed
            `manifest.seed(POOL_TAG, task, split, letter, scene, repetition)`: the letter is hashed in

On disk (`LocomanBenchConfig.pool_dir`, outside git):
    <pool_dir>/<split>/<key>/<letter>/meta.json       the task, split, student, the student's cadence (`exec_steps`
                                                       of the LocomanConfig), the start (nominal or perturbed), the
                                                       judge, the reruns per root, the candidates walked, the next
                                                       one, the roots dropped as flaky
    <pool_dir>/<split>/<key>/<letter>/entries.jsonl   one line per entry: key, letter, n, task, split, scene_idx, rep,
                                                       ep_seed, start, stance_offset, tick, student, student_outcome,
                                                       student_steps, judge, reruns, sha
    <pool_dir>/<split>/<key>/<letter>/roots/<n>.pkl   the pickled `Root` (its snapshot restores the takeover state)

The split "eval_official" is refused before a candidate is walked (and again by `run.make_env`). A pool built at one
student cadence is refused, for building on and for loading roots, by a run whose LocomanConfig has another (a meta
without `exec_steps` was built at 10); so is a pool built with another start than PERTURBED_START gives its task now (a
meta without `start` started nominal), and a pool built under another judge (a meta without `judge`: "official"). A
build also refuses a pool whose roots were checked by another number of reruns (a meta without `root_reruns`: 0).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pickle
import time
from pathlib import Path

from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman.config import KINDS, PERTURBED_START, POOL_TAG, POOLS, SCENE_TAG, TASKS, LocomanBenchConfig

SCHEMA = 1
LEGACY_EXEC_STEPS = 10  # the cadence of a pool whose meta predates `exec_steps`
LEGACY_START = "nominal"  # the start of a pool whose meta predates `start`
LEGACY_JUDGE = "official"  # the judge of a pool whose meta predates `judge`
LEGACY_RERUNS = 0  # the student reruns per root of a pool whose meta predates `root_reruns`
RERUN_TAG = "locoman_rsi_rerun"  # the tag of a rerun's episode seed (student_rerun)


def start_of(key: str) -> str:
    """How the task's pool candidates start: "perturbed" for a task of PERTURBED_START, else "nominal"."""
    return "perturbed" if key in PERTURBED_START else "nominal"


def scene_partition(key: str, split: str) -> dict[str, list[int]]:
    """{letter: the task's scenes of that pool}: disjoint on train_raw; the stub's one scene is every pool's."""
    from locomani.locoman import manifest

    task = TASKS[key]
    scenes = manifest.scenes(task, EP.refuse_split(split))
    if split == "stub":
        return {letter: list(scenes) for letter in KINDS}
    order = sorted(scenes, key=lambda s: (manifest.seed(SCENE_TAG, task, split, s), s))
    return {letter: order[i :: len(KINDS)] for i, letter in enumerate(KINDS)}


def candidate(key: str, letter: str, split: str, i: int, part: list[int] | None = None) -> dict:
    """Candidate i of a pool: {cand, scene_idx, rep, ep_seed, stance_offset}; the offset [dx, dy, dyaw_deg] for a task
    of PERTURBED_START, else None (the scene's recorded stance)."""
    from locomani.locoman import manifest

    part = scene_partition(key, split)[letter] if part is None else part
    if not part:
        raise EP.EpisodeRefused(f"{key}: the pool {letter} has no scene on {split}")
    scene, rep = part[i % len(part)], i // len(part)
    offset = list(manifest.stance_perturbation(scene, pert_seed=rep + 1)) if start_of(key) == "perturbed" else None
    return dict(
        cand=i,
        scene_idx=scene,
        rep=rep,
        ep_seed=manifest.seed(POOL_TAG, TASKS[key], split, letter, scene, rep),
        stance_offset=offset,
    )


class PoolStore:
    """The files of one pool (task key, letter) of the run's split."""

    def __init__(self, cfg: LocomanBenchConfig, key: str, letter: str):
        if key not in TASKS or letter not in POOLS:
            raise EP.EpisodeRefused(f"no pool {key}/{letter}")
        self.cfg, self.key, self.letter, self.split = cfg, key, letter, EP.refuse_split(cfg.split())
        self.dir = cfg.pool_root() / self.split / key / letter

    @property
    def meta_path(self) -> Path:
        return self.dir / "meta.json"

    @property
    def entries_path(self) -> Path:
        return self.dir / "entries.jsonl"

    def meta(self) -> dict:
        return json.loads(self.meta_path.read_text()) if self.meta_path.is_file() else {}

    def cadence_problem(self) -> str | None:
        """Why this run may not use the pool: it was built at another student cadence; None when it may."""
        meta = self.meta()
        if not meta:
            return None
        built, now = int(meta.get("exec_steps", LEGACY_EXEC_STEPS)), int(self.cfg.locoman().exec_steps)
        if built == now:
            return None
        return f"{self.dir} was built at exec_steps {built}; this run's LocomanConfig has {now}"

    def start_problem(self) -> str | None:
        """Why this pool cannot be used with the start PERTURBED_START gives its task now, or None."""
        meta = self.meta()
        if not meta:
            return None
        built, now = str(meta.get("start", LEGACY_START)), start_of(self.key)
        if built == now:
            return None
        return f"{self.dir} was built with {built} starts; config.PERTURBED_START gives {self.key} {now} ones"

    def judge_problem(self) -> str | None:
        """Why this run may not use the pool: its roots carry another judge than the run's; None when it may."""
        meta = self.meta()
        if not meta:
            return None
        built, now = str(meta.get("judge", LEGACY_JUDGE)), str(self.cfg.judge)
        if built == now:
            return None
        return f"{self.dir} was built under judge={built} (its roots carry that judge); this run has judge={now}"

    def reruns_problem(self) -> str | None:
        """Why a build may not add to the pool: its roots were checked by another number of student reruns, or None."""
        meta = self.meta()
        if not meta:
            return None
        built, now = int(meta.get("root_reruns", LEGACY_RERUNS)), int(self.cfg.root_reruns)
        if built == now:
            return None
        return f"{self.dir} was built with {built} student reruns per root; this run has root_reruns={now}"

    def entries(self) -> list[dict]:
        if not self.entries_path.is_file():
            return []
        return [json.loads(x) for x in self.entries_path.read_text().splitlines() if x.strip()]

    def entry(self, n: int) -> dict | None:
        return next((e for e in self.entries() if e.get("n") == n), None)

    def root_path(self, entry: dict) -> Path:
        return self.dir / "roots" / f"{int(entry['n'])}.pkl"

    def load_root(self, entry: dict):
        """The entry's Root, after its file's sha256 matched the entry; its split refused if not a pool split."""
        if why := self.cadence_problem() or self.start_problem() or self.judge_problem():
            raise EP.EpisodeRefused(why)
        data = self.root_path(entry).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry.get("sha"):
            raise EP.EpisodeRefused(f"{self.key}/{self.letter}/{entry['n']}: the root file does not match its entry")
        root = pickle.loads(data)  # noqa: S301 - the bed's own file, checked against the entry's sha256 first
        EP.refuse_split(str(getattr(root, "split", None)), f"{self.key}/{self.letter}/{entry['n']}: the root's ")
        got = (root.task, int(root.scene_idx), int(root.ep_seed))
        want = (entry["task"], int(entry["scene_idx"]), int(entry["ep_seed"]))
        if got != want:
            raise EP.EpisodeRefused(f"{self.key}/{self.letter}/{entry['n']}: the root is {got}, the entry {want}")
        return root

    def add(self, root, cand: dict, walked: int) -> dict:
        """Append a found failure as the next entry; returns the entry."""
        EP.refuse_split(str(root.split), "a root's ")
        first, size = POOLS[self.letter]
        have = self.entries()
        n = first + len(have)
        if n >= first + size:
            raise EP.EpisodeRefused(f"the pool {self.key}/{self.letter} is full ({size} entries)")
        (self.dir / "roots").mkdir(parents=True, exist_ok=True)
        data = pickle.dumps(root, protocol=pickle.HIGHEST_PROTOCOL)
        entry = dict(
            key=self.key, letter=self.letter, n=n, task=TASKS[self.key], split=self.split, scene_idx=int(root.scene_idx),
            rep=int(cand["rep"]), cand=int(cand["cand"]), ep_seed=int(root.ep_seed), start=start_of(self.key),
            stance_offset=cand.get("stance_offset"), tick=int(root.tick),
            student=self.cfg.student_label(), student_outcome=str(root.student_outcome),
            student_steps=int(root.student_steps), judge=str(self.cfg.judge), reruns=int(self.cfg.root_reruns),
            sha=hashlib.sha256(data).hexdigest(), built=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )  # fmt: skip
        self.root_path(entry).write_bytes(data)
        with self.entries_path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")
        self.write_meta(walked)
        return entry

    def write_meta(self, walked: int, flaky: int = 0) -> None:
        """`flaky`: roots dropped by this step's reruns, added to the pool's count."""
        self.dir.mkdir(parents=True, exist_ok=True)
        meta = dict(schema=SCHEMA, key=self.key, task=TASKS[self.key], split=self.split, letter=self.letter,
                    student=self.cfg.student_label(), tag=POOL_TAG, next_candidate=int(walked),
                    entries=len(self.entries()), locoman_config=self.cfg.locoman_config or "",
                    exec_steps=int(self.cfg.locoman().exec_steps), start=start_of(self.key),
                    judge=str(self.cfg.judge), root_reruns=int(self.cfg.root_reruns),
                    flaky=int(self.meta().get("flaky", 0)) + int(flaky))  # fmt: skip
        self.meta_path.write_text(json.dumps(meta, indent=1))


def _hand_back(facade):
    facade.handback("student rerun")


def student_rerun(T, env, judge, policy, root, teacher_cfg, i: int) -> bool:
    """Whether the student alone succeeds from the root on rerun i: the teacher's `run_takeover` with a package that
    hands back at once (no teacher tick), on a copy of the root whose episode seed is `manifest.seed(root.ep_seed,
    RERUN_TAG, i)`, so every rerun draws its own diffusion noise. An error in the rerun raises."""
    from locomani.locoman import manifest

    again = dataclasses.replace(root, ep_seed=manifest.seed(int(root.ep_seed), RERUN_TAG, int(i)))
    res = T.run_takeover(env, judge, policy, _hand_back, again, teacher_cfg, mode="full")
    if res.error:
        raise RuntimeError(f"student rerun {i} of scene {root.scene_idx} seed {root.ep_seed}: {res.error}")
    return bool(res.success)


def _parts(cfg: LocomanBenchConfig, reruns: int, finder, open_env, student, make_judge, teacher_cfg, rerun):
    """`build`'s parts, those the caller did not inject taken from the run's own bed (the simulator side)."""
    if not (finder is None or open_env is None or student is None or make_judge is None or (rerun is None and reruns)):
        return finder, open_env, student, make_judge, teacher_cfg, rerun
    from locomani.bench.locoman import run as RUN

    bed = RUN.Bed(cfg, None)
    if finder is None or (rerun is None and reruns):
        teacher_cfg = bed.teacher_config() if teacher_cfg is None else teacher_cfg
    if finder is None:
        finder = bed.contract().find_root
    if rerun is None and reruns:
        T, tcfg = bed.contract(), teacher_cfg

        def rerun(env, judge, policy, root, i):
            return student_rerun(T, env, judge, policy, root, tcfg, i)

    return finder, open_env or bed.env_for, student or bed.student, make_judge or bed.judge, teacher_cfg, rerun


def build(cfg: LocomanBenchConfig, key: str, letter: str, count: int, *, finder=None, open_env=None, student=None,
          make_judge=None, teacher_cfg=None, rerun=None, dry_run: bool = False, log=print) -> dict:  # fmt: skip
    """Append up to `count` failures to the pool (key, letter). `finder(env, judge, policy, **kw)` is the teacher's find_root
    by default, `open_env(task, split, scene_idx)` a reset-able LocomanEnv, `student(env)` the run's student policy,
    `make_judge(env)` the judge built after the reset, `rerun(env, judge, policy, root, i)` whether the student alone
    succeeds from the root on rerun i (`student_rerun` by default; tests inject them). `dry_run`: the candidates it
    would walk first, no simulator. -> {added, walked, entries, flaky, ...}."""
    cfg.validate_scope()
    split = EP.refuse_split(cfg.split())
    if key not in TASKS:
        raise EP.EpisodeRefused(f"task key {key!r} is not one of {', '.join(TASKS)}")
    if letter not in POOLS:
        raise EP.EpisodeRefused(f"pool {letter!r}: one of {KINDS} (the eval_official scenes are never a pool)")
    if EP.split_of(key) != split:
        raise EP.EpisodeRefused(f"{key} is a {EP.split_of(key)} task; this build is stub={cfg.stub}")
    if count < 1:
        raise ValueError("count must be >= 1")
    store = PoolStore(cfg, key, letter)
    meta = store.meta()
    if meta and meta.get("student") != cfg.student_label():
        raise EP.EpisodeRefused(f"{store.dir} was built with the student {meta.get('student')!r}")
    if why := store.cadence_problem() or store.start_problem() or store.judge_problem() or store.reruns_problem():
        raise EP.EpisodeRefused(why)
    have = len(store.entries())
    first, size = POOLS[letter]
    count = min(count, size - have)
    part = scene_partition(key, split)[letter]
    start = int(meta.get("next_candidate", 0))
    budget = cfg.max_candidates or 20 * max(count, 1)
    out = dict(key=key, letter=letter, split=split, dir=str(store.dir), scenes=part, added=[], walked=0, entries=have,
               flaky=0)  # fmt: skip
    if dry_run:
        out["candidates"] = [candidate(key, letter, split, i, part) for i in range(start, start + max(count, 0))]
        return out
    if count <= 0:
        log(f"{key}/{letter}: full ({have} entries)")
        return out
    reruns = int(cfg.root_reruns)
    finder, open_env, student, make_judge, teacher_cfg, rerun = _parts(
        cfg, reruns, finder, open_env, student, make_judge, teacher_cfg, rerun
    )
    i = start
    while len(out["added"]) < count and out["walked"] < budget:
        c = candidate(key, letter, split, i, part)
        i += 1
        out["walked"] += 1
        env = open_env(TASKS[key], split, c["scene_idx"])
        if c["stance_offset"] is None:
            env.reset()
        else:
            env.reset(stance_offset_xy_yaw=tuple(c["stance_offset"]))
        judge, policy = make_judge(env), student(env)
        root = finder(env, judge, policy, task=TASKS[key], scene_idx=c["scene_idx"], split=split,
                      ep_seed=c["ep_seed"], risk=None, cfg=teacher_cfg)  # fmt: skip
        if root is None:  # the student succeeded from reset: not a failure
            store.write_meta(i)
            log(f"{key}/{letter} cand {c['cand']} scene {c['scene_idx']} rep {c['rep']}: student ok")
            continue
        won = next((k for k in range(reruns) if rerun(env, judge, policy, root, k)), None)
        if won is not None:  # the student alone succeeds from this root: its failure was its noise
            out["flaky"] += 1
            store.write_meta(i, flaky=1)
            log(f"{key}/{letter} cand {c['cand']} scene {c['scene_idx']} rep {c['rep']}: flaky, root tick {root.tick} "
                f"({root.student_outcome}): the student alone succeeded on rerun {won}")  # fmt: skip
            continue
        e = store.add(root, c, i)
        out["added"].append(e["n"])
        log(f"{key}/{letter}/{e['n']}: cand {c['cand']} scene {c['scene_idx']} rep {c['rep']} root tick {e['tick']} "
            f"({e['student_outcome']}){' stance ' + str(c['stance_offset']) if c['stance_offset'] else ''}")  # fmt: skip
    out["entries"] = len(store.entries())
    return out
