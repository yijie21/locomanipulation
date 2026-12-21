"""LocoMan bed knobs: the student, the teacher's run mode, the pools, the paths. Spec: docs/handoff/locoman-rsi-teacher-plan-20261215.md.

One frozen dataclass, parsed at the entry (`python -m locomani.bench.locoman run ... --set key=value`) and passed on; nothing in
the bed reads `os.environ` for a switch. `--set teacher.<field>=value` lands in `teacher` (TeacherConfig overrides, applied
and checked by run.py before an episode starts).

An episode of this bed is one student failure: a task key, a `train_raw` scene and a policy seed whose student rollout from
reset failed (for a task of PERTURBED_START, from reset at a perturbed stance). The failures are found ahead of time by
`pools.py` and stored in a pool file (outside git, under `pool_dir`): an id `<key>/<letter>/<n>` names entry n of the pool
`letter` of the task `key`.

    P  diagnostic   indices   0 ..  59   (the loop's diagnostic pool: P/0 .. P/<per_task - 1>)
    A  acceptance   indices 100 .. 159   (the gate; the loop draws a block at index >= bench_pools.OFFSET_FLOOR)
    S  sealed       indices 100 .. 159
    E  the official evaluation scenes (split "eval_official")   never a pool, never run

The pools are disjoint by construction twice over (pools.py): the task's train_raw scenes are dealt to P, A and S (a fixed
hash order, round robin), and every candidate's policy seed hashes the pool letter in (`manifest.seed(POOL_TAG, task, split,
letter, scene, rep)`). The stub split has one scene, so there the seed streams alone keep the pools apart.

The refusal of "eval_official" is in every layer: `validate_scope` (this file: the run's split is train_raw or stub only),
the CLI before anything starts, `episodes.check_id` (no letter E) and `episodes.resolve` (a pool entry whose split is not a
pool split), `pools.build` (refuses the split before a candidate is walked), `run.make_env` (before an environment is built)
and `run.run` (the restored root's own split). Tests: tests/test_locoman_bench_episodes.py, tests/test_locoman_bench_pools.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from locomani.config_base import apply_overrides, config_dump, config_from_dict, config_load, config_to_dict

SCHEMA_VERSION = 1

TASKS = {  # task key (no "/": ids are <key>/<letter>/<n>) -> the LocoMan task id
    "bc1": "Bimanual-Coordination/task1",
    "bc3": "Bimanual-Coordination/task3",
    "bc6": "Bimanual-Coordination/task6",
    "stub_lift": "Stub/lift_box",
    "stub_stand": "Stub/stand",
}
STUB_KEYS = ("stub_lift", "stub_stand")
POOLS = {  # letter -> (first index, entries per task); pools.py fills these, backend_bench.ADAPTERS["locoman"] mirrors them
    "P": (0, 60),
    "A": (100, 60),
    "S": (100, 60),
}
KINDS = "".join(POOLS)
# Tasks whose pool candidates start at a perturbed stance: `manifest.stance_perturbation(scene, pert_seed=rep + 1)`, the
# official perturbed suite's offsets (dx, dy m, dyaw deg). 2026-12-16, at exec_steps 40: the 70k student failed BC6 from
# the nominal stance 1 time in 40 on eval_official and 2 in 96 pool candidates on train_raw, from the perturbed stance
# 5 in 20; nominal starts would need about 3000 candidates per pool. BC1 and BC3 fail often enough from the nominal one.
PERTURBED_START = ("bc6",)
POOL_SPLITS = ("train_raw", "stub")  # where the failure pools come from
REFUSED_SPLITS = ("eval_official",)  # the official evaluation scenes: never a pool, never run by this bed
POOL_TAG = "locoman_rsi_pool"  # the policy seed stream's tag (pools.py)
SCENE_TAG = "locoman_rsi_scene"  # the scene deal's hash tag (pools.py)
MODES = ("full", "screen")
JUDGES = ("official", "placed")  # locomani.locoman.judge.JUDGES (kept import-free here)


def pool_size(letter: str) -> int:
    """The highest index + 1 of a pool (what backend_bench.ADAPTERS["locoman"]["pool_sizes"] holds)."""
    first, n = POOLS[letter]
    return first + n


@dataclass(frozen=True)
class LocomanBenchConfig:
    pools: str = "P"  # pools of KINDS this run may open (letters); E (eval_official) is never allowed
    stub: bool = False  # the stub scene (split "stub": stub_lift, stub_stand); False: train_raw (bc1, bc3, bc6)
    policy: str = "fake"  # the student: "fake" (FakePolicy, standing token + seeded noise) or a PolicyClient endpoint (Q10's shared GR00T server)
    student: str = ""  # a label naming the student behind `policy` (pools record it, a run refuses another); "" = derived for "fake"
    fake_noise: float = 0.02  # FakePolicy noise scale
    mode: str = field(default="full", metadata={"choices": MODES})  # "screen": the cheap level-1 run for drafts (Q10)
    pool_dir: str = "outputs/locoman_bench_pools"  # the pool files; relative = below the repository root; outside git
    locoman_config: str = ""  # a LocomanConfig JSON file; "" = its code defaults
    render: bool = False  # render the ego camera (a GR00T student reads it; FakePolicy does not)
    teacher: tuple[str, ...] = ()  # TeacherConfig overrides "field=value" (--set teacher.<field>=value)
    max_candidates: int = 0  # pools: candidates one build may walk before it stops; 0 = 20 x the entries asked for
    run_dir: str = ""  # the round's run directory (the loop sets it)
    lock_file: str = ""  # one LocoMan bed at a time on this machine; "" = <run_dir or tmp>/locoman.lock
    lock_wait_s: float = 3600.0
    seed_skills: str = ""  # package folder when --skills is not given; "" = the seed package inside this module
    # the episode judge of pools and harvest (locomani.locoman.judge.make_judge): "placed" is PlacedJudge. A pool root's
    # snapshot carries the judge it was found with: the pool records it and a run with another `judge` is refused
    judge: str = field(default="official", metadata={"choices": JUDGES})
    root_reruns: int = 2  # pools: student-alone reruns from a found root; one success drops the root as flaky (0: off)

    def split(self) -> str:
        """The split this run's pools come from: "stub" or "train_raw"; never "eval_official"."""
        return "stub" if self.stub else "train_raw"

    def student_label(self) -> str:
        if self.student:
            return self.student
        if self.policy == "fake":
            return f"fake-standing:{self.fake_noise:g}"
        raise ValueError(f"policy={self.policy!r}: set student=<label> naming the checkpoint behind the endpoint")

    def pool_root(self) -> Path:
        from locomani import paths

        p = Path(self.pool_dir).expanduser()
        return (p if p.is_absolute() else Path(paths.REPO) / p).resolve()

    def lock_path(self) -> str:
        import tempfile

        return self.lock_file or str(Path(self.run_dir or tempfile.gettempdir()) / "locoman.lock")

    def validate_scope(self) -> None:
        """Refuse a configuration that could open the official evaluation scenes or cannot run (raises ValueError)."""
        bad = sorted(set(self.pools) - set(KINDS))
        if bad or not self.pools:
            raise ValueError(
                f"pools {self.pools!r}: letters of {KINDS} only; E (the eval_official scenes) is never allowed"
            )
        if self.split() in REFUSED_SPLITS or self.split() not in POOL_SPLITS:
            raise ValueError(f"split {self.split()!r}: this bed runs {POOL_SPLITS} only")
        if self.policy != "fake":
            from locomani.locoman.policy import check_endpoint

            check_endpoint(self.policy)
            if not self.render:
                raise ValueError(f"policy={self.policy}: a GR00T student reads the ego camera, set render=true")
        self.student_label()
        if not self.pool_dir:
            raise ValueError("pool_dir is empty")
        from locomani import paths

        repo, root = Path(paths.REPO).resolve(), self.pool_root()
        if (root == repo or repo in root.parents) and not (
            root == repo / "outputs" or repo / "outputs" in root.parents
        ):
            raise ValueError(f"pool_dir {root}: inside the repository only below outputs/ (pools stay out of git)")
        if self.judge == "placed" and self.stub:
            raise ValueError("judge=placed: the stub tasks place nothing; it runs on train_raw only")
        if self.max_candidates < 0 or self.lock_wait_s < 0 or self.fake_noise < 0 or self.root_reruns < 0:
            raise ValueError("max_candidates, lock_wait_s, fake_noise and root_reruns are >= 0")
        for kv in self.teacher:
            if "=" not in kv:
                raise ValueError(f"teacher override {kv!r} is not field=value")

    def to_dict(self) -> dict:
        return config_to_dict(self, SCHEMA_VERSION)

    @classmethod
    def from_dict(cls, data: dict) -> LocomanBenchConfig:
        return config_from_dict(cls, data, SCHEMA_VERSION)

    @classmethod
    def load(cls, path) -> LocomanBenchConfig:
        return config_load(cls, path)

    def dump(self, path) -> None:
        config_dump(self, path)

    def with_overrides(self, overrides: list[str]) -> LocomanBenchConfig:
        """`key=value` overrides; `teacher.<field>=value` is appended to `teacher` (TeacherConfig is the teacher's)."""
        teacher = [kv.split(".", 1)[1] for kv in overrides if kv.startswith("teacher.")]
        rest = [kv for kv in overrides if not kv.startswith("teacher.")]
        out = apply_overrides(self, rest)
        # appended as items, not through a comma-joined string: a value may hold commas (a tuple field of TeacherConfig)
        return replace(out, teacher=(*out.teacher, *teacher)) if teacher else out

    def locoman(self):
        """The LocomanConfig this run uses."""
        from locomani.locoman.config import LocomanConfig

        return LocomanConfig.load(self.locoman_config) if self.locoman_config else LocomanConfig()


SEED_DIR = Path(__file__).resolve().parent / "seed"  # the empty seed skill package (Q23 A)
SCOPE = dict(
    target=("truth",),
    sensor=("none",),
    depth_noise=("none",),
    self_pose=("truth",),
    controller_root=("truth",),
    controller=("native",),
)  # the teacher reads simulator truth (Q3 A) and drives LocoMan's own SONIC planner + encoder


class ScopeError(ValueError):
    """A switch value outside what the LocoMan bed implements."""


def check_scope(options) -> None:
    """Refuse the switch values this bed does not implement, naming why."""
    why = {
        ("target", "perception"): "the teacher reads simulator truth (spec Q3 A: no SAM3, no VLM)",
        ("self_pose", "odometry"): "the teacher reads the pelvis from the simulator",
        ("controller_root", "odometry"): "SONIC reads the simulator's state",
        ("controller", "scalebfm"): "LocoMan's controller is SONIC v1.1 (planner + encoder), not ScaleBFM",
    }
    bad = []
    for axis, ok in SCOPE.items():
        got = getattr(options, axis)
        if got not in ok:
            bad.append(f"{axis}={got} -> {why.get((axis, got), 'not implemented')}")
    if bad:
        raise ScopeError(
            "the LocoMan bed runs target=truth self_pose=truth controller_root=truth controller=native: "
            + "; ".join(bad)
        )
