"""Episode judges: `OfficialJudge` (the official LocoMan checker), `PlacedJudge` (the official checker, then the object
physically placed) and `StubJudge` (the stub scene's tasks).

Both follow the legacy `coevodagger/runtime_bridge.py::OfficialJudge`: construct with the env after `reset`, call
`update(env)` after every `env.step`, read `stop` (None while running, else "success", "task_failure",
"robot_fell" or "timeout") and `stop_step`; `clone()` copies the judge for a snapshot and `summary()` is the
episode record. A fall is the pelvis below 0.40 m or its z axis below 0.25 (cos ~75.5 deg) for 25 consecutive ticks,
unless the checker detects falls itself.

The official checker comes from `<official_root>/eval/sync_eval_mujoco_gr00t/scoring.py` (`checker_for(task)`),
imported lazily under a private package name (`g1.official_module`); building one needs the real task scene.
`checker_for` builds its classes inside the function, which pickle cannot name, so a pickled `OfficialJudge` (a pool
root's snapshot) keeps the checker's state only: the unpickled judge rebuilds the checker on the env's model at its
next `update` and puts the state back, with the checker's context (model, initial data) taken from the rebuilt one.

`PlacedJudge` exists because the official success of the placement tasks is lenient: BC1's hand truck counts the first
supporting contact (a box still flying at 2 m/s), BC3's shelf a box still in the hands with its footprint overlapping the
shelf. Its success needs the official success and then, on every placement predicate of the checker's final goal,
`PLACED_HOLD_TICKS` consecutive ticks of: the predicate's own condition, a supporting contact with the region's support
geoms (the official `supporting_contact`), the object's centre over the region's footprint (the checker's tolerance), no
contact with the robot (unless the predicate does not ask for a release), a speed relative to the region's body below
the checker's `max_speed` (finite difference over one tick), and the object standing as it should (`_upright`): its z
axis within ~45 deg of its initial one, or the object flat on another of its faces (BC6's box leaves the floor on one
face and is set on the table on another; a box leaning on something is neither).
Between the official success and its own it is `settling`: a box set down below where it started looks like a dropped one
to the physical monitor, so the student's run after a handback is not stopped on a physical alert then (handback.py).
`make_judge(env, kind)` builds the judge of a kind of JUDGES.
"""

from __future__ import annotations

import copy
import io
import pickle
import sys
from typing import Any

import numpy as np

from locomani.locoman import g1, stub_scene

FALL_Z = 0.40
FALL_UP_Z = 0.25
FALL_TICKS = 25
STOPS = ("success", "task_failure", "robot_fell", "timeout")
JUDGES = ("official", "placed")  # make_judge's kinds
PLACED_HOLD_TICKS = 50  # PlacedJudge: 1 s of the placed checks at 50 Hz
UPRIGHT_COS = 0.7  # PlacedJudge: the object's z axis within ~45 deg of its initial one, or
FACE_COS = 0.9  # ... one of its body axes within ~25 deg of the region's up: it lies flat on another face
TICK_S = 0.02


class _JudgeBase:
    checker: Any

    def __init__(self, env) -> None:
        self.falls = 0
        self.stop: str | None = None
        self.stop_step: int | None = None
        self.r: dict[str, Any] = {}

    @property
    def settling(self) -> bool:
        """The task's own check has passed and the judge still waits (PlacedJudge's hold); never for the other judges."""
        return False

    @property
    def completed_steps(self) -> int:
        return int(self.r.get("completed_steps", 0))

    @property
    def total_steps(self) -> int:
        return int(self.r.get("total_steps", 1))

    def _evaluate(self, env) -> dict:
        raise NotImplementedError

    def _succeeded(self, env, r: dict) -> bool:
        """Whether this tick ends the episode in success (called every tick after the first unless it failed)."""
        return bool(r.get("success"))

    def placements(self, env) -> list:
        """The task's predicates that place an object in a region (`placements`); none for a task without one."""
        return []

    def update(self, env) -> None:
        if self.stop is not None:
            return
        d = env.mjData
        r = self.r = self._evaluate(env)
        if env.step_50hz == 0:
            return
        fell = (not getattr(self.checker, "handles_fall_detection", False)) and (
            float(d.xpos[env._pelvis_id, 2]) < FALL_Z or float(d.xmat[env._pelvis_id, 8]) < FALL_UP_Z
        )
        self.falls = (self.falls + 1) if fell else 0
        if r.get("failure"):
            self.stop = "task_failure"
        elif self._succeeded(env, r):
            self.stop = "success"
        elif self.falls >= FALL_TICKS:
            self.stop = "robot_fell"
        elif env.step_50hz >= int(env.spec["max_steps_50hz"]):
            self.stop = "timeout"
        if self.stop is not None:
            self.stop_step = int(env.step_50hz)

    def clone(self):
        return copy.deepcopy(self)

    def summary(self) -> dict[str, Any]:
        return {
            "official_success": self.stop == "success",
            "official_stop": self.stop or "v5_fall_cutoff",
            "official_step": self.stop_step,
            "official_score": float(self.r.get("score", 0.0)),
            "official_max": float(self.r.get("max_score", 1.0)),
            "official_norm_score": float(self.r.get("normalized_score", 0.0)),
            "completed_steps": self.completed_steps,
            "total_steps": self.total_steps,
            "stages": self.r.get("step_results", []),
            "initial_goal": bool(self.r.get("initial_goal_satisfied", False)),
        }


def _new_checker(env):
    scoring = g1.official_module(env.cfg.path("official_root"), "sync_eval_mujoco_gr00t.scoring")
    return scoring.checker_for(env.task_id)(env.mjModel, hold_seconds=0.0)


def _shared(checker) -> dict:
    """The checker itself and its context's model-bound objects: pickled by name, taken from the rebuilt checker."""
    ctx = getattr(checker, "ctx", None)
    out = {
        "checker": checker,
        "ctx": ctx,
        "model": getattr(ctx, "model", None),
        "initial": getattr(ctx, "initial", None),
    }
    return {k: v for k, v in out.items() if v is not None}


class _CheckerPickler(pickle.Pickler):
    def __init__(self, file, shared: dict) -> None:
        super().__init__(file, protocol=pickle.HIGHEST_PROTOCOL)
        self._names = {id(obj): name for name, obj in shared.items()}

    def persistent_id(self, obj):
        return self._names.get(id(obj))


class _CheckerUnpickler(pickle.Unpickler):
    """Resolves the shared names to the rebuilt checker's objects and the official modules to this process's name."""

    def __init__(self, file, shared: dict, package: str) -> None:
        super().__init__(file)
        self._shared, self._package = shared, package

    def persistent_load(self, pid):
        if pid not in self._shared:
            raise pickle.UnpicklingError(f"the rebuilt checker has no {pid!r}")
        return self._shared[pid]

    def find_class(self, module, name):
        head, dot, rest = module.partition(".")
        if head.startswith(g1.OFFICIAL_PACKAGE_PREFIX):  # the official root may sit elsewhere now
            module = self._package + dot + rest
        return super().find_class(module, name)


def dump_checker_state(checker) -> bytes:
    """The checker's attributes, pickled with its context's model-bound objects as names."""
    buf = io.BytesIO()
    _CheckerPickler(buf, _shared(checker)).dump(dict(checker.__dict__))
    return buf.getvalue()


def load_checker_state(checker, data: bytes, package: str) -> None:
    """Replace a freshly built checker's attributes with saved ones (`dump_checker_state`), in place."""
    state = _CheckerUnpickler(io.BytesIO(data), _shared(checker), package).load()
    checker.__dict__.clear()
    checker.__dict__.update(state)


class OfficialJudge(_JudgeBase):
    """The official LocoMan checker with `hold_seconds=0`, the 25-tick fall rule and the task deadline."""

    def __init__(self, env) -> None:
        super().__init__(env)
        self.task_id = env.task_id
        self.checker = _new_checker(env)
        self._saved: bytes | None = None  # the checker's state while unpickled and not yet rebuilt
        self.update(env)

    def _evaluate(self, env) -> dict:
        if self.checker is None:
            self._rebuild(env)
        return self.checker.evaluate(env.mjData, env.step_50hz * 0.02)

    def placements(self, env) -> list:
        if self.checker is None:  # unpickled at a root and not evaluated yet
            self._rebuild(env)
        return placements(self.checker)

    def _rebuild(self, env) -> None:
        if env.task_id != self.task_id:
            raise ValueError(f"a judge of {self.task_id} cannot judge {env.task_id}")
        checker = _new_checker(env)
        if self._saved is not None:
            load_checker_state(checker, self._saved, g1.official_package_name(env.cfg.path("official_root")))
        self.checker, self._saved = checker, None

    def clone(self) -> OfficialJudge:
        # the checker's context holds the model; share it instead of copying it
        ctx = getattr(self.checker, "ctx", None)
        memo = {id(ctx): ctx} if ctx is not None else {}
        return copy.deepcopy(self, memo=memo)

    def __deepcopy__(self, memo) -> OfficialJudge:
        new = object.__new__(type(self))  # copy the attributes as they are, not through __getstate__
        memo[id(self)] = new
        new.__dict__.update(copy.deepcopy(self.__dict__, memo))
        return new

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        if state["checker"] is not None:
            state["_saved"] = dump_checker_state(state["checker"])
            state["checker"] = None
        return state


def _primitives(predicate):
    """The official module that defines the predicate's Placement base: its `supporting_contact` and `contact`."""
    for cls in type(predicate).__mro__:
        mod = sys.modules.get(cls.__module__)
        if mod is not None and hasattr(mod, "supporting_contact") and hasattr(mod, "contact"):
            return mod
    raise TypeError(f"{type(predicate).__name__}: no official primitives module among its bases")


def placements(checker) -> list:
    """The checker's final predicates that place an object in a region (`object`, `region`, `ctx`)."""
    return [p for p in getattr(checker, "final", ()) if all(hasattr(p, a) for a in ("object", "region", "ctx"))]


def _polygon(normals, offsets, center, reach: float = 5.0) -> np.ndarray:
    """Corners (counter-clockwise, (n, 2)) of the convex area `normals @ p <= offsets`, cut to a square of half side
    `reach` around `center`."""
    poly = [
        np.asarray(center, dtype=np.float64) + reach * np.array(c)
        for c in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    ]
    for n, b in zip(np.asarray(normals, dtype=np.float64), np.asarray(offsets, dtype=np.float64), strict=True):
        kept = []
        for i, a in enumerate(poly):
            c = poly[(i + 1) % len(poly)]
            da, dc = float(n @ a - b), float(n @ c - b)
            if da <= 0.0:
                kept.append(a)
            if da * dc < 0.0:
                kept.append(a + (c - a) * (da / (da - dc)))
        poly = kept
    return np.array(poly, dtype=np.float64).reshape(-1, 2)


def region_surface(data, predicate) -> dict:
    """Where a placement predicate wants its object, in the world frame now: `name` of the region's body, `center` of
    its surface, `up` (unit normal), `corners` ((n, 3), counter-clockwise from above: PlacedJudge wants the object's
    centre inside), `ceiling` (m of free height above the surface, None: open) and `release` (whether the robot has
    to let go). A floor region has no outline: `center` and `corners` are None."""
    region, model = predicate.region, predicate.ctx.model
    origin, rot = (np.array(v, dtype=np.float64) for v in region.frame(data))
    height, top = float(region.height), getattr(region, "top", None)

    def world(xy) -> np.ndarray:
        return origin + rot @ np.array([float(xy[0]), float(xy[1]), height])

    out = dict(name=model.body(int(region.body)).name, center=None, up=rot[:, 2].copy(), corners=None,
               ceiling=None if top is None else float(top) - height, release=bool(getattr(predicate, "release", True)))  # fmt: skip
    if not getattr(region, "floor", False) and len(region.normals):
        out["center"] = world(region.center)
        out["corners"] = np.array([world(p) for p in _polygon(region.normals, region.offsets, region.center)])
    return out


def resting_shift(data, predicate) -> np.ndarray | None:
    """The world translation that rests a placement predicate's object, turned as it is now, in the middle of its
    region: the middle of its bounding box (what PlacedJudge's `centered` looks at) over the surface's centre, its
    lowest point at the surface's height. None for a floor region."""
    region = predicate.region
    if getattr(region, "floor", False) or not len(region.normals):
        return None
    points = region.local(data, getattr(predicate, "shape", predicate.object))
    low, mid = points.min(0), (points.min(0) + points.max(0)) / 2
    move = np.array([region.center[0] - mid[0], region.center[1] - mid[1], float(region.height) - low[2]])
    return np.array(region.frame(data)[1], dtype=np.float64) @ move


def _upright(now, start, up) -> bool:
    """Whether a placed object stands as it should, from its rotation `now`, the one it started with and the region's
    `up`: its z axis within ~45 deg of its initial one, or flat on another face, one body axis within ~25 deg of `up`.
    The second holds only for an object whose body axes are its faces' normals (one was vertical at the start)."""
    if float(now[:, 2] @ start[:, 2]) >= UPRIGHT_COS:
        return True
    boxlike = float(np.max(np.abs(start[2, :]))) >= FACE_COS
    return boxlike and float(np.max(np.abs(now.T @ np.asarray(up, dtype=np.float64)))) >= FACE_COS


def placed_checks(data, predicate, elapsed: float, prev_rel) -> tuple[dict, np.ndarray]:
    """One placement predicate's checks on `data` (PlacedJudge's, module doc) and the object's position relative to the
    region's body, the next tick's `prev_rel` (None: no speed yet, `still` is False)."""
    prim, region, ctx = _primitives(predicate), predicate.region, predicate.ctx
    tol, body = float(ctx.tolerance), int(predicate.object.body)
    rel = np.array(data.xpos[body] - data.xpos[int(region.body)], dtype=np.float64)
    speed = float("inf") if prev_rel is None else float(np.linalg.norm(rel - prev_rel)) / TICK_S
    points = region.local(data, getattr(predicate, "shape", predicate.object))
    center = (points.min(0) + points.max(0)) / 2
    up = region.frame(data)[1][:, 2]
    rot_now = np.asarray(data.xmat[body]).reshape(3, 3)
    rot_start = np.asarray(ctx.initial.xmat[body]).reshape(3, 3)
    released = not prim.contact(data, predicate.object.geoms, ctx.robot)
    checks = dict(
        valid=bool(predicate.evaluate(data, elapsed)[0]),
        supported=bool(prim.supporting_contact(data, predicate.object.geoms, region.supports, up, tol)),
        centered=bool(np.all(center[:2] @ np.asarray(region.normals).T <= np.asarray(region.offsets) + tol)),
        released=bool(released or not getattr(predicate, "release", True)),
        still=speed < float(ctx.max_speed),
        upright=_upright(rot_now, rot_start, up),
    )
    return checks, rel


class PlacedJudge(OfficialJudge):
    """`OfficialJudge` whose success also needs the object physically placed for PLACED_HOLD_TICKS ticks (module doc).
    A checker without placement predicates: the official success alone."""

    def __init__(self, env) -> None:
        self.official_done = False  # the official success seen (it latches in the official checkers too)
        self.placed_ticks = 0
        self.checks: list[dict] = []  # the last tick's placed_checks, one per placement predicate
        self._prev: list | None = None
        super().__init__(env)

    @property
    def settling(self) -> bool:
        return self.official_done and self.stop is None

    def _succeeded(self, env, r: dict) -> bool:
        self.official_done |= bool(r.get("success"))
        preds = placements(self.checker)
        if not preds:
            return self.official_done
        prev = self._prev if self._prev is not None and len(self._prev) == len(preds) else [None] * len(preds)
        out = [placed_checks(env.mjData, p, env.step_50hz * TICK_S, q) for p, q in zip(preds, prev, strict=True)]
        self.checks = [c for c, _ in out]
        self._prev = [rel for _, rel in out]
        placed = self.official_done and all(all(c.values()) for c in self.checks)
        self.placed_ticks = self.placed_ticks + 1 if placed else 0
        return self.placed_ticks >= PLACED_HOLD_TICKS

    def summary(self) -> dict[str, Any]:
        return dict(super().summary(), judge="placed", official_done=self.official_done,
                    placed_ticks=self.placed_ticks, placed_checks=list(self.checks))  # fmt: skip


class _StubChecker:
    """The stub tasks as an official-style checker: two stages for lift_box (box raised 3 cm, then held 10 cm)."""

    handles_fall_detection = False
    RAISED = 0.03

    def __init__(self, env) -> None:
        self.task_id = env.task_id
        self.scene = env.stub
        self.box = env._bid(stub_scene.BOX_BODY)
        self.box_init_z = float(env.mjData.xpos[self.box, 2])
        self.hold = 0
        self.raised = False

    def evaluate(self, env) -> dict:
        cond, req, metrics = stub_scene.task_condition(
            self.task_id, self.scene, env.mjData, self.box, self.box_init_z, env.step_50hz
        )
        self.hold = self.hold + 1 if cond else 0
        success = self.hold >= req
        if self.task_id == "Stub/lift_box":
            self.raised |= float(env.mjData.xpos[self.box, 2]) - self.box_init_z >= self.RAISED
            steps = [{"name": "raise", "done": self.raised}, {"name": "hold", "done": success}]
        else:
            steps = [{"name": "stand", "done": success}]
        done = sum(s["done"] for s in steps)
        return {
            "success": success,
            "failure": False,
            "completed_steps": done,
            "total_steps": len(steps),
            "score": float(done),
            "max_score": float(len(steps)),
            "normalized_score": done / len(steps),
            "step_results": steps,
            "initial_goal_satisfied": False,
            **metrics,
        }


class StubJudge(_JudgeBase):
    """`OfficialJudge`'s interface and stop rules on the stub scene's tasks."""

    def __init__(self, env) -> None:
        super().__init__(env)
        if env.split != "stub":
            raise ValueError("StubJudge judges split='stub' envs only")
        self.checker = _StubChecker(env)
        self.update(env)

    def _evaluate(self, env) -> dict:
        return self.checker.evaluate(env)


def judge_class(env):
    """The judge class for an env: StubJudge on the stub split, OfficialJudge otherwise."""
    return StubJudge if env.split == "stub" else OfficialJudge


def make_judge(env, kind: str = "official"):
    """The judge of `kind` (JUDGES) on an env after its reset: "official" is judge_class's; "placed" PlacedJudge, which
    the stub split refuses (its tasks place nothing)."""
    if kind not in JUDGES:
        raise ValueError(f"judge {kind!r}: one of {JUDGES}")
    if kind == "placed":
        if env.split == "stub":
            raise ValueError("judge=placed: the stub tasks place nothing; use it on train_raw")
        return PlacedJudge(env)
    return judge_class(env)(env)
