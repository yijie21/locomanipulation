"""Episode judges: `OfficialJudge` (the official LocoMan checker) and `StubJudge` (the stub scene's tasks).

Both follow the legacy `coevodagger/runtime_bridge.py::OfficialJudge`: construct with the env after `reset`, call
`update(env)` after every `env.step`, read `stop` (None while running, else "success", "task_failure",
"robot_fell" or "timeout") and `stop_step`; `clone()` copies the judge for a snapshot and `summary()` is the
episode record. A fall is the pelvis below 0.40 m or its z axis below 0.25 (cos ~75.5 deg) for 25 consecutive ticks,
unless the checker detects falls itself.

The official checker comes from `<official_root>/eval/sync_eval_mujoco_gr00t/scoring.py` (`checker_for(task)`),
imported lazily under a private package name (`g1.official_module`); building one needs the real task scene.
"""

from __future__ import annotations

import copy
from typing import Any

from locomani.locoman import g1, stub_scene

FALL_Z = 0.40
FALL_UP_Z = 0.25
FALL_TICKS = 25
STOPS = ("success", "task_failure", "robot_fell", "timeout")


class _JudgeBase:
    checker: Any

    def __init__(self, env) -> None:
        self.falls = 0
        self.stop: str | None = None
        self.stop_step: int | None = None
        self.r: dict[str, Any] = {}

    @property
    def completed_steps(self) -> int:
        return int(self.r.get("completed_steps", 0))

    @property
    def total_steps(self) -> int:
        return int(self.r.get("total_steps", 1))

    def _evaluate(self, env) -> dict:
        raise NotImplementedError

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
        elif r.get("success"):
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


class OfficialJudge(_JudgeBase):
    """The official LocoMan checker with `hold_seconds=0`, the 25-tick fall rule and the task deadline."""

    def __init__(self, env) -> None:
        super().__init__(env)
        scoring = g1.official_module(env.cfg.path("official_root"), "sync_eval_mujoco_gr00t.scoring")
        self.checker = scoring.checker_for(env.task_id)(env.mjModel, hold_seconds=0.0)
        self.update(env)

    def _evaluate(self, env) -> dict:
        return self.checker.evaluate(env.mjData, env.step_50hz * 0.02)

    def clone(self) -> OfficialJudge:
        # the checker's context holds the model; share it instead of copying it
        ctx = getattr(self.checker, "ctx", None)
        memo = {id(ctx): ctx} if ctx is not None else {}
        return copy.deepcopy(self, memo=memo)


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
