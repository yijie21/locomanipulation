"""Self-contained runtime bridge for Unitree G1 36-task MuJoCo + SONIC + GR00T-N1.7."""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

REPO_ROOT = Path(__file__).resolve().parents[1]
MVP = Path(os.environ.get("MVP", "/wuji-vefps-D/wuji-il/yijie/locoman_mvp"))
REF_DIR = Path(os.environ.get("REF", str(MVP / "evals_v5_36tasks/e1e_70000_20261212")))

for _root in (MVP, REPO_ROOT):
    for _sub in ("code", "code_v2", "code_v3", "code_v4", "code_v5_36tasks"):
        _cand = _root / _sub
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

for _p in (REF_DIR, REF_DIR / "official", REF_DIR / "upstream"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_loco_src = Path(os.environ.get("LOCO_SRC", str(MVP.parent / "ws/code/loco/src")))
if _loco_src.is_dir() and str(_loco_src) not in sys.path:
    sys.path.append(str(_loco_src))

import g1_sonic_config  # noqa: F401, E402
from eval.sync_eval_mujoco_gr00t.scoring import checker_for  # noqa: E402
from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.policy.gr00t_policy import Gr00tPolicy  # noqa: E402

import agent_guided_36tasks_runner as runner36  # noqa: E402
import locoman_36tasks_env  # noqa: E402
from agent_guided_36tasks_runner import LocoMan36TasksEnv  # noqa: E402
from episode_rescue_agent_36tasks import EpisodeVisualRescueAgent36  # noqa: E402
from flow_steerer_6cat import Gr00tFlowSteerer  # noqa: E402
from scriptfree_6cat_runner import deterministic_stance_perturbation  # noqa: E402
from sonic_latent_manifold import build_or_load_sonic_manifold  # noqa: E402

# Re-pin upstream gr00t at index 0 in case episode_rescue_agent_36tasks prepended loco/src.
if (REF_DIR / "upstream").is_dir() and sys.path[0] != str(REF_DIR / "upstream"):
    sys.path.insert(0, str(REF_DIR / "upstream"))


class OfficialJudge:
    """Official LocoMan checker wrapper with memoized cloning and evaluation summary."""

    def __init__(self, env: LocoMan36TasksEnv) -> None:
        self.checker = checker_for(env.task_id)(env.mjModel, hold_seconds=0.0)
        self.falls = 0
        self.stop: str | None = None
        self.stop_step: int | None = None
        self.r: dict[str, Any] = {}
        self.update(env)

    @property
    def completed_steps(self) -> int:
        return int(self.r.get("completed_steps", 0))

    @property
    def total_steps(self) -> int:
        return int(self.r.get("total_steps", 1))

    def clone(self) -> "OfficialJudge":
        ctx = getattr(self.checker, "ctx", None)
        memo = {id(ctx): ctx} if ctx is not None else {}
        return copy.deepcopy(self, memo=memo)

    def update(self, env: LocoMan36TasksEnv) -> None:
        if self.stop is not None:
            return
        d = env.mjData
        r = self.r = self.checker.evaluate(d, env.step_50hz * 0.02)
        if env.step_50hz == 0:
            return
        fell = (not getattr(self.checker, "handles_fall_detection", False)) and (
            float(d.xpos[env._pelvis_id, 2]) < 0.40 or float(d.xmat[env._pelvis_id, 8]) < 0.25
        )
        self.falls = (self.falls + 1) if fell else 0
        if r.get("failure"):
            self.stop = "task_failure"
            self.stop_step = int(env.step_50hz)
        elif r.get("success"):
            self.stop = "success"
            self.stop_step = int(env.step_50hz)
        elif self.falls >= 25:
            self.stop = "robot_fell"
            self.stop_step = int(env.step_50hz)
        elif env.step_50hz >= int(env.spec["max_steps_50hz"]):
            self.stop = "timeout"
            self.stop_step = int(env.step_50hz)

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


__all__ = [
    "MVP",
    "REF_DIR",
    "EmbodimentTag",
    "Gr00tPolicy",
    "Gr00tFlowSteerer",
    "LocoMan36TasksEnv",
    "locoman_36tasks_env",
    "runner36",
    "EpisodeVisualRescueAgent36",
    "build_or_load_sonic_manifold",
    "deterministic_stance_perturbation",
    "OfficialJudge",
]
