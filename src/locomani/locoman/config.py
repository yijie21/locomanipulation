"""LocoMan runtime paths and knobs: one frozen dataclass, parsed at the entry and passed on.

Nothing in `locomani.locoman` reads `os.environ` for a switch. Relative paths resolve against the repository
root (`locomani.paths.REPO`); `resolve_paths()` returns a copy with every path absolute, and `validate()` lists the
files a run would need but cannot find.

Layout the defaults expect (docs/handoff/locoman-rsi-teacher-plan-20261215.md, "本机事实"):

    data_root       LocoMan's `data/` folder: `eval_tasks_six_categories/<task>/scene_XX/scene_43dof.xml`,
                    `eval_tasks_six_categories/eval_timeouts.json` and `raw_trajectories/...` (not on this machine)
    official_root   the official LocoMan repository (commit 1ccfdde), imported at runtime only, never copied
    sonic_dir       SONIC v1.1 `model_decoder.onnx`, `model_encoder.onnx`, `observation_config.yaml`
    parameters_hpp  `policy_parameters.hpp` (sha256 b9332adf...), read by the official `load_parameters`
    planner_onnx    the target-velocity planner `planner_sonic.onnx`
    checkpoint      the GR00T-N1.7 runtime checkpoint folder ("" = none configured; `Gr00tPolicy` refuses)
    mjb_cache       optional folder of precompiled `eval__<task>.mjb` / `raw__<task>[__nqN].mjb` ("" = compile XML)
    stub_robot_xml  the G1 + Dex3 MJCF the stub scene is built around (split="stub")

`exec_steps` is the student's cadence: one policy query every `exec_steps` ticks, executing that many actions of the
40-tick chunk. Every student run reads it from the env's config (`rollout.student_exec_steps`), so a baseline, a
candidate, the failure pools and the teacher's handback all run the student the same way; the evaluation rows
record it and the report refuses to pair different cadences.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from locomani import paths
from locomani.config_base import apply_overrides, config_dump, config_from_dict, config_load, config_to_dict

SCHEMA_VERSION = 1

_DEPLOY = "third_party/GR00T-WholeBodyControl/gear_sonic_deploy"
PATH_FIELDS = (
    "data_root",
    "official_root",
    "sonic_dir",
    "parameters_hpp",
    "planner_onnx",
    "checkpoint",
    "mjb_cache",
    "stub_robot_xml",
)


@dataclass(frozen=True)
class LocomanConfig:
    data_root: str = "datasets/locoman/data"  # LocoMan's data/ (eval_tasks_six_categories, raw_trajectories)
    official_root: str = "third_party/LocoMan"  # official repo at 1ccfdde; its eval package is imported at runtime
    sonic_dir: str = _DEPLOY + "/policy/sonic_v1_1"  # decoder, encoder and observation_config.yaml
    parameters_hpp: str = _DEPLOY + "/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp"
    planner_onnx: str = _DEPLOY + "/planner/target_vel/V2/planner_sonic.onnx"
    checkpoint: str = ""  # GR00T-N1.7 runtime checkpoint (LocoMan checkpoint-70000); "" = not configured
    mjb_cache: str = ""  # optional precompiled-model folder; "" = always compile the scene XML
    onnx_threads: int = 2  # intra-op threads of every ONNX session (the legacy planner/encoder used 2)
    egl_device: int = 0  # EGL device index when rendering (here 0 is the NVIDIA card, 1 the Intel iGPU)
    stub_robot_xml: str = _DEPLOY + "/g1/g1_29dof_with_hand.xml"  # G1 43-DoF with Dex3 for split="stub"
    exec_steps: int = 10  # student ticks per policy query (1..40): the first exec_steps actions of each chunk run

    def path(self, name: str) -> Path | None:
        """The absolute path of a path field; None for an empty optional field."""
        if name not in PATH_FIELDS:
            raise KeyError(f"{name!r} is not a path field of LocomanConfig ({', '.join(PATH_FIELDS)})")
        raw = getattr(self, name)
        if not raw:
            return None
        p = Path(raw).expanduser()
        return p if p.is_absolute() else Path(paths.REPO) / p

    def resolve_paths(self) -> LocomanConfig:
        """A copy whose path fields are absolute (empty optional fields stay empty)."""
        values = {name: str(self.path(name)) if getattr(self, name) else "" for name in PATH_FIELDS}
        return dataclasses.replace(self, **values)

    def sonic_file(self, name: str) -> Path:
        return self.path("sonic_dir") / name

    def problems(self, *, need_data: bool = False, need_checkpoint: bool = False) -> list[str]:
        """What a run would need but cannot find, one line per missing item (empty: nothing)."""
        out = []
        if self.onnx_threads < 1:
            out.append(f"onnx_threads={self.onnx_threads}: must be >= 1")
        if self.egl_device < 0:
            out.append(f"egl_device={self.egl_device}: must be >= 0")
        if not 1 <= self.exec_steps <= 40:
            out.append(f"exec_steps={self.exec_steps}: must be 1..40 (the chunk has 40 actions)")
        files = {
            "parameters_hpp": [self.path("parameters_hpp")],
            "planner_onnx": [self.path("planner_onnx")],
            "sonic_dir": [self.sonic_file(n) for n in ("model_decoder.onnx", "model_encoder.onnx")]
            + [self.sonic_file("observation_config.yaml")],
            "official_root": [self.path("official_root") / "eval" / "sync_eval_mujoco" / "sonic.py"],
            "stub_robot_xml": [self.path("stub_robot_xml")],
        }
        if need_data:
            files["data_root"] = [self.path("data_root") / "eval_tasks_six_categories" / "eval_timeouts.json"]
        for name, required in files.items():
            for p in required:
                if not p.is_file():
                    out.append(f"{name}: missing {p}")
        if self.mjb_cache and not self.path("mjb_cache").is_dir():
            out.append(f"mjb_cache: not a folder {self.path('mjb_cache')}")
        if need_checkpoint:
            ckpt = self.path("checkpoint")
            if ckpt is None:
                out.append("checkpoint: not configured (set checkpoint=<GR00T runtime folder>)")
            elif not ckpt.is_dir():
                out.append(f"checkpoint: missing folder {ckpt}")
        return out

    def validate(self, *, need_data: bool = False, need_checkpoint: bool = False) -> LocomanConfig:
        """Raise FileNotFoundError naming every missing file; returns self so calls chain."""
        problems = self.problems(need_data=need_data, need_checkpoint=need_checkpoint)
        if problems:
            raise FileNotFoundError("LocomanConfig is not runnable here:\n  " + "\n  ".join(problems))
        return self

    def to_dict(self) -> dict:
        return config_to_dict(self, SCHEMA_VERSION)

    @classmethod
    def from_dict(cls, data: dict) -> LocomanConfig:
        return config_from_dict(cls, data, SCHEMA_VERSION)

    @classmethod
    def load(cls, path) -> LocomanConfig:
        return config_load(cls, path)

    def dump(self, path) -> None:
        config_dump(self, path)

    def with_overrides(self, overrides: list[str]) -> LocomanConfig:
        return apply_overrides(self, overrides)
