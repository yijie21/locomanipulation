"""HumanoidDojo-Main live environment wrapper for warehouse box-carrying (I05, I06, I07, I10).

Wraps official HumanoidDojo-Main physics (`load_environment`, `SonicAdapter`, `SonicPolicyBackend`,
`SonicMotionEncoder`), official spatial randomization (`random_start`), official `StageObserver`,
and optional persistent Isaac Sim PathTracing renderer (`SharedObservation`).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from locomani.bench.humanoiddojo.config import (
    ACTION_DIM,
    HAND_DIM,
    PHYSICS_SUBSTEPS,
    PI05_STATE_JOINT_NAMES,
    STATE_DIM,
    TASKS,
    TOKEN_DIM,
    HumanoidDojoConfig,
    check_task_id,
)
from locomani.bench.humanoiddojo.ik import BimanualArmIK
from locomani.bench.humanoiddojo.truth import DEFAULT_PALM_OFFSET, FINGER_BASES, TruthView, body_world_aabb

# Calibrated Dex3 closed-hand reference pose (matching HumanoidDojo 50 Hz dataset action quantiles)
LEFT_HAND_CLOSED = np.array([0.0, 0.70, 0.70, -1.00, -1.50, -1.00, -1.50], dtype=np.float64)
RIGHT_HAND_CLOSED = np.array([0.0, -0.70, -0.70, 1.00, 1.50, 1.00, 1.50], dtype=np.float64)
HAND_OPEN = np.zeros(HAND_DIM, dtype=np.float64)
STATIC_FIXTURES = ("F02", "F03", "F04", "S21_1_15")


def _load_eval_paths(cfg: HumanoidDojoConfig) -> dict[str, Path]:
    eval_home = Path(cfg.eval_home).resolve()
    active = eval_home / "xr1-runtime/runtime/xr1-741/active"
    return {
        "service_dir": active / "releases/outcome_compact_v2_20261202",
        "batch_dir": active / "offline_eval_20261202/native_batch",
        "scoring_dir": active / "runtime_assets/tools",
        "humanoidbench_dir": active / "runtime_assets/humanoidbench",
        "controller_dir": eval_home / "xr1-runtime/runtime/h01-eval/assets/tools",
        "sonic_root": eval_home / "xr1-runtime/runtime/h01-eval/assets/sonic",
        "eval_pkg_dir": Path(cfg.benchmark_root).resolve() / "portable/evaluation",
    }


def _find_body_id(model: Any, candidates: tuple[str, ...]) -> int:
    import mujoco as mj

    for name in candidates:
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            return int(bid)
    raise KeyError(f"None of body names {candidates} found in MjModel")


class HumanoidDojoEnv:
    """Single-task live HumanoidDojo-Main environment with 50 Hz stepping and lossless snapshotting."""

    def __init__(self, cfg: HumanoidDojoConfig, public_task: str):
        self.cfg = cfg
        self.public_task = check_task_id(public_task)
        self.spec = TASKS[self.public_task]
        self.internal_task = self.spec["internal_task"]
        self.instruction = self.spec["prompt"]
        self._paths = _load_eval_paths(cfg)
        for p in (
            self._paths["eval_pkg_dir"],
            self._paths["service_dir"],
            self._paths["batch_dir"],
            self._paths["scoring_dir"],
            self._paths["humanoidbench_dir"],
            self._paths["controller_dir"],
        ):
            s = str(p)
            if s not in sys.path:
                sys.path.insert(0, s)

        self.env: Any = None
        self.adapter: Any = None
        self.encoder: Any = None
        self.controller: Any = None
        self.renderer: Any = None
        self.stage_observer: Any = None
        self._temp_dir: tempfile.TemporaryDirectory | None = None
        self._qa43: np.ndarray | None = None
        self._body_ids: dict[str, int] = {}
        self._free_body_ids: dict[str, int] = {}
        self._palm_ids: dict[str, list[int]] = {"left": [], "right": []}
        self.tick = 0
        self.scored_step = 0
        self._spatial_seed: int | None = None
        self.view = TruthView(self)

    @property
    def model(self):
        return self.env.model

    @property
    def data(self):
        return self.env.data

    def _build_capture_config(self) -> dict:
        eval_cfg = json.loads(Path(self.cfg.eval_config).read_text())
        scene_bundle = Path(eval_cfg["scene_bundle"]).resolve()
        ws = Path(eval_cfg["workspace"]).resolve()
        manifest = ws / "assets-manifest.json"
        if not manifest.is_file():
            manifest = ws / "prepared/assets-manifest.json"
        dep_cfg_path = Path(eval_cfg["reference_runtime"]).resolve() / "runtime/xr1-741/deployment/config.json"
        camera_overrides = (
            json.loads(dep_cfg_path.read_text()).get("camera_overrides", {}) if dep_cfg_path.is_file() else {}
        )
        return {
            "data_root": str(self._paths["scoring_dir"].parent),
            "scoring_dir": str(self._paths["scoring_dir"]),
            "humanoidbench_dir": str(self._paths["humanoidbench_dir"]),
            "humanoidbench_root": str(self._paths["humanoidbench_dir"]),
            "controller_dir": str(self._paths["controller_dir"]),
            "sonic_root": str(self._paths["sonic_root"]),
            "batch_dir": str(self._paths["batch_dir"]),
            "scene_bundle": str(scene_bundle),
            "assets_manifest": str(manifest),
            "camera_overrides": camera_overrides,
            "rendering": {
                "backend": "isaac",
                "startup_timeout_s": 600,
                "request_timeout_s": int(self.cfg.socket_timeout_s),
                "warmup_frames": 16,
                "rt_subframes": 4,
                "save_observations": False,
                "lighting": {
                    "headlight_intensity": 500,
                    "dome_intensity": 100,
                    "ambient_intensity": 1000,
                    "authored_light_intensity": 3000,
                },
            },
        }

    def _apply_visual_overrides(self, capture_cfg: dict, mj: Any) -> None:
        """Apply official visibility masks and calibrated ego-camera pitch (`camera_overrides`)."""
        try:
            from simulation_visibility import apply_live_visibility

            apply_live_visibility(self.model, mj, self.internal_task)
        except Exception:
            pass
        cam_cfg = capture_cfg.get("camera_overrides", {}).get(self.internal_task)
        if cam_cfg:
            from camera_profile import apply_camera

            apply_camera(self.env, cam_cfg)

    def reset(self, spatial_seed: int) -> None:
        """Reset to a deterministic spatial randomization of `public_task` and run official 2s settle."""
        import mujoco as mj
        from formal_scoring import LiveScorer
        from g1_humanoidbench_bridge import SonicAdapter
        from native_worker import load_environment, restore, settle
        from random_start import generate
        from shared_renderer import SharedObservation
        from sonic_policy_backend import SonicMotionEncoder, SonicPolicyBackend

        self.close(keep_encoder=True)
        self._temp_dir = tempfile.TemporaryDirectory(prefix=f"dojo_{self.public_task}_")
        run_dir = Path(self._temp_dir.name)
        capture_cfg = self._build_capture_config()
        manifest_path = Path(capture_cfg["assets_manifest"])
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Run `evaluate.py prepare --tasks {self.public_task}` first: {manifest_path}")
        local_manifest = run_dir / "assets-manifest.json"
        shutil.copy2(manifest_path, local_manifest)
        (run_dir / "provenance.json").write_text("{}\n")
        req = {
            "run_dir": str(run_dir),
            "public_task": self.public_task,
            "internal_task": self.internal_task,
            "trial": 0,
            "random_seed": int(spatial_seed),
            "assets_manifest": str(local_manifest),
            "scene_bundle": capture_cfg["scene_bundle"],
        }
        generate(req, capture_cfg)
        task_asset = json.loads(local_manifest.read_text())["tasks"][self.internal_task]
        case = task_asset["cases"][0]

        self.env = load_environment(task_asset)
        self.adapter = SonicAdapter(self.env, self._paths["sonic_root"])
        restore(self.env, self.adapter, case)
        self._apply_visual_overrides(capture_cfg, mj)
        if self.encoder is None:
            self.encoder = SonicMotionEncoder(sonic_root=self._paths["sonic_root"], align_heading=False)
        self.controller = SonicPolicyBackend(self.model, self.data, self.adapter, sonic_root=self._paths["sonic_root"])
        settle(self.env, self.adapter, self.encoder, self.controller)
        self._cache_model_indices(mj)

        stage_dir = run_dir / "stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        self.stage_observer = LiveScorer(
            self.env,
            self._paths["scoring_dir"],
            stage_dir,
            identity={
                "task": self.internal_task,
                "public_task": self.public_task,
                "seed": int(spatial_seed),
                "max_control_steps": int(self.cfg.max_control_steps),
            },
        )
        if self.cfg.render:
            os.environ["GUOBENCH_RENDER_SOCKET"] = self.cfg.render_socket
            settings = {**capture_cfg["rendering"], "task_id": self.internal_task}
            obs_dir = run_dir / "obs"
            obs_dir.mkdir(parents=True, exist_ok=True)
            self.renderer = SharedObservation(self.env, settings, obs_dir)

        self.tick = 0
        self.scored_step = 0
        self._spatial_seed = int(spatial_seed)
        self.view.reset_episode_cache()

    def _cache_model_indices(self, mj: Any) -> None:
        by_name = dict(zip(self.adapter.names, self.adapter.qa, strict=True))
        self._qa43 = np.asarray(
            [by_name[n.removeprefix("g1_")] for n in PI05_STATE_JOINT_NAMES], dtype=np.int64
        )
        if self._qa43.shape != (STATE_DIM,):
            raise ValueError(f"Expected 43 pi05 state joint indices, got {self._qa43.shape}")
        self._body_ids = {
            "pelvis": _find_body_id(self.model, ("pelvis", "g1_pelvis")),
            "left_wrist": _find_body_id(self.model, ("left_wrist_yaw_link", "g1_left_wrist_yaw_link")),
            "right_wrist": _find_body_id(self.model, ("right_wrist_yaw_link", "g1_right_wrist_yaw_link")),
        }
        for side in ("left", "right"):
            ids = []
            for base in FINGER_BASES:
                for cand in (f"{side}_hand_{base}_link", f"g1_{side}_hand_{base}_link"):
                    bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, cand)
                    if bid >= 0:
                        ids.append(int(bid))
                        break
            self._palm_ids[side] = ids
        self._free_body_ids = {}
        for j in range(int(self.model.njnt)):
            if int(self.model.jnt_type[j]) != int(mj.mjtJoint.mjJNT_FREE):
                continue
            bid = int(self.model.jnt_bodyid[j])
            name = mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_BODY, bid)
            if name and bid != self._body_ids["pelvis"]:
                self._free_body_ids[name] = bid

    def state43(self) -> np.ndarray:
        """43D joint state in exact official `pi05_model.json` / `collect_trial.py` order."""
        return np.asarray(self.data.qpos[self._qa43], dtype=np.float32).copy()

    def body29(self) -> np.ndarray:
        """29D body joint positions in exact MuJoCo / SONIC order (`adapter.qa[:29]`)."""
        return np.asarray(self.data.qpos[self.adapter.qa[:29]], dtype=np.float64).copy()

    def make_ik(self) -> BimanualArmIK:
        """Create a scratch-buffered bimanual arm+waist IK solver bound to the live MjModel."""
        return BimanualArmIK(
            self.model,
            self.adapter.qa[:29],
            self.adapter.va[:29],
            self.adapter.rootqa,
            {"left": self._body_ids["left_wrist"], "right": self._body_ids["right_wrist"]},
            self._palm_ids,
        )

    def render_ego_rgb(self) -> np.ndarray:
        if self.renderer is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        warm = self.data.qacc_warmstart.copy()
        rgb = np.asarray(self.renderer.rgb(), dtype=np.uint8)
        self.data.qacc_warmstart[:] = warm
        return rgb

    def step_50hz(self, action78: np.ndarray) -> dict:
        """Advance one 50 Hz control tick (10 x 2 ms MuJoCo physics substeps)."""
        act = np.asarray(action78, dtype=np.float32).reshape(ACTION_DIM)
        cmd, _ = self.controller.step(act[:TOKEN_DIM], act[TOKEN_DIM:])
        for _ in range(PHYSICS_SUBSTEPS):
            self.adapter.apply_command(cmd)
            self.env.step()
            self.scored_step += 1
            if self.stage_observer is not None:
                self.stage_observer.capture_step()
        self.tick += 1
        return self.progress_snapshot()

    def pelvis_pose(self) -> dict:
        bid = self._body_ids["pelvis"]
        return {"pos": self.data.xpos[bid].copy(), "quat": self.data.xquat[bid].copy()}

    def wrist_pose(self, side: str) -> dict:
        bid = self._body_ids[f"{side}_wrist"]
        pos = self.data.xpos[bid].copy()
        quat = self.data.xquat[bid].copy()
        pids = self._palm_ids[side]
        if pids:
            palm = np.mean([self.data.xpos[i] for i in pids], axis=0)
        else:
            palm = pos + self.data.xmat[bid].reshape(3, 3) @ DEFAULT_PALM_OFFSET
        return {"pos": pos, "quat": quat, "palm": palm}

    def hand_state(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        if side == "left":
            return np.asarray(self.data.qpos[self.adapter.qa[29:36]], dtype=np.float64).copy(), LEFT_HAND_CLOSED
        return np.asarray(self.data.qpos[self.adapter.qa[36:43]], dtype=np.float64).copy(), RIGHT_HAND_CLOSED

    def body_pose(self, name: str) -> dict:
        import mujoco as mj

        bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise KeyError(f"Body {name!r} not found in MjModel")
        lo, hi = body_world_aabb(self.model, self.data, bid)
        return {"pos": self.data.xpos[bid].copy(), "quat": self.data.xquat[bid].copy(), "aabb_lo": lo, "aabb_hi": hi}

    def task_goal_pose(self) -> dict | None:
        """Resolve authoritative spatially-randomized target slot from official LiveScorer."""
        if self.stage_observer is None:
            return None
        sc = self.stage_observer.scorer
        ts = getattr(sc, "scorer", sc)
        last_obs = getattr(sc, "last", None) or {}
        ev = last_obs.get("terminal_evidence") or ts.snapshot().get("terminal_evidence") or {}
        for info in ev.values():
            region = info.get("target_region")
            if not region or len(region) != 2:
                continue
            lo = np.asarray(region[0], dtype=np.float64)
            hi = np.asarray(region[1], dtype=np.float64)
            center = 0.5 * (lo + hi)
            surf_z = info.get("actual_surface_top_world_z_m")
            if surf_z is None:
                surf_z = info.get("basket_floor_z_m")
            if surf_z is None:
                surf_z = self.spec.get("surface_z", float(lo[2]))
            surf_z = float(surf_z)
            box_half_z = float(self.view.target()["half_extent"][2])
            return {
                "name": str(info.get("required_support_body") or self.spec["target_body"]),
                "kind": self.spec["target_kind"],
                "pos": np.array([center[0], center[1], surf_z + box_half_z], dtype=np.float64),
                "surface_z": surf_z,
                "aabb_lo": lo,
                "aabb_hi": hi,
            }
        return None

    def static_surfaces(self) -> dict[str, dict]:
        import mujoco as mj

        out = {}
        for name in STATIC_FIXTURES:
            bid = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, name)
            if bid >= 0:
                lo, hi = body_world_aabb(self.model, self.data, bid)
                out[name] = {"aabb_lo": lo, "aabb_hi": hi}
        return out

    def free_objects(self) -> dict[str, dict]:
        out = {}
        for name, bid in self._free_body_ids.items():
            lo, hi = body_world_aabb(self.model, self.data, bid)
            out[name] = {
                "pos": self.data.xpos[bid].copy(),
                "quat": self.data.xquat[bid].copy(),
                "aabb_lo": lo,
                "aabb_hi": hi,
            }
        return out

    def progress_snapshot(self) -> dict:
        if self.stage_observer is None:
            return {"stage": 0, "total": self.spec["phase_count"], "score": 0.0, "phases": [], "success": False}
        sc = self.stage_observer.scorer
        ts = getattr(sc, "scorer", sc)
        snap = ts.snapshot()
        rec_phases = (snap.get("record") or {}).get("phases")
        if isinstance(rec_phases, dict) and rec_phases:
            phases = [bool(rec_phases[k].get("c", False)) for k in sorted(rec_phases)]
        else:
            phases = [bool(p.get("completed", False)) for p in snap.get("phases", [])]
        raw_score = snap.get("official_score")
        if raw_score is None:
            raw_score = snap.get("completed_score")
        if raw_score is None:
            raw_score = snap.get("score")
        if raw_score is None:
            raw_score = (sum(phases) / len(phases)) if phases else 0.0
        ready = bool(getattr(sc, "ready", False))
        success = bool(ready or snap.get("success", False))
        if success and float(raw_score) < 99.9:
            raw_score = 100.0
        return {
            "stage": len(phases) if success else sum(phases),
            "total": len(phases) or self.spec["phase_count"],
            "score": float(raw_score),
            "phases": phases,
            "success": success,
            "fatal": list(snap.get("fatal_events", [])),
        }

    def export_observer_state(self) -> Any:
        # StageObserver holds unpicklable dynamic scoring modules; restore via reset + bit-exact prefix replay.
        return None

    def restore_observer_state(self, state: Any) -> None:
        return None

    def close(self, *, keep_encoder: bool = False) -> None:
        if self.stage_observer is not None:
            for sname in ("stream", "obs_stream", "observations"):
                fobj = getattr(self.stage_observer, sname, None)
                if fobj is not None and hasattr(fobj, "close"):
                    try:
                        fobj.close()
                    except Exception:
                        pass
            self.stage_observer = None
        attrs = ("renderer", "controller", "env") if keep_encoder else ("renderer", "controller", "encoder", "env")
        for attr in attrs:
            obj = getattr(self, attr, None)
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
            setattr(self, attr, None)
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None
