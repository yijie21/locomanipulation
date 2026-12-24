"""Privileged read-only TruthView for HumanoidDojo warehouse box-carrying (I05, I06, I07, I10).

Fixes locoman-henry P0 Bug #1:
  - `goal()` returns the TRUE target placement 3D pose & support surface bounds (conveyor, 2nd shelf slot,
    rack shelf, or pallet upper-right top-layer slot with +10 cm outward shift), NEVER the box's own pose.
  - `surfaces()` exposes static warehouse furniture/fixture world AABBs (racks, conveyor, pallet) so teacher
    primitives avoid shelf/edge collisions.
  - Every returned array is a fresh copy; skill packages never receive raw MuJoCo objects.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from locomani.bench.humanoiddojo.config import TASKS
from locomani.bench.humanoiddojo.math_utils import pelvis_up_cos_and_tilt_deg, quat_to_mat, yaw_of

DEFAULT_PALM_OFFSET = np.array([0.11, 0.0, 0.0], dtype=np.float64)
FINGER_BASES = ("thumb_0", "middle_0", "index_0")


def body_world_aabb(model: Any, data: Any, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute tight world-frame AABB (lo, hi) over collision geoms (fallback to all geoms)."""
    all_ids = [g for g in range(int(model.ngeom)) if int(model.geom_bodyid[g]) == int(body_id)]
    coll_ids = [g for g in all_ids if int(model.geom_contype[g]) != 0 or int(model.geom_conaffinity[g]) != 0]
    gids = coll_ids or all_ids
    if not gids:
        c = np.asarray(data.xpos[body_id], dtype=np.float64)
        return c.copy(), c.copy()
    lo = np.full(3, np.inf, dtype=np.float64)
    hi = np.full(3, -np.inf, dtype=np.float64)
    for g in gids:
        pos = np.asarray(data.geom_xpos[g], dtype=np.float64)
        rot = np.asarray(data.geom_xmat[g], dtype=np.float64).reshape(3, 3)
        gtype = int(model.geom_type[g])
        size = np.asarray(model.geom_size[g], dtype=np.float64)
        if gtype == 6:  # mjGEOM_BOX
            half = np.abs(rot) @ size
        elif gtype == 2:  # mjGEOM_SPHERE
            half = np.full(3, float(size[0]), dtype=np.float64)
        elif gtype in (3, 5):  # mjGEOM_CAPSULE / mjGEOM_CYLINDER
            r, h = float(size[0]), float(size[1]) + (float(size[0]) if gtype == 3 else 0.0)
            half = np.abs(rot) @ np.array([r, r, h], dtype=np.float64)
        else:
            r = float(model.geom_rbound[g]) if float(model.geom_rbound[g]) > 0 else float(np.max(size))
            half = np.full(3, r, dtype=np.float64)
        lo = np.minimum(lo, pos - half)
        hi = np.maximum(hi, pos + half)
    return lo, hi


def _hand_closure_scalar(joints7: np.ndarray, closed_ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(closed_ref))
    if denom < 1e-6:
        return 0.0
    return float(np.clip(np.dot(joints7, closed_ref) / (denom * denom), 0.0, 1.0))


class TruthView:
    """Privileged ground truth read by the teacher skill package (`env.view`)."""

    def __init__(self, env: Any):
        self._env = env
        self._spec = TASKS[env.public_task]
        self._start_box_pos: np.ndarray | None = None

    def reset_episode_cache(self) -> None:
        self._start_box_pos = self._body_pos(self._spec["box_body"]).copy()

    def _body_pos(self, name: str) -> np.ndarray:
        return np.asarray(self._env.body_pose(name)["pos"], dtype=np.float64)

    def pelvis(self) -> dict:
        p = self._env.pelvis_pose()
        quat = np.asarray(p["quat"], dtype=np.float64).copy()
        up_cos, tilt_deg = pelvis_up_cos_and_tilt_deg(quat)
        return {
            "pos": np.asarray(p["pos"], dtype=np.float64).copy(),
            "quat": quat,
            "yaw": yaw_of(quat),
            "up_cos": up_cos,
            "tilt_deg": tilt_deg,
        }

    def wrist(self, side: str) -> dict:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        w = self._env.wrist_pose(side)
        pos = np.asarray(w["pos"], dtype=np.float64).copy()
        quat = np.asarray(w["quat"], dtype=np.float64).copy()
        rot = quat_to_mat(quat)
        palm = np.asarray(w["palm"], dtype=np.float64).copy() if "palm" in w else (pos + rot @ DEFAULT_PALM_OFFSET)
        return {"pos": pos, "quat": quat, "rot": rot, "palm": palm}

    def hand(self, side: str) -> dict:
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        joints7, closed_ref = self._env.hand_state(side)
        arr = np.asarray(joints7, dtype=np.float64).copy()
        return {"joints": arr, "closure": _hand_closure_scalar(arr, np.asarray(closed_ref, dtype=np.float64))}

    def target(self) -> dict:
        """Primary cardboard box pose, world AABB, half-extent, and start position."""
        name = self._spec["box_body"]
        info = self._env.body_pose(name)
        pos = np.asarray(info["pos"], dtype=np.float64).copy()
        lo = np.asarray(info["aabb_lo"], dtype=np.float64).copy()
        hi = np.asarray(info["aabb_hi"], dtype=np.float64).copy()
        if self._start_box_pos is None:
            self._start_box_pos = pos.copy()
        return {
            "name": name,
            "pos": pos,
            "quat": np.asarray(info["quat"], dtype=np.float64).copy(),
            "aabb_lo": lo,
            "aabb_hi": hi,
            "half_extent": ((hi - lo) * 0.5).copy(),
            "bottom_z": float(lo[2]),
            "start": self._start_box_pos.copy(),
            "lift_m": float(pos[2] - self._start_box_pos[2]),
        }

    def goal(self) -> dict:
        """True target placement 3D pose & support surface for I05, I06, I07, I10."""
        goal_info = self._env.task_goal_pose()
        if goal_info is not None:
            return {
                "name": str(goal_info["name"]),
                "kind": str(goal_info.get("kind", self._spec["target_kind"])),
                "pos": np.asarray(goal_info["pos"], dtype=np.float64).copy(),
                "surface_z": float(goal_info["surface_z"]),
                "aabb_lo": np.asarray(goal_info["aabb_lo"], dtype=np.float64).copy(),
                "aabb_hi": np.asarray(goal_info["aabb_hi"], dtype=np.float64).copy(),
            }
        # Fallback: compute from explicit target_body AABB top + task goal_offset (never target box itself!)
        tname = self._spec["target_body"]
        info = self._env.body_pose(tname)
        lo = np.asarray(info["aabb_lo"], dtype=np.float64)
        hi = np.asarray(info["aabb_hi"], dtype=np.float64)
        center = 0.5 * (lo + hi)
        offset = np.asarray(self._spec["goal_offset"], dtype=np.float64)
        box_half_z = float(self.target()["half_extent"][2])
        surface_z = float(hi[2])
        pos = np.array([center[0] + offset[0], center[1] + offset[1], surface_z + box_half_z], dtype=np.float64)
        return {
            "name": tname,
            "kind": self._spec["target_kind"],
            "pos": pos,
            "surface_z": surface_z,
            "aabb_lo": lo.copy(),
            "aabb_hi": hi.copy(),
        }

    def surfaces(self) -> dict[str, dict]:
        """Static warehouse fixtures (conveyor, racks, pallet) with world AABBs."""
        out: dict[str, dict] = {}
        for name, info in self._env.static_surfaces().items():
            lo = np.asarray(info["aabb_lo"], dtype=np.float64).copy()
            hi = np.asarray(info["aabb_hi"], dtype=np.float64).copy()
            out[name] = {"pos": (0.5 * (lo + hi)).copy(), "aabb_lo": lo, "aabb_hi": hi, "top_z": float(hi[2])}
        return out

    def objects(self) -> dict[str, dict]:
        """Free movable bodies in the scene (target box + neighboring boxes on pallet/shelf)."""
        out: dict[str, dict] = {}
        for name, info in self._env.free_objects().items():
            lo = np.asarray(info["aabb_lo"], dtype=np.float64).copy()
            hi = np.asarray(info["aabb_hi"], dtype=np.float64).copy()
            out[name] = {
                "pos": np.asarray(info["pos"], dtype=np.float64).copy(),
                "quat": np.asarray(info["quat"], dtype=np.float64).copy(),
                "half_extent": ((hi - lo) * 0.5).copy(),
            }
        return out

    def progress(self) -> dict:
        """Live phase-completion progress from the HumanoidDojo StageObserver / judge."""
        p = self._env.progress_snapshot()
        return {
            "stage": int(p.get("stage", 0)),
            "total": int(p.get("total", self._spec["phase_count"])),
            "score": float(p.get("score", 0.0)),
            "phases": list(p.get("phases", [False] * self._spec["phase_count"])),
            "success": bool(p.get("success", False)),
            "fatal": list(p.get("fatal", [])),
        }
